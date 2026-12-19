//! Turning a URL and a few settings into a connection pool.

use std::time::Duration;

use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use rustls::pki_types::CertificateDer;
use rustls::pki_types::pem::PemObject;
use rustls::{ClientConfig, RootCertStore};
use tokio_postgres_rustls::MakeRustlsConnect;

use crate::{Describe, PgError, PostgresStore};

/// Made by [`PostgresStore::builder`].
#[derive(Clone)]
pub struct PostgresBuilder {
    pub(crate) url: String,
    pub(crate) schema: Option<String>,
    pub(crate) max_connections: usize,
    pub(crate) timeout: Duration,
    pub(crate) root_certificates: Option<Vec<u8>>,
}

impl PostgresBuilder {
    /// Keeps the tables in this schema, creating it if missing (letters, digits and underscores).
    pub fn schema(mut self, schema: impl Into<String>) -> Self {
        self.schema = Some(schema.into());
        self
    }

    /// The pool's maximum number of connections (default 16).
    pub fn max_connections(mut self, n: usize) -> Self {
        self.max_connections = n.max(1);
        self
    }

    /// How long to wait for a pooled connection, and to open or recycle one (default 10 s).
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Trusts only the authorities in this PEM text for TLS, instead of the system's trust store.
    pub fn root_certificates(mut self, pem: impl Into<Vec<u8>>) -> Self {
        self.root_certificates = Some(pem.into());
        self
    }

    /// Connects and creates any missing tables.
    pub async fn connect(self) -> Result<PostgresStore, PgError> {
        let (url, root_file) = split_url(&self.url);
        let mut config: tokio_postgres::Config = url
            .parse()
            .map_err(|e: tokio_postgres::Error| PgError::Config(e.describe()))?;
        if config.get_connect_timeout().is_none() {
            config.connect_timeout(self.timeout);
        }
        let pem =
            match (self.root_certificates, root_file) {
                (Some(pem), _) => Some(pem),
                (None, Some(path)) => Some(tokio::fs::read(&path).await.map_err(|e| {
                    PgError::Config(format!("cannot read sslrootcert `{path}`: {e}"))
                })?),
                (None, None) => None,
            };
        let tls = connector(pem.as_deref())?;

        if let Some(s) = &self.schema {
            if s.is_empty() || !s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                return Err(PgError::Config(format!(
                    "`{s}` is not a usable schema name (letters, digits and underscores only)"
                )));
            }
            // create the schema first, through a throw-away connection without the search path
            let (client, conn) = config.connect(tls.clone()).await?;
            let driver = tokio::spawn(conn);
            // `CREATE SCHEMA IF NOT EXISTS` can still fail when several processes race: serialise them
            // (separate statements: a multi-statement string is one transaction, and the lock would be released before it commits)
            client
                .batch_execute("SELECT pg_advisory_lock(1651335799)")
                .await?;
            let created = client
                .batch_execute(&format!("CREATE SCHEMA IF NOT EXISTS {s}"))
                .await;
            client
                .batch_execute("SELECT pg_advisory_unlock(1651335799)")
                .await?;
            created?;
            drop(client);
            let _ = driver.await;
            let mut options = config.get_options().unwrap_or_default().to_string();
            options.push_str(&format!(" -c search_path={s}"));
            config.options(options.trim());
        }
        let manager = Manager::from_config(
            config,
            tls,
            ManagerConfig {
                recycling_method: RecyclingMethod::Fast,
            },
        );
        let pool = Pool::builder(manager)
            .max_size(self.max_connections)
            .runtime(Runtime::Tokio1)
            .wait_timeout(Some(self.timeout))
            .create_timeout(Some(self.timeout))
            .recycle_timeout(Some(self.timeout))
            .build()
            .map_err(|e| PgError::Config(e.to_string()))?;
        PostgresStore::from_pool(pool).await
    }
}

fn connector(pem: Option<&[u8]>) -> Result<MakeRustlsConnect, PgError> {
    let mut roots = RootCertStore::empty();
    match pem {
        Some(pem) => {
            for cert in CertificateDer::pem_slice_iter(pem) {
                let cert =
                    cert.map_err(|e| PgError::Config(format!("bad root certificate: {e}")))?;
                roots
                    .add(cert)
                    .map_err(|e| PgError::Config(format!("bad root certificate: {e}")))?;
            }
            if roots.is_empty() {
                return Err(PgError::Config(
                    "the root certificate file holds no certificate".into(),
                ));
            }
        }
        None => {
            // unusable entries in a system store are skipped; none at all only matters if TLS is used
            roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
        }
    }
    // name the crypto provider, so this works whatever else the program has linked in
    let config = ClientConfig::builder_with_provider(std::sync::Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|e| PgError::Config(e.to_string()))?
    .with_root_certificates(roots)
    .with_no_client_auth();
    Ok(MakeRustlsConnect::new(config))
}

/// Takes `sslrootcert` out of a `postgres://` URL and maps the `verify-*` modes to `require` (certificates are always
/// verified), because the driver knows neither.
fn split_url(url: &str) -> (String, Option<String>) {
    if !url.starts_with("postgres://") && !url.starts_with("postgresql://") {
        return (url.to_string(), None);
    }
    let Some((base, query)) = url.rsplit_once('?') else {
        return (url.to_string(), None);
    };
    // a `?` inside the user info is not the start of the query
    if query.contains('@') {
        return (url.to_string(), None);
    }
    let mut root = None;
    let mut kept = vec![];
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        match pair.split_once('=') {
            Some(("sslrootcert", v)) => root = Some(percent_decode(v)),
            Some(("sslmode", "verify-ca" | "verify-full")) => {
                kept.push("sslmode=require".to_string())
            }
            _ => kept.push(pair.to_string()),
        }
    }
    let url = if kept.is_empty() {
        base.to_string()
    } else {
        format!("{base}?{}", kept.join("&"))
    };
    (url, root)
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = (bytes[i] == b'%')
            .then(|| s.get(i + 1..i + 3))
            .flatten()
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match hex {
            Some(b) => {
                out.push(b);
                i += 3;
            }
            None => {
                out.push(bytes[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_url_is_prepared_for_the_driver() {
        let (url, root) = split_url(
            "postgres://u:p@db/x?sslmode=verify-full&sslrootcert=%2Fetc%2Fmy%20ca.pem&application_name=a",
        );
        assert_eq!(
            url,
            "postgres://u:p@db/x?sslmode=require&application_name=a"
        );
        assert_eq!(root.as_deref(), Some("/etc/my ca.pem"));
        assert_eq!(
            split_url("postgresql://u@db/x?sslrootcert=/ca.pem"),
            ("postgresql://u@db/x".into(), Some("/ca.pem".into()))
        );
        for untouched in [
            "postgres://u:p@db/x",
            "postgres://u:pa?ss@db/x",
            "host=db user=u sslmode=disable",
        ] {
            assert_eq!(split_url(untouched), (untouched.to_string(), None));
        }
    }

    #[test]
    fn root_certificates_must_hold_a_certificate() {
        assert!(connector(Some(b"not a certificate")).is_err());
        assert!(connector(None).is_ok());
    }
}

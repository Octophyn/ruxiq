//! TLS for the listeners (feature `tls`, on by default).
//!
//! [`TlsConfig`] loads a PEM certificate chain and private key from files (for example a mounted Kubernetes secret),
//! optionally a client CA for mutual TLS, and reloads all of them when the files change. [`TlsListener`] accepts TCP
//! connections and performs handshakes off the accept path, bounded in time and number, so one slow client cannot
//! stall the others.
//!
//! ```no_run
//! # async fn demo(server: ruxiq_serve::Server) -> Result<(), Box<dyn std::error::Error>> {
//! use ruxiq_serve::{Server, TlsConfig};
//!
//! let tls = TlsConfig::from_pem_files("/etc/ruxiq/tls/tls.crt", "/etc/ruxiq/tls/tls.key");
//! let listener = Server::bind("0.0.0.0:8443".parse()?).await?;
//! server.serve_tls(listener, &tls).await?;
//! # Ok(()) }
//! ```

use std::fmt;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock, Weak};
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime};

use rustls::RootCertStore;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use rustls::{ServerConfig, version};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinHandle;
use tokio_rustls::TlsAcceptor;

/// Whether clients must present a certificate signed by the configured client CA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ClientAuth {
    /// Every client must present a valid certificate (mutual TLS).
    Required,
    /// Clients may present a certificate; if they do, it must be valid.
    Optional,
}

/// Why TLS could not be configured.
#[derive(Debug)]
#[non_exhaustive]
pub enum TlsError {
    /// A file could not be read.
    Io {
        /// The file.
        path: PathBuf,
        /// Why it could not be read.
        source: io::Error,
    },
    /// A file held no usable PEM item of the expected kind, or a malformed one.
    Pem {
        /// The file.
        path: PathBuf,
        /// What was wrong with it.
        message: String,
    },
    /// rustls refused the certificate, key or client CA.
    Rustls(String),
}

impl fmt::Display for TlsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TlsError::Io { path, source } => write!(f, "reading {}: {source}", path.display()),
            TlsError::Pem { path, message } => write!(f, "{}: {message}", path.display()),
            TlsError::Rustls(m) => write!(f, "TLS configuration: {m}"),
        }
    }
}

impl std::error::Error for TlsError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TlsError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<TlsError> for io::Error {
    fn from(e: TlsError) -> Self {
        io::Error::new(io::ErrorKind::InvalidInput, e)
    }
}

/// TLS settings for a listener. Only TLS 1.2 and 1.3 are offered.
#[derive(Debug, Clone)]
pub struct TlsConfig {
    cert: PathBuf,
    key: PathBuf,
    client_ca: Option<(PathBuf, ClientAuth)>,
    reload_interval: Option<Duration>,
    handshake_timeout: Duration,
    max_handshakes: usize,
}

impl TlsConfig {
    /// A certificate chain (leaf first) and its private key (PKCS#8, PKCS#1 or SEC1), both PEM files.
    ///
    /// Keep the key out of the image and the configuration: mount it from a secret store with read access for the
    /// server's user only.
    pub fn from_pem_files(cert: impl Into<PathBuf>, key: impl Into<PathBuf>) -> Self {
        Self {
            cert: cert.into(),
            key: key.into(),
            client_ca: None,
            reload_interval: Some(Duration::from_secs(60)),
            handshake_timeout: Duration::from_secs(10),
            max_handshakes: 1024,
        }
    }

    /// Requires clients to present a certificate signed by one of the CAs in this PEM file (mutual TLS).
    pub fn client_ca(mut self, ca: impl Into<PathBuf>) -> Self {
        self.client_ca = Some((ca.into(), ClientAuth::Required));
        self
    }

    /// Like [`client_ca`](Self::client_ca), choosing whether a client certificate is required or optional.
    pub fn client_ca_with(mut self, ca: impl Into<PathBuf>, auth: ClientAuth) -> Self {
        self.client_ca = Some((ca.into(), auth));
        self
    }

    /// How often the files are checked for changes (default 60 s); `None` never reloads. A reload that fails keeps
    /// serving the previous certificate and logs an error.
    pub fn reload_interval(mut self, every: Option<Duration>) -> Self {
        self.reload_interval = every;
        self
    }

    /// The longest a client may take to complete its handshake (default 10 s).
    pub fn handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = timeout;
        self
    }

    /// The most handshakes in progress at once (default 1024); further connections wait to be accepted.
    pub fn max_handshakes(mut self, n: usize) -> Self {
        self.max_handshakes = n.max(1);
        self
    }

    /// Loads and checks the files without serving anything; use it to fail fast at startup.
    pub fn validate(&self) -> Result<(), TlsError> {
        self.server_config(&[]).map(|_| ())
    }

    fn files(&self) -> Vec<&Path> {
        let mut files = vec![self.cert.as_path(), self.key.as_path()];
        if let Some((ca, _)) = &self.client_ca {
            files.push(ca);
        }
        files
    }

    fn server_config(&self, alpn: &[&[u8]]) -> Result<ServerConfig, TlsError> {
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let certs = read_certs(&self.cert)?;
        let key = read_key(&self.key)?;
        let builder = ServerConfig::builder_with_provider(provider.clone())
            .with_protocol_versions(&[&version::TLS13, &version::TLS12])
            .map_err(|e| TlsError::Rustls(e.to_string()))?;
        let builder = match &self.client_ca {
            None => builder.with_no_client_auth(),
            Some((ca, auth)) => {
                let mut roots = RootCertStore::empty();
                for cert in read_certs(ca)? {
                    roots.add(cert).map_err(|e| {
                        TlsError::Rustls(format!("client CA {}: {e}", ca.display()))
                    })?;
                }
                let verifier =
                    WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider);
                let verifier = match auth {
                    ClientAuth::Required => verifier,
                    ClientAuth::Optional => verifier.allow_unauthenticated(),
                }
                .build()
                .map_err(|e| TlsError::Rustls(e.to_string()))?;
                builder.with_client_cert_verifier(verifier)
            }
        };
        let mut config = builder
            .with_single_cert(certs, key)
            .map_err(|e| TlsError::Rustls(e.to_string()))?;
        config.alpn_protocols = alpn.iter().map(|p| p.to_vec()).collect();
        Ok(config)
    }
}

fn read(path: &Path) -> Result<Vec<u8>, TlsError> {
    std::fs::read(path).map_err(|source| TlsError::Io {
        path: path.to_owned(),
        source,
    })
}

fn read_certs(path: &Path) -> Result<Vec<CertificateDer<'static>>, TlsError> {
    let pem = read(path)?;
    let certs = CertificateDer::pem_slice_iter(&pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| TlsError::Pem {
            path: path.to_owned(),
            message: e.to_string(),
        })?;
    if certs.is_empty() {
        return Err(TlsError::Pem {
            path: path.to_owned(),
            message: "no CERTIFICATE found".into(),
        });
    }
    Ok(certs)
}

fn read_key(path: &Path) -> Result<PrivateKeyDer<'static>, TlsError> {
    let pem = read(path)?;
    PrivateKeyDer::from_pem_slice(&pem).map_err(|e| TlsError::Pem {
        path: path.to_owned(),
        message: format!("no usable private key: {e}"),
    })
}

fn modified(files: &[&Path]) -> Vec<Option<SystemTime>> {
    files
        .iter()
        .map(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok())
        .collect()
}

type Shared = Arc<RwLock<Arc<ServerConfig>>>;

/// A loaded configuration that follows file changes for as long as it is alive.
struct Reloading {
    current: Shared,
    _watcher: Option<AbortOnDrop>,
}

impl Reloading {
    fn start(config: &TlsConfig, alpn: &'static [&'static [u8]]) -> Result<Self, TlsError> {
        let current: Shared = Arc::new(RwLock::new(Arc::new(config.server_config(alpn)?)));
        let watcher = config.reload_interval.map(|every| {
            let weak: Weak<RwLock<Arc<ServerConfig>>> = Arc::downgrade(&current);
            let config = config.clone();
            AbortOnDrop(tokio::spawn(async move {
                let mut seen = modified(&config.files());
                let mut tick = tokio::time::interval(every);
                tick.tick().await;
                loop {
                    tick.tick().await;
                    let Some(current) = weak.upgrade() else { return };
                    let now = modified(&config.files());
                    if now == seen {
                        continue;
                    }
                    match config.server_config(alpn) {
                        Ok(new) => {
                            *current.write().unwrap_or_else(|p| p.into_inner()) = Arc::new(new);
                            seen = now;
                            tracing::info!(cert = %config.cert.display(), "reloaded TLS certificate");
                        }
                        // a half-written rotation: keep the old certificate and try again next tick
                        Err(e) => tracing::error!(error = %e, "TLS reload failed; still serving the previous certificate"),
                    }
                }
            }))
        });
        Ok(Self {
            current,
            _watcher: watcher,
        })
    }

    fn acceptor(&self) -> TlsAcceptor {
        TlsAcceptor::from(
            self.current
                .read()
                .unwrap_or_else(|p| p.into_inner())
                .clone(),
        )
    }
}

struct AbortOnDrop(JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// ALPN for HTTP servers: HTTP/2 and HTTP/1.1.
pub(crate) const ALPN_HTTP: &[&[u8]] = &[b"h2", b"http/1.1"];
/// ALPN for gRPC: HTTP/2 only.
pub const ALPN_H2: &[&[u8]] = &[b"h2"];

/// A TLS connection accepted by a [`TlsListener`].
pub struct TlsStream {
    inner: tokio_rustls::server::TlsStream<TcpStream>,
    peer: SocketAddr,
}

impl TlsStream {
    /// The client's address.
    pub fn peer_addr(&self) -> SocketAddr {
        self.peer
    }

    /// The client's certificate chain, leaf first, when it presented one (mutual TLS).
    pub fn peer_certificates(&self) -> Option<&[CertificateDer<'static>]> {
        self.inner.get_ref().1.peer_certificates()
    }

    /// The negotiated ALPN protocol, if any.
    pub fn alpn_protocol(&self) -> Option<&[u8]> {
        self.inner.get_ref().1.alpn_protocol()
    }
}

impl fmt::Debug for TlsStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsStream")
            .field("peer", &self.peer)
            .finish_non_exhaustive()
    }
}

impl AsyncRead for TlsStream {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_read(cx, buf)
    }
}

impl AsyncWrite for TlsStream {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write(cx, buf)
    }
    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(cx)
    }
    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(cx)
    }
    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.inner).poll_write_vectored(cx, bufs)
    }
    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }
}

/// Accepts TCP connections and completes TLS handshakes in the background.
///
/// Implements [`axum::serve::Listener`], so it can serve any axum router; [`TlsListener::into_stream`] yields
/// connections as a stream for servers such as tonic.
pub struct TlsListener {
    rx: mpsc::Receiver<TlsStream>,
    local: SocketAddr,
    _accept: AbortOnDrop,
    _reloading: Arc<Reloading>,
}

impl TlsListener {
    /// Wraps a bound TCP listener, offering HTTP/2 and HTTP/1.1 through ALPN.
    pub fn new(listener: TcpListener, config: &TlsConfig) -> Result<Self, TlsError> {
        Self::with_alpn(listener, config, ALPN_HTTP)
    }

    /// Wraps a bound TCP listener with these ALPN protocols (for example [`ALPN_H2`] for gRPC).
    pub fn with_alpn(
        listener: TcpListener,
        config: &TlsConfig,
        alpn: &'static [&'static [u8]],
    ) -> Result<Self, TlsError> {
        let local = listener
            .local_addr()
            .map_err(|e| TlsError::Rustls(format!("listener has no local address: {e}")))?;
        let reloading = Arc::new(Reloading::start(config, alpn)?);
        let (tx, rx) = mpsc::channel(128);
        let handshakes = Arc::new(Semaphore::new(config.max_handshakes));
        let timeout = config.handshake_timeout;
        let accept_reloading = reloading.clone();
        let accept = tokio::spawn(async move {
            loop {
                let Ok(permit) = handshakes.clone().acquire_owned().await else {
                    return;
                };
                let (tcp, peer) = match listener.accept().await {
                    Ok(conn) => conn,
                    Err(e) => {
                        // out of file descriptors and the like: back off instead of spinning
                        tracing::error!(error = %e, "accepting a TCP connection failed");
                        tokio::time::sleep(Duration::from_millis(500)).await;
                        continue;
                    }
                };
                let _ = tcp.set_nodelay(true);
                let acceptor = accept_reloading.acceptor();
                let tx = tx.clone();
                tokio::spawn(async move {
                    let _permit = permit;
                    match tokio::time::timeout(timeout, acceptor.accept(tcp)).await {
                        Ok(Ok(inner)) => {
                            let _ = tx.send(TlsStream { inner, peer }).await;
                        }
                        Ok(Err(e)) => tracing::debug!(%peer, error = %e, "TLS handshake failed"),
                        Err(_) => tracing::debug!(%peer, "TLS handshake timed out"),
                    }
                });
            }
        });
        Ok(Self {
            rx,
            local,
            _accept: AbortOnDrop(accept),
            _reloading: reloading,
        })
    }

    /// The connections as a stream of `io::Result`s (never an error), for servers that take an incoming stream.
    pub fn into_stream(
        self,
    ) -> impl futures_util::Stream<Item = io::Result<TlsStream>> + Send + 'static {
        futures_util::stream::unfold(self, |mut l| async move {
            let s = l.rx.recv().await?;
            Some((Ok(s), l))
        })
    }
}

impl axum::serve::Listener for TlsListener {
    type Io = TlsStream;
    type Addr = SocketAddr;

    async fn accept(&mut self) -> (Self::Io, Self::Addr) {
        match self.rx.recv().await {
            Some(s) => {
                let peer = s.peer;
                (s, peer)
            }
            // the accept task only ends when this listener is dropped
            None => std::future::pending().await,
        }
    }

    fn local_addr(&self) -> io::Result<Self::Addr> {
        Ok(self.local)
    }
}

use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use reqwest::Url;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};

use crate::ToolError;

/// Decides which URLs tools may reach: http(s) only, optionally a fixed list of hosts, and (unless allowed)
/// only hosts that resolve to public addresses, checked after DNS lookup.
#[derive(Clone, Default)]
pub(crate) struct Egress {
    pub hosts: Option<Vec<String>>,
    pub allow_private: bool,
}

pub(crate) fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let o = v.octets();
            !(v.is_loopback()
                || v.is_private()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_broadcast()
                || v.is_multicast()
                || o[0] == 0
                || (o[0] == 100 && (64..128).contains(&o[1])))
        }
        IpAddr::V6(v) => {
            if let Some(m) = v.to_ipv4_mapped() {
                return is_public(IpAddr::V4(m));
            }
            let seg = v.segments()[0];
            !(v.is_loopback()
                || v.is_unspecified()
                || v.is_multicast()
                || (seg & 0xfe00) == 0xfc00 // unique local
                || (seg & 0xffc0) == 0xfe80) // link local
        }
    }
}

/// Resolves host names for an HTTP client and refuses any that resolve to a non-public address. Checking at connect
/// time closes the gap a separate check leaves: a name that resolves to a public address for the check and to an
/// internal one for the connection (DNS rebinding).
struct PublicOnly;

impl Resolve for PublicOnly {
    fn resolve(&self, name: Name) -> Resolving {
        Box::pin(async move {
            let host = name.as_str().to_string();
            let addrs: Vec<SocketAddr> =
                tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            if addrs.is_empty() || addrs.iter().any(|a| !is_public(a.ip())) {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("`{host}` resolves to a non-public address"),
                ))
                    as Box<dyn std::error::Error + Send + Sync>);
            }
            Ok(Box::new(addrs.into_iter()) as Addrs)
        })
    }
}

impl Egress {
    /// An HTTP client that keeps to this policy at connect time: no redirects, and unless private addresses are
    /// allowed, names are resolved only to public addresses and proxies are not used (through a proxy the address
    /// could not be checked).
    pub fn client(&self, timeout: Duration) -> reqwest::Client {
        let mut b = reqwest::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(timeout)
            .user_agent("ruxiq-agent");
        if !self.allow_private {
            b = b.dns_resolver(Arc::new(PublicOnly)).no_proxy();
        }
        b.build().expect("static client configuration")
    }

    pub async fn check(&self, raw: &str) -> Result<Url, ToolError> {
        let url =
            Url::parse(raw).map_err(|e| ToolError::InvalidInput(format!("invalid URL: {e}")))?;
        if !matches!(url.scheme(), "http" | "https") {
            return Err(ToolError::InvalidInput(
                "only http and https URLs are supported".into(),
            ));
        }
        let host = url
            .host_str()
            .ok_or_else(|| ToolError::InvalidInput("the URL has no host".into()))?
            .to_string();
        if let Some(hosts) = &self.hosts
            && !hosts.iter().any(|h| h.eq_ignore_ascii_case(&host))
        {
            return Err(ToolError::InvalidInput(format!(
                "`{host}` is not an allowed host"
            )));
        }
        if !self.allow_private {
            let port = url.port_or_known_default().unwrap_or(80);
            let addrs: Vec<_> = tokio::net::lookup_host((host.as_str(), port))
                .await
                .map_err(|e| ToolError::transient(format!("could not resolve `{host}`: {e}")))?
                .collect();
            if addrs.is_empty() || addrs.iter().any(|s| !is_public(s.ip())) {
                return Err(ToolError::Denied(format!(
                    "`{host}` resolves to a non-public address"
                )));
            }
        }
        Ok(url)
    }
}

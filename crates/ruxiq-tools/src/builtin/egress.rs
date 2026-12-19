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
                || o[0] >= 240 // reserved
                || (o[0] == 100 && (64..128).contains(&o[1])) // carrier-grade NAT
                || (o[0] == 192 && o[1] == 0 && o[2] == 0) // IETF protocol assignments
                || (o[0] == 198 && (o[1] == 18 || o[1] == 19))) // benchmarking
        }
        IpAddr::V6(v) => {
            if let Some(m) = v.to_ipv4_mapped() {
                return is_public(IpAddr::V4(m));
            }
            let s = v.segments();
            let embedded = |hi: u16, lo: u16| {
                IpAddr::V4(std::net::Ipv4Addr::new(
                    (hi >> 8) as u8,
                    hi as u8,
                    (lo >> 8) as u8,
                    lo as u8,
                ))
            };
            // addresses that carry an IPv4 address and can reach it: NAT64 (64:ff9b::/96 and the local-use
            // 64:ff9b:1::/48), 6to4 (2002::/16) and the deprecated IPv4-compatible form (::a.b.c.d)
            if s[0] == 0x64 && s[1] == 0xff9b {
                return s[2] != 1 && is_public(embedded(s[6], s[7]));
            }
            if s[0] == 0x2002 {
                return is_public(embedded(s[1], s[2]));
            }
            if s[..6] == [0; 6] && !v.is_loopback() && !v.is_unspecified() {
                return is_public(embedded(s[6], s[7]));
            }
            !(v.is_loopback()
                || v.is_unspecified()
                || v.is_multicast()
                || (s[0] & 0xfe00) == 0xfc00 // unique local
                || (s[0] & 0xffc0) == 0xfe80 // link local
                || (s[0] & 0xffc0) == 0xfec0 // site local (deprecated)
                || (s[0] == 0x2001 && s[1] == 0x0db8)) // documentation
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

#[cfg(test)]
mod tests {
    use super::is_public;

    fn public(s: &str) -> bool {
        is_public(s.parse().unwrap())
    }

    #[test]
    fn internal_addresses_are_refused_however_they_are_written() {
        for ip in [
            "127.0.0.1",
            "10.1.2.3",
            "169.254.169.254",
            "100.64.0.1",
            "198.18.0.1",
            "240.0.0.1",
            "::1",
            "::",
            "fd00::1",
            "fe80::1",
            "::ffff:127.0.0.1",
            "::127.0.0.1",
            "64:ff9b::a9fe:a9fe", // NAT64 → 169.254.169.254
            "64:ff9b::7f00:1",    // NAT64 → 127.0.0.1
            "64:ff9b:1::1",       // NAT64 local use
            "2002:7f00:1::1",     // 6to4 → 127.0.0.1
            "2002:a00:1::1",      // 6to4 → 10.0.0.1
        ] {
            assert!(!public(ip), "{ip} must not be public");
        }
    }

    #[test]
    fn public_addresses_are_allowed() {
        for ip in [
            "1.1.1.1",
            "93.184.216.34",
            "2606:4700:4700::1111",
            "64:ff9b::101:101", // NAT64 → 1.1.1.1
            "2002:101:101::1",  // 6to4 → 1.1.1.1
        ] {
            assert!(public(ip), "{ip} must be public");
        }
    }
}

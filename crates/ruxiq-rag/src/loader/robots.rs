//! A small robots.txt parser following RFC 9309: user-agent groups, longest
//! match wins, `Allow` beats `Disallow` on ties, `*` and `$` in patterns,
//! plus `Crawl-delay` and `Sitemap` lines.

#[derive(Debug, Default, Clone)]
struct Group {
    agents: Vec<String>,
    /// (allow, pattern)
    rules: Vec<(bool, String)>,
    crawl_delay: Option<f64>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct Robots {
    groups: Vec<Group>,
    pub sitemaps: Vec<String>,
    /// Treat every path as disallowed (used when robots.txt cannot be fetched reliably).
    deny_all: bool,
}

impl Robots {
    pub fn allow_all() -> Self {
        Self::default()
    }

    pub fn deny_all() -> Self {
        Self {
            deny_all: true,
            ..Self::default()
        }
    }

    pub fn parse(text: &str) -> Self {
        let mut robots = Robots::default();
        let mut current: Option<Group> = None;
        let mut collecting_agents = false;

        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or_default().trim();
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let (key, value) = (key.trim().to_lowercase(), value.trim());
            match key.as_str() {
                "user-agent" => {
                    if !collecting_agents {
                        robots.groups.extend(current.take());
                        current = Some(Group::default());
                    }
                    collecting_agents = true;
                    if let Some(g) = &mut current {
                        g.agents.push(value.to_lowercase());
                    }
                }
                "allow" | "disallow" => {
                    collecting_agents = false;
                    if let Some(g) = &mut current {
                        // an empty Disallow means "nothing is disallowed"
                        if !value.is_empty() {
                            g.rules.push((key == "allow", value.to_owned()));
                        }
                    }
                }
                "crawl-delay" => {
                    collecting_agents = false;
                    if let (Some(g), Ok(d)) = (&mut current, value.parse::<f64>())
                        && d.is_finite()
                        && d >= 0.0
                    {
                        g.crawl_delay = Some(d);
                    }
                }
                "sitemap" if !value.is_empty() => robots.sitemaps.push(value.to_owned()),
                _ => {}
            }
        }
        robots.groups.extend(current);
        robots
    }

    /// The group that applies to `user_agent`: the one naming it most specifically, else `*`.
    fn group_for(&self, user_agent: &str) -> Option<&Group> {
        let ua = user_agent.to_lowercase();
        let named = self
            .groups
            .iter()
            .filter_map(|g| {
                g.agents
                    .iter()
                    .filter(|a| *a != "*" && !a.is_empty() && ua.contains(a.as_str()))
                    .map(|a| a.len())
                    .max()
                    .map(|len| (len, g))
            })
            .max_by_key(|(len, _)| *len)
            .map(|(_, g)| g);
        named.or_else(|| {
            self.groups
                .iter()
                .find(|g| g.agents.iter().any(|a| a == "*"))
        })
    }

    /// `path` includes the query string, e.g. `/a/b?x=1`.
    pub fn allowed(&self, user_agent: &str, path: &str) -> bool {
        if self.deny_all {
            return false;
        }
        let Some(group) = self.group_for(user_agent) else {
            return true;
        };
        let best = group
            .rules
            .iter()
            .filter(|(_, pattern)| matches_pattern(pattern, path))
            // longest pattern wins; on equal length, Allow wins
            .max_by_key(|(allow, pattern)| (pattern.len(), *allow));
        best.is_none_or(|(allow, _)| *allow)
    }

    pub fn crawl_delay(&self, user_agent: &str) -> Option<f64> {
        self.group_for(user_agent).and_then(|g| g.crawl_delay)
    }
}

/// Matches a robots pattern (prefix match; `*` wildcard; trailing `$` anchors the end).
fn matches_pattern(pattern: &str, path: &str) -> bool {
    let (pattern, anchored) = match pattern.strip_suffix('$') {
        Some(p) => (p, true),
        None => (pattern, false),
    };
    let segments: Vec<&str> = pattern.split('*').collect();
    let first = segments[0];
    if !path.starts_with(first) {
        return false;
    }
    let mut pos = first.len();
    if segments.len() == 1 {
        return !anchored || path.len() == pos;
    }
    for segment in &segments[1..segments.len() - 1] {
        match path[pos..].find(segment) {
            Some(found) => pos += found + segment.len(),
            None => return false,
        }
    }
    let last = segments[segments.len() - 1];
    if anchored {
        path.len() >= pos + last.len() && path.ends_with(last)
    } else {
        last.is_empty() || path[pos..].contains(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const UA: &str = "ruxiq-rag/0.1 (+https://example.com)";

    #[test]
    fn empty_and_missing_rules_allow_everything() {
        assert!(Robots::allow_all().allowed(UA, "/anything"));
        assert!(Robots::parse("").allowed(UA, "/x"));
        assert!(Robots::parse("User-agent: *\nDisallow:\n").allowed(UA, "/x"));
    }

    #[test]
    fn disallow_prefixes_and_allow_overrides_by_length() {
        let r = Robots::parse("User-agent: *\nDisallow: /private/\nAllow: /private/public/\n");
        assert!(r.allowed(UA, "/index.html"));
        assert!(!r.allowed(UA, "/private/secret"));
        assert!(r.allowed(UA, "/private/public/page"));
        assert!(
            r.allowed(UA, "/privateer"),
            "prefix must match the slash too"
        );
    }

    #[test]
    fn tie_goes_to_allow() {
        let r = Robots::parse("User-agent: *\nDisallow: /page\nAllow: /page\n");
        assert!(r.allowed(UA, "/page"));
    }

    #[test]
    fn wildcards_and_end_anchors() {
        let r = Robots::parse(
            "User-agent: *\nDisallow: /*.pdf$\nDisallow: /tmp*/cache\nDisallow: /search?\n",
        );
        assert!(!r.allowed(UA, "/docs/file.pdf"));
        assert!(r.allowed(UA, "/docs/file.pdf.html"));
        assert!(!r.allowed(UA, "/tmp123/cache"));
        assert!(r.allowed(UA, "/tmp123/other"));
        assert!(!r.allowed(UA, "/search?q=1"));
        assert!(r.allowed(UA, "/search"));
    }

    #[test]
    fn the_most_specific_user_agent_group_wins() {
        let r = Robots::parse(
            "User-agent: *\nDisallow: /\n\nUser-agent: ruxiq\nDisallow: /admin\n\nUser-agent: ruxiq-rag\nAllow: /\n",
        );
        assert!(
            r.allowed(UA, "/admin"),
            "ruxiq-rag group is the longest match and allows all"
        );
        assert!(!r.allowed("other-bot/1.0", "/page"));
        let only_star = Robots::parse("User-agent: *\nDisallow: /admin\n");
        assert!(!only_star.allowed(UA, "/admin/x"));
    }

    #[test]
    fn consecutive_user_agents_share_a_group() {
        let r = Robots::parse("User-agent: bot-a\nUser-agent: ruxiq-rag\nDisallow: /x\n");
        assert!(!r.allowed(UA, "/x"));
        assert!(r.allowed("unrelated", "/x"));
    }

    #[test]
    fn comments_case_crawl_delay_and_sitemaps() {
        let r = Robots::parse(
            "# hi\nUSER-AGENT: *  # everyone\nDISALLOW: /a # no\nCrawl-delay: 2.5\nSitemap: https://e.com/s.xml\nsitemap: https://e.com/t.xml\nCrawl-delay: nonsense\n",
        );
        assert!(!r.allowed(UA, "/a"));
        assert_eq!(r.crawl_delay(UA), Some(2.5));
        assert_eq!(r.sitemaps, ["https://e.com/s.xml", "https://e.com/t.xml"]);
    }

    #[test]
    fn deny_all_blocks_everything() {
        assert!(!Robots::deny_all().allowed(UA, "/"));
    }
}

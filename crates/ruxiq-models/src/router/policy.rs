/// What the router does when a route fails.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoutingPolicy {
    /// Try the next route after a failure instead of returning the error.
    pub fallback_on_error: bool,
    /// Upper bound on routes tried per request; `None` tries them all.
    pub max_attempts: Option<usize>,
}

impl Default for RoutingPolicy {
    fn default() -> Self {
        Self {
            fallback_on_error: true,
            max_attempts: None,
        }
    }
}

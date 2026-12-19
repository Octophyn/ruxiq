/// How the router picks which route to try first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum RoutingStrategy {
    /// Rotate the starting route on every request.
    RoundRobin,
    /// Always start with the first registered route.
    #[default]
    Fallback,
    /// Start with the cheapest route (by `cost_per_1k_tokens`).
    CostBased,
}

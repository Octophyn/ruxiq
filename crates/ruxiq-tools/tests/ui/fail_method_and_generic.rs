struct S;

impl S {
    /// A method.
    #[ruxiq_tools::tool]
    async fn m(&self, x: u32) -> u32 {
        x
    }
}

/// Generic.
#[ruxiq_tools::tool]
async fn g<T: Default>(x: u32) -> u32 {
    x
}

/// Pattern parameter.
#[ruxiq_tools::tool]
async fn p((a, b): (u32, u32)) -> u32 {
    a + b
}

fn main() {}

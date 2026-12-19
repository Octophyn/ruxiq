/// Bad risk.
#[ruxiq_tools::tool(risk = Scary)]
async fn a(x: u32) -> u32 {
    x
}

/// Unknown option.
#[ruxiq_tools::tool(fast)]
async fn b(x: u32) -> u32 {
    x
}

/// Documents a missing parameter.
///
/// # Arguments
/// * `y` - Not here.
#[ruxiq_tools::tool]
async fn c(x: u32) -> u32 {
    x
}

/// Unknown arg option.
#[ruxiq_tools::tool]
async fn d(#[arg(optional)] x: u32) -> u32 {
    x
}

fn main() {}

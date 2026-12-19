/// Borrowed arguments.
#[ruxiq_tools::tool]
async fn shout(text: &str) -> String {
    text.to_uppercase()
}

fn main() {}

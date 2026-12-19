use ruxiq_tools::ToolArgs;

#[derive(ToolArgs)]
struct Tuple(String);

#[derive(ToolArgs)]
enum E {
    A,
}

#[derive(ToolArgs)]
struct Generic<T> {
    x: T,
}

#[derive(ToolArgs)]
struct Borrowed<'a> {
    x: &'a str,
}

fn main() {}

//! `#[derive(GraphState)]`: what it accepts and what it refuses, checked with trybuild.

#[test]
fn graph_state_derive_accepts_good_input_and_explains_bad_input() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/pass_*.rs");
    t.compile_fail("tests/ui/fail_*.rs");
}

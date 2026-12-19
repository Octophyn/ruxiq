use ruxiq_tools::{Principal, permission_matches};

#[test]
fn wildcards_match_whole_segments() {
    assert!(permission_matches("*", "anything:at:all"));
    assert!(permission_matches(
        "agents:support:run",
        "agents:support:run"
    ));
    assert!(permission_matches("agents:*:run", "agents:support:run"));
    assert!(!permission_matches(
        "agents:*:run",
        "agents:support:approve"
    ));
    assert!(!permission_matches("agents:*:run", "agents:run"));
    assert!(
        !permission_matches("agents:*:run", "agents:a:b:run"),
        "a middle * is exactly one segment"
    );
    assert!(permission_matches("refunds:*", "refunds:write"));
    assert!(
        permission_matches("refunds:*", "refunds:admin:read"),
        "a trailing * covers the rest"
    );
    assert!(!permission_matches("refunds:*", "refunds"));
    assert!(!permission_matches("refunds:*", "payments:write"));
    assert!(!permission_matches("agents:support", "agents:support:run"));
    assert!(!permission_matches("agents:support:run", "agents:support"));
    assert!(
        !permission_matches("agent*:x", "agents:x"),
        "partial-segment wildcards are not patterns"
    );
}

#[test]
fn principals_use_patterns_but_required_permissions_are_literal() {
    let p = Principal::anonymous().grant("agents:*:run");
    assert!(p.missing(&["agents:support:run".to_string()]).is_none());
    assert_eq!(
        p.missing(&["agents:support:approve".to_string()]),
        Some("agents:support:approve")
    );
    // a caller cannot satisfy a requirement by asking for a wildcard
    let q = Principal::anonymous().grant("agents:support:run");
    assert!(q.missing(&["agents:*:run".to_string()]).is_some());
}

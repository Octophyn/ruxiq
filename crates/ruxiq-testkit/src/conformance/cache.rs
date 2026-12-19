//! A behaviour suite every [`Cache`] must pass: `ruxiq_testkit::conformance::cache(|| async { MyCache::fresh().await })`.
//! The factory must return an **empty** cache each time it is called. Scenarios use real (short) sleeps for expiry.

use std::future::Future;
use std::time::Duration;

use serde_json::json;

use ruxiq_cache::Cache;

/// Runs every scenario against fresh caches made by `fresh`.
pub async fn cache<C, F, Fut>(fresh: F)
where
    C: Cache,
    F: Fn() -> Fut,
    Fut: Future<Output = C>,
{
    let c = fresh().await;
    assert_eq!(c.get("k").await, None, "[get] unknown key");
    c.put("k", json!({"a": [1, 2, {"b": "héllo"}]}), None).await;
    assert_eq!(
        c.get("k").await,
        Some(json!({"a": [1, 2, {"b": "héllo"}]})),
        "[round trip] JSON values come back exactly"
    );
    c.put("k", json!(2), None).await;
    assert_eq!(c.get("k").await, Some(json!(2)), "[put] replaces");

    c.put("short", json!(1), Some(Duration::from_secs(1))).await;
    c.put("long", json!(1), Some(Duration::from_secs(60))).await;
    assert_eq!(
        c.get("short").await,
        Some(json!(1)),
        "[ttl] present before it expires"
    );
    tokio::time::sleep(Duration::from_millis(1300)).await;
    assert_eq!(c.get("short").await, None, "[ttl] gone after it expires");
    assert_eq!(
        c.get("long").await,
        Some(json!(1)),
        "[ttl] other entries unaffected"
    );
    assert_eq!(
        c.get("k").await,
        Some(json!(2)),
        "[ttl] entries without a ttl never expire"
    );

    assert!(
        c.invalidate("k").await,
        "[invalidate] true when something was removed"
    );
    assert!(
        !c.invalidate("k").await,
        "[invalidate] false when nothing was"
    );
    assert_eq!(c.get("k").await, None);

    for key in ["tool/acme/a", "tool/acme/b", "tool/other/a", "llm/acme/a"] {
        c.put(key, json!(key), None).await;
    }
    assert_eq!(
        c.invalidate_prefix("tool/acme/").await,
        2,
        "[prefix] removes exactly the matching keys and counts them"
    );
    assert_eq!(c.get("tool/acme/a").await, None);
    assert_eq!(
        c.get("tool/other/a").await,
        Some(json!("tool/other/a")),
        "[prefix] other keys remain"
    );
    assert_eq!(c.invalidate_prefix("nothing/").await, 0);
    // a prefix is literal text, not a pattern
    c.put("p%q_r", json!(1), None).await;
    c.put("pXqYr", json!(1), None).await;
    assert_eq!(
        c.invalidate_prefix("p%q_").await,
        1,
        "[prefix] `%` and `_` are ordinary characters"
    );
    assert_eq!(c.get("pXqYr").await, Some(json!(1)));

    // statistics: get counts, peek does not
    let before = c.stats();
    c.get("long").await;
    c.get("absent").await;
    let mid = c.stats();
    assert_eq!(
        (mid.hits - before.hits, mid.misses - before.misses),
        (1, 1),
        "[stats] get counts a hit and a miss"
    );
    c.peek("long").await;
    c.peek("absent").await;
    let after = c.stats();
    assert_eq!(
        (after.hits, after.misses),
        (mid.hits, mid.misses),
        "[stats] peek is not counted"
    );
}

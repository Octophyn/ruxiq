use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use ruxiq_tools::{
    CancelToken, FnTool, Health, KeywordSelector, NoArgs, Principal, RegistryConfig, RetryPolicy,
    Risk, Tool, ToolContext, ToolError, ToolOutput, ToolRegistry, ToolSpec,
};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Echo {
    text: String,
}

fn echo() -> FnTool<Echo, String> {
    FnTool::new("echo", "Repeats the text back", |a: Echo| async move {
        Ok(a.text)
    })
}

fn registry() -> ToolRegistry {
    ToolRegistry::new()
}

fn counter() -> Arc<AtomicUsize> {
    Arc::new(AtomicUsize::new(0))
}

fn ctx() -> ToolContext {
    ToolContext::new("test-call")
}

fn simple(name: &str, description: &str) -> FnTool<NoArgs, i32> {
    FnTool::new(name, description, |_: NoArgs| async move { Ok(1) })
}

// ----------------------------------------------------------------- management

#[tokio::test]
async fn tools_are_registered_listed_updated_and_removed() {
    let r = registry();
    r.register(Arc::new(echo().version("1.0.0").tag("text")))
        .unwrap();
    r.register(Arc::new(simple("ping", "Checks liveness")))
        .unwrap();
    assert_eq!(
        (r.len(), r.contains("echo"), r.is_empty()),
        (2, true, false)
    );
    assert_eq!(
        r.list().iter().map(|s| s.name.as_str()).collect::<Vec<_>>(),
        ["echo", "ping"]
    );
    assert_eq!(r.spec("echo").unwrap().tags, ["text"]);

    let dup = r.register(Arc::new(echo())).unwrap_err();
    assert!(
        matches!(&dup, ToolError::InvalidDefinition(m) if m.contains("already registered")),
        "{dup}"
    );

    let old = r.update(Arc::new(echo().version("2.0.0"))).unwrap();
    assert_eq!(old, "1.0.0");
    assert_eq!(r.spec("echo").unwrap().version, "2.0.0");
    assert!(matches!(
        r.update(Arc::new(simple("ghost", "Never registered"))),
        Err(ToolError::NotFound(_))
    ));
    assert!(
        !r.contains("ghost"),
        "a failed update must not register anything"
    );

    assert!(r.remove("ping") && !r.remove("ping"));
    assert_eq!(r.len(), 1);
}

#[tokio::test]
async fn bad_definitions_are_rejected_at_registration() {
    let r = registry();
    for name in ["has space", "", "dots.no", &"x".repeat(65)] {
        assert!(
            matches!(
                r.register(Arc::new(simple(name, "A fine description"))),
                Err(ToolError::InvalidDefinition(_))
            ),
            "{name:?}"
        );
    }
    assert!(
        matches!(r.register(Arc::new(simple("silent", "   "))), Err(ToolError::InvalidDefinition(m)) if m.contains("description"))
    );

    struct BadSchema(ToolSpec);
    #[async_trait]
    impl Tool for BadSchema {
        fn spec(&self) -> &ToolSpec {
            &self.0
        }
        async fn call(&self, _: &ToolContext, _: Value) -> Result<ToolOutput, ToolError> {
            Ok(ToolOutput::text("x"))
        }
    }
    let bad = BadSchema(ToolSpec::new(
        "broken",
        "Has an invalid schema",
        json!({"type": "nonsense"}),
    ));
    assert!(matches!(
        r.register(Arc::new(bad)),
        Err(ToolError::InvalidDefinition(_))
    ));
    assert!(r.is_empty());
}

#[tokio::test]
async fn disabled_tools_are_hidden_and_refuse_calls_until_re_enabled() {
    let r = registry();
    r.register(Arc::new(echo())).unwrap();
    r.set_enabled("echo", false).unwrap();
    assert!(!r.is_enabled("echo") && r.list().is_empty() && r.all_definitions().is_empty());
    assert!(matches!(
        r.execute("echo", json!({"text": "x"}), &ctx()).await,
        Err(ToolError::Disabled(_))
    ));
    assert!(r.contains("echo"), "disabling is not removal");
    r.set_enabled("echo", true).unwrap();
    assert_eq!(
        r.execute("echo", json!({"text": "x"}), &ctx())
            .await
            .unwrap()
            .text,
        "x"
    );
    assert!(matches!(
        r.set_enabled("nope", true),
        Err(ToolError::NotFound(_))
    ));
}

#[tokio::test]
async fn model_facing_definitions_carry_name_description_and_schema() {
    let r = registry();
    r.register(Arc::new(echo())).unwrap();
    r.register(Arc::new(simple("ping", "Checks liveness")))
        .unwrap();
    let defs = r.definitions(&["ping".into(), "echo".into(), "missing".into()]);
    assert_eq!(
        defs.iter().map(|d| d.name.as_str()).collect::<Vec<_>>(),
        ["ping", "echo"],
        "requested order, unknown names skipped"
    );
    assert_eq!(defs[1].description, "Repeats the text back");
    assert_eq!(defs[1].parameters["properties"]["text"]["type"], "string");
    assert_eq!(r.all_definitions().len(), 2);
}

#[tokio::test]
async fn selection_only_considers_enabled_tools() {
    let r = registry();
    r.register(Arc::new(
        simple("get_weather", "Weather forecast for a city").tag("weather"),
    ))
    .unwrap();
    r.register(Arc::new(
        simple("send_email", "Send an email message").tag("email"),
    ))
    .unwrap();
    let sel = KeywordSelector::new().fallback_all(false);
    assert_eq!(
        r.select(&sel, "what is the weather like", 3),
        ["get_weather"]
    );
    r.set_enabled("get_weather", false).unwrap();
    assert!(r.select(&sel, "what is the weather like", 3).is_empty());
}

// ------------------------------------------------------------------ execution

#[tokio::test]
async fn a_successful_call_reports_text_attempts_and_cost() {
    let r = registry();
    r.register(Arc::new(echo().cost(2.5))).unwrap();
    let run = r
        .execute("echo", json!({"text": "hello"}), &ctx())
        .await
        .unwrap();
    assert_eq!(
        (run.text.as_str(), run.truncated, run.attempts, run.cost),
        ("hello", false, 1, 2.5)
    );
    assert_eq!(run.output.value, json!("hello"));
    let stats = r.stats("echo").unwrap();
    assert_eq!((stats.calls, stats.successes, stats.failures), (1, 1, 0));
    assert!(
        matches!(r.execute("nope", json!({}), &ctx()).await, Err(ToolError::NotFound(n)) if n == "nope")
    );
    assert!(r.stats("nope").is_none());
}

#[tokio::test]
async fn arguments_are_validated_before_the_tool_runs() {
    let calls = counter();
    let c = calls.clone();
    let r = registry();
    r.register(Arc::new(FnTool::new(
        "echo",
        "Repeats text",
        move |a: Echo| {
            c.fetch_add(1, Ordering::SeqCst);
            async move { Ok(a.text) }
        },
    )))
    .unwrap();

    for bad in [json!({}), json!({"text": 5}), json!("string")] {
        let err = r.execute("echo", bad.clone(), &ctx()).await.unwrap_err();
        assert!(matches!(err, ToolError::InvalidInput(_)), "{bad}: {err}");
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "the function never saw invalid input"
    );
    r.execute("echo", json!({"text": "ok"}), &ctx())
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    // stray arguments are tolerated (and ignored) unless the argument type forbids them
    r.execute("echo", json!({"text": "ok", "extra": 1}), &ctx())
        .await
        .unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(r.stats("echo").unwrap().failures, 3);
}

#[tokio::test]
async fn permissions_gate_access_before_anything_runs() {
    let calls = counter();
    let c = calls.clone();
    let r = registry();
    r.register(Arc::new(
        FnTool::new("wipe", "Deletes the scratch directory", move |_: NoArgs| {
            c.fetch_add(1, Ordering::SeqCst);
            async move { Ok("done") }
        })
        .permission("fs:write")
        .risk(Risk::Dangerous),
    ))
    .unwrap();
    let call = |p: Principal| {
        let r = r.clone();
        async move {
            r.execute("wipe", json!({}), &ToolContext::new("c").with_principal(p))
                .await
        }
    };

    let denied = call(Principal::anonymous().grant("fs:read"))
        .await
        .unwrap_err();
    assert!(
        matches!(&denied, ToolError::Denied(m) if m.contains("fs:write")),
        "{denied}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    call(Principal::anonymous().grant("fs:write"))
        .await
        .unwrap();
    call(Principal::superuser()).await.unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(r.spec("wipe").unwrap().risk, Risk::Dangerous);
}

#[tokio::test]
async fn panicking_tools_fail_the_call_not_the_caller() {
    let r = registry();
    r.register(Arc::new(FnTool::new(
        "crash",
        "Always panics",
        |_: NoArgs| async move {
            if true {
                panic!("boom");
            }
            Ok(1)
        },
    )))
    .unwrap();
    let err = r.execute("crash", json!({}), &ctx()).await.unwrap_err();
    assert!(
        matches!(&err, ToolError::Failed { message, retryable: false } if message.contains("crashed") && message.contains("boom")),
        "{err}"
    );
    assert!(
        r.execute("crash", json!({}), &ctx())
            .await
            .unwrap_err()
            .to_string()
            .contains("boom"),
        "and it can be called again"
    );
}

// -------------------------------------------------------- time, cancel, retry

fn sleeper(name: &str, sleep: Duration) -> FnTool<NoArgs, &'static str> {
    FnTool::new(name, "Sleeps for a while", move |_: NoArgs| async move {
        tokio::time::sleep(sleep).await;
        Ok("woke")
    })
}

#[tokio::test(start_paused = true)]
async fn slow_tools_time_out_using_their_own_limit_or_the_registry_default() {
    let r = ToolRegistry::with_config({
        let mut v = RegistryConfig::default();
        v.default_timeout = Some(Duration::from_secs(5));
        v
    });
    r.register(Arc::new(
        sleeper("own_limit", Duration::from_secs(60)).timeout(Duration::from_secs(1)),
    ))
    .unwrap();
    r.register(Arc::new(sleeper("default_limit", Duration::from_secs(60))))
        .unwrap();
    r.register(Arc::new(sleeper("fast_enough", Duration::from_secs(2))))
        .unwrap();

    assert_eq!(
        r.execute("own_limit", json!({}), &ctx()).await.unwrap_err(),
        ToolError::Timeout(Duration::from_secs(1))
    );
    assert_eq!(
        r.execute("default_limit", json!({}), &ctx())
            .await
            .unwrap_err(),
        ToolError::Timeout(Duration::from_secs(5))
    );
    assert_eq!(
        r.execute("fast_enough", json!({}), &ctx())
            .await
            .unwrap()
            .text,
        "woke"
    );
}

#[tokio::test(start_paused = true)]
async fn cancellation_stops_a_running_tool_and_prevents_a_new_one() {
    let r = registry();
    r.register(Arc::new(
        sleeper("slow", Duration::from_secs(3600)).timeout(Duration::from_secs(7200)),
    ))
    .unwrap();
    let token = CancelToken::new();
    let c = ToolContext::new("c").with_cancel(token.clone());

    let running = {
        let (r, c) = (r.clone(), c.clone());
        tokio::spawn(async move { r.execute("slow", json!({}), &c).await })
    };
    tokio::time::sleep(Duration::from_secs(1)).await;
    token.cancel();
    assert_eq!(running.await.unwrap().unwrap_err(), ToolError::Cancelled);

    let started = tokio::time::Instant::now();
    assert_eq!(
        r.execute("slow", json!({}), &c).await.unwrap_err(),
        ToolError::Cancelled,
        "an already-cancelled token never starts the tool"
    );
    assert_eq!(started.elapsed(), Duration::ZERO);
}

fn flaky(
    name: &str,
    failures: usize,
    calls: Arc<AtomicUsize>,
    retryable: bool,
) -> FnTool<NoArgs, &'static str> {
    FnTool::new(name, "Fails a few times first", move |_: NoArgs| {
        let n = calls.fetch_add(1, Ordering::SeqCst);
        async move {
            if n < failures {
                Err(if retryable {
                    ToolError::transient(format!("attempt {n} failed"))
                } else {
                    ToolError::failed("permanent")
                })
            } else {
                Ok("finally")
            }
        }
    })
}

#[tokio::test(start_paused = true)]
async fn idempotent_tools_are_retried_with_backoff() {
    let calls = counter();
    let r = registry();
    r.register(Arc::new(
        flaky("flaky", 2, calls.clone(), true)
            .idempotent()
            .retry(RetryPolicy {
                max_attempts: 4,
                base_delay_ms: 100,
                max_delay_ms: 10_000,
            }),
    ))
    .unwrap();

    let started = tokio::time::Instant::now();
    let run = r.execute("flaky", json!({}), &ctx()).await.unwrap();
    assert_eq!((run.text.as_str(), run.attempts), ("finally", 3));
    assert_eq!(
        started.elapsed(),
        Duration::from_millis(100 + 200),
        "waited the backoff between attempts"
    );
    assert_eq!(r.stats("flaky").unwrap().retries, 2);
}

#[tokio::test(start_paused = true)]
async fn retries_never_repeat_unsafe_or_hopeless_calls() {
    let policy = RetryPolicy::exponential(5, Duration::from_millis(10));
    let (side_effects, permanent, exhausted) = (counter(), counter(), counter());
    let r = registry();
    r.register(Arc::new(
        flaky("not_idempotent", 9, side_effects.clone(), true).retry(policy.clone()),
    ))
    .unwrap();
    r.register(Arc::new(
        flaky("permanent", 9, permanent.clone(), false)
            .idempotent()
            .retry(policy.clone()),
    ))
    .unwrap();
    r.register(Arc::new(
        flaky("hopeless", 99, exhausted.clone(), true)
            .idempotent()
            .retry(policy),
    ))
    .unwrap();

    r.execute("not_idempotent", json!({}), &ctx())
        .await
        .unwrap_err();
    assert_eq!(
        side_effects.load(Ordering::SeqCst),
        1,
        "a call with side effects is not repeated automatically"
    );
    r.execute("permanent", json!({}), &ctx()).await.unwrap_err();
    assert_eq!(
        permanent.load(Ordering::SeqCst),
        1,
        "a permanent failure is not retried"
    );
    let err = r.execute("hopeless", json!({}), &ctx()).await.unwrap_err();
    assert_eq!(exhausted.load(Ordering::SeqCst), 5);
    assert!(
        err.to_string().contains("attempt 4 failed"),
        "the last error is reported: {err}"
    );
}

#[tokio::test(start_paused = true)]
async fn cancelling_during_backoff_ends_the_retry_loop() {
    let calls = counter();
    let r = registry();
    r.register(Arc::new(
        flaky("flaky", 99, calls.clone(), true)
            .idempotent()
            .retry(RetryPolicy {
                max_attempts: 10,
                base_delay_ms: 60_000,
                max_delay_ms: 60_000,
            }),
    ))
    .unwrap();
    let token = CancelToken::new();
    let c = ToolContext::new("c").with_cancel(token.clone());
    let running = {
        let (r, c) = (r.clone(), c.clone());
        tokio::spawn(async move { r.execute("flaky", json!({}), &c).await })
    };
    tokio::time::sleep(Duration::from_secs(5)).await;
    token.cancel();
    assert_eq!(running.await.unwrap().unwrap_err(), ToolError::Cancelled);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

// ------------------------------------------------------------ protection

#[tokio::test(start_paused = true)]
async fn rate_limits_allow_a_burst_then_say_when_to_retry() {
    let r = registry();
    r.register(Arc::new(echo().rate_limit(2.0, 2))).unwrap();
    for _ in 0..2 {
        r.execute("echo", json!({"text": "x"}), &ctx())
            .await
            .unwrap();
    }
    let err = r
        .execute("echo", json!({"text": "x"}), &ctx())
        .await
        .unwrap_err();
    assert_eq!(
        err,
        ToolError::RateLimited {
            retry_after: Duration::from_millis(500)
        }
    );
    tokio::time::advance(Duration::from_millis(500)).await;
    r.execute("echo", json!({"text": "x"}), &ctx())
        .await
        .unwrap();
}

#[tokio::test(start_paused = true)]
async fn a_failing_tool_trips_the_circuit_and_recovers_after_the_cooldown() {
    let r = ToolRegistry::with_config({
        let mut v = RegistryConfig::default();
        v.breaker_threshold = 3;
        v.breaker_cooldown = Duration::from_secs(30);
        v
    });
    let calls = counter();
    let c = calls.clone();
    let healthy = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let h = healthy.clone();
    r.register(Arc::new(FnTool::new(
        "backend",
        "Talks to a flaky backend",
        move |_: NoArgs| {
            c.fetch_add(1, Ordering::SeqCst);
            let up = h.load(Ordering::SeqCst);
            async move {
                if up {
                    Ok("ok")
                } else {
                    Err(ToolError::failed("backend down"))
                }
            }
        },
    )))
    .unwrap();

    for _ in 0..3 {
        r.execute("backend", json!({}), &ctx()).await.unwrap_err();
    }
    assert!(r.circuit_open("backend"));
    let before = calls.load(Ordering::SeqCst);
    let err = r.execute("backend", json!({}), &ctx()).await.unwrap_err();
    assert!(
        matches!(err, ToolError::CircuitOpen { retry_after } if retry_after == Duration::from_secs(30)),
        "{err}"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        before,
        "the backend is not even called while the circuit is open"
    );

    healthy.store(true, Ordering::SeqCst);
    tokio::time::advance(Duration::from_secs(30)).await;
    assert_eq!(
        r.execute("backend", json!({}), &ctx()).await.unwrap().text,
        "ok"
    );
    assert!(!r.circuit_open("backend"));
}

#[tokio::test(start_paused = true)]
async fn mistakes_by_the_caller_do_not_count_against_the_tool() {
    let r = ToolRegistry::with_config({
        let mut v = RegistryConfig::default();
        v.breaker_threshold = 2;
        v
    });
    r.register(Arc::new(echo().permission("say"))).unwrap();
    let nobody = ToolContext::new("c").with_principal(Principal::anonymous());
    for _ in 0..5 {
        r.execute("echo", json!({"text": "x"}), &nobody)
            .await
            .unwrap_err(); // denied
        r.execute("echo", json!({"bad": 1}), &ctx())
            .await
            .unwrap_err(); // invalid
    }
    assert!(!r.circuit_open("echo"));
    assert_eq!(
        r.execute("echo", json!({"text": "fine"}), &ctx())
            .await
            .unwrap()
            .text,
        "fine"
    );

    let off = ToolRegistry::with_config({
        let mut v = RegistryConfig::default();
        v.breaker_threshold = 0;
        v
    });
    off.register(Arc::new(FnTool::new(
        "bad",
        "Always fails",
        |_: NoArgs| async move { Err::<(), _>(ToolError::failed("x")) },
    )))
    .unwrap();
    for _ in 0..20 {
        off.execute("bad", json!({}), &ctx()).await.unwrap_err();
    }
    assert!(!off.circuit_open("bad"), "threshold 0 disables breaking");
}

#[tokio::test]
async fn max_concurrency_bounds_simultaneous_calls() {
    let (current, peak) = (counter(), counter());
    let (c, p) = (current.clone(), peak.clone());
    let r = registry();
    r.register(Arc::new(
        FnTool::new(
            "limited",
            "Counts simultaneous callers",
            move |_: NoArgs| {
                let (c, p) = (c.clone(), p.clone());
                async move {
                    let now = c.fetch_add(1, Ordering::SeqCst) + 1;
                    p.fetch_max(now, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(20)).await;
                    c.fetch_sub(1, Ordering::SeqCst);
                    Ok("done")
                }
            },
        )
        .max_concurrency(2),
    ))
    .unwrap();
    let calls: Vec<_> = (0..8)
        .map(|_| {
            let r = r.clone();
            tokio::spawn(async move {
                r.execute("limited", json!({}), &ToolContext::new("c"))
                    .await
                    .map(|run| run.attempts)
            })
        })
        .collect();
    for c in calls {
        c.await.unwrap().unwrap();
    }
    assert_eq!(peak.load(Ordering::SeqCst), 2);
}

// ---------------------------------------------------------- output and health

#[tokio::test]
async fn long_results_are_cut_on_a_character_boundary_with_a_note() {
    let r = registry();
    r.register(Arc::new(
        FnTool::new("big", "Returns a lot of text", |_: NoArgs| async move {
            Ok("é".repeat(100))
        })
        .max_output_bytes(101),
    ))
    .unwrap();
    let run = r.execute("big", json!({}), &ctx()).await.unwrap();
    assert!(run.truncated);
    assert!(
        run.text.starts_with(&"é".repeat(50)) && !run.text.starts_with(&"é".repeat(51)),
        "cut at 100 bytes = 50 two-byte characters"
    );
    assert!(
        run.text.contains("[truncated 100 bytes]"),
        "{}",
        &run.text[run.text.len() - 40..]
    );
    assert_eq!(
        run.output.to_model_text().len(),
        200,
        "the full output is still available to callers"
    );

    r.register(Arc::new(FnTool::new(
        "structured",
        "Returns JSON",
        |_: NoArgs| async move { Ok(json!({"a": [1, 2]})) },
    )))
    .unwrap();
    assert_eq!(
        r.execute("structured", json!({}), &ctx())
            .await
            .unwrap()
            .text,
        "{\"a\":[1,2]}"
    );
}

struct Probe(ToolSpec, Health, Duration);

#[async_trait]
impl Tool for Probe {
    fn spec(&self) -> &ToolSpec {
        &self.0
    }
    async fn call(&self, _: &ToolContext, _: Value) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::text("ok"))
    }
    async fn health(&self) -> Health {
        tokio::time::sleep(self.2).await;
        self.1.clone()
    }
}

#[tokio::test(start_paused = true)]
async fn health_checks_run_concurrently_and_a_silent_tool_is_unhealthy() {
    let r = ToolRegistry::with_config({
        let mut v = RegistryConfig::default();
        v.health_check_timeout = Duration::from_secs(5);
        v
    });
    let probe = |name: &str, h: Health, delay: u64| {
        Arc::new(Probe(
            ToolSpec::new(name, "A probe", json!({"type": "object"})),
            h,
            Duration::from_secs(delay),
        ))
    };
    r.register(probe("fine", Health::Healthy, 1)).unwrap();
    r.register(probe("slowish", Health::Degraded("high latency".into()), 3))
        .unwrap();
    r.register(probe(
        "down",
        Health::Unhealthy("connection refused".into()),
        0,
    ))
    .unwrap();
    r.register(probe("hung", Health::Healthy, 600)).unwrap();

    let started = tokio::time::Instant::now();
    let report = r.check_health().await;
    assert_eq!(
        started.elapsed(),
        Duration::from_secs(5),
        "checks overlap; the slowest allowed wait bounds the whole report"
    );
    let by: std::collections::HashMap<_, _> = report.into_iter().collect();
    assert_eq!(by["fine"], Health::Healthy);
    assert_eq!(by["slowish"], Health::Degraded("high latency".into()));
    assert!(matches!(&by["down"], Health::Unhealthy(m) if m.contains("refused")));
    assert!(matches!(&by["hung"], Health::Unhealthy(m) if m.contains("timed out")));
    assert!(by["slowish"].is_usable() && !by["down"].is_usable());
}

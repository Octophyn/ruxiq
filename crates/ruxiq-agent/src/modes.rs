//! Ways of running an agent besides "call and wait": in the background, in batches,
//! on a schedule, and in response to events.

use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use tokio::sync::{Semaphore, mpsc};
use tokio::task::JoinHandle;

use crate::agent::{Agent, RunControl, RunOptions, RunReport};
use crate::error::{AgentError, Result};

/// A run going on in a background task.
pub struct RunHandle {
    control: RunControl,
    join: JoinHandle<Result<RunReport>>,
}

impl RunHandle {
    /// Stops the run as soon as possible.
    pub fn cancel(&self) {
        self.control.cancel();
    }

    /// Asks the run to pause after its current step.
    pub fn pause(&self) {
        self.control.pause();
    }

    /// Its pause and cancel switches.
    pub fn control(&self) -> &RunControl {
        &self.control
    }

    /// Whether the run has ended.
    pub fn is_finished(&self) -> bool {
        self.join.is_finished()
    }

    /// Waits for the run to end.
    pub async fn wait(self) -> Result<RunReport> {
        self.join
            .await
            .map_err(|e| AgentError::State(format!("the run task failed: {e}")))?
    }
}

/// When a scheduled job runs.
#[derive(Debug, Clone)]
pub struct Schedule {
    first_after: Duration,
    every: Option<Duration>,
    max_runs: Option<usize>,
}

impl Schedule {
    /// Runs now, then again every `interval` (measured from the start of the previous run;
    /// a run that takes longer than the interval delays the next one rather than overlapping it).
    pub fn every(interval: Duration) -> Self {
        Self {
            first_after: Duration::ZERO,
            every: Some(interval.max(Duration::from_millis(1))),
            max_runs: None,
        }
    }

    /// Runs once, after `delay`.
    pub fn once_after(delay: Duration) -> Self {
        Self {
            first_after: delay,
            every: None,
            max_runs: Some(1),
        }
    }

    /// Waits before the first run.
    pub fn starting_after(mut self, delay: Duration) -> Self {
        self.first_after = delay;
        self
    }

    /// Stops after `n` runs.
    pub fn max_runs(mut self, n: usize) -> Self {
        self.max_runs = Some(n);
        self
    }
}

/// A scheduled or event-driven job running in the background.
pub struct JobHandle {
    control: RunControl,
    join: JoinHandle<usize>,
}

impl JobHandle {
    /// Stops the job and abandons any run in progress.
    pub fn stop(&self) {
        self.control.cancel();
    }

    /// Waits for the job to end (it ends by itself after `max_runs` or when its event source closes)
    /// and returns how many runs it started.
    pub async fn join(self) -> usize {
        self.join.await.unwrap_or(0)
    }
}

type ReportFn = Arc<dyn Fn(Result<RunReport>) + Send + Sync>;

impl Agent {
    /// Starts a run in a background task and returns at once.
    pub fn spawn(self: &Arc<Self>, input: impl Into<String>, opts: RunOptions) -> RunHandle {
        let control = opts.control.clone();
        let (agent, input) = (self.clone(), input.into());
        RunHandle {
            control,
            join: tokio::spawn(async move { agent.run_with(input, opts).await }),
        }
    }

    /// Runs the agent on many inputs, at most `concurrency` at a time. Results are in input order;
    /// one failing run does not affect the others. Cancelling `opts.control` cancels the whole batch.
    pub async fn run_batch(
        &self,
        inputs: Vec<String>,
        concurrency: usize,
        opts: RunOptions,
    ) -> Vec<Result<RunReport>> {
        let permits = Semaphore::new(concurrency.max(1));
        join_all(inputs.into_iter().map(|input| {
            let (permits, opts) = (&permits, opts.clone());
            async move {
                let _permit = permits
                    .acquire()
                    .await
                    .map_err(|_| AgentError::State("the batch was closed".into()))?;
                self.run_with(input, opts).await
            }
        }))
        .await
    }

    /// Runs the agent on a schedule. `input(n)` makes the task for the n-th run (from 0);
    /// `on_report` receives each outcome. Runs never overlap.
    pub fn schedule(
        self: &Arc<Self>,
        schedule: Schedule,
        input: impl Fn(usize) -> String + Send + Sync + 'static,
        on_report: impl Fn(Result<RunReport>) + Send + Sync + 'static,
    ) -> JobHandle {
        let control = RunControl::new();
        let (agent, ctl, on_report): (_, _, ReportFn) =
            (self.clone(), control.clone(), Arc::new(on_report));
        let join = tokio::spawn(async move {
            let cancelled = ctl.token().clone();
            tokio::select! {
                _ = cancelled.cancelled() => return 0,
                _ = tokio::time::sleep(schedule.first_after) => {}
            }
            let mut ticker = schedule.every.map(|d| {
                let mut t = tokio::time::interval(d);
                t.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                t
            });
            let mut runs = 0;
            loop {
                if ctl.is_cancelled() || schedule.max_runs.is_some_and(|m| runs >= m) {
                    break;
                }
                if let Some(t) = ticker.as_mut() {
                    tokio::select! {
                        _ = cancelled.cancelled() => break,
                        _ = t.tick() => {}
                    }
                }
                let report = agent
                    .run_with(input(runs), RunOptions::new().control(ctl.clone()))
                    .await;
                runs += 1;
                on_report(report);
                if schedule.every.is_none() {
                    break;
                }
            }
            runs
        });
        JobHandle { control, join }
    }

    /// Runs the agent for each event received, at most `concurrency` at a time.
    /// `to_input` turns an event into a task, or `None` to ignore it. The job ends when the
    /// sender is dropped (after in-flight runs finish) or when stopped.
    pub fn on_events<E: Send + 'static>(
        self: &Arc<Self>,
        mut events: mpsc::Receiver<E>,
        to_input: impl Fn(E) -> Option<String> + Send + Sync + 'static,
        concurrency: usize,
        on_report: impl Fn(Result<RunReport>) + Send + Sync + 'static,
    ) -> JobHandle {
        let control = RunControl::new();
        let (agent, ctl, on_report): (_, _, ReportFn) =
            (self.clone(), control.clone(), Arc::new(on_report));
        let permits = Arc::new(Semaphore::new(concurrency.max(1)));
        let join = tokio::spawn(async move {
            let cancelled = ctl.token().clone();
            let mut tasks = Vec::new();
            let mut started = 0;
            loop {
                let event = tokio::select! {
                    _ = cancelled.cancelled() => break,
                    e = events.recv() => match e { Some(e) => e, None => break },
                };
                let Some(input) = to_input(event) else {
                    continue;
                };
                // wait for capacity before taking the next event, so a burst queues in the channel
                let permit = tokio::select! {
                    _ = cancelled.cancelled() => break,
                    p = permits.clone().acquire_owned() => match p { Ok(p) => p, Err(_) => break },
                };
                started += 1;
                let (agent, ctl, on_report) = (agent.clone(), ctl.clone(), on_report.clone());
                tasks.push(tokio::spawn(async move {
                    let report = agent.run_with(input, RunOptions::new().control(ctl)).await;
                    on_report(report);
                    drop(permit);
                }));
                tasks.retain(|t| !t.is_finished());
            }
            for t in tasks {
                let _ = t.await;
            }
            started
        });
        JobHandle { control, join }
    }
}

//! `ruxiq graph`: configured graphs from the command line.

use std::io::{BufRead, Write};

use futures_util::StreamExt;
use ruxiq_config::{App, Config};
use ruxiq_graph::{
    EventData, Graph, GraphInput, GraphRun, GraphStatus, JsonState, JsonUpdate, RunConfig,
    StreamMode, Threads,
};
use serde_json::{Value, json};

/// What `ruxiq graph run` was asked to do.
pub struct Run {
    pub input: Option<String>,
    pub thread: Option<String>,
    pub resume: Option<String>,
    pub continue_: bool,
    pub verbose: bool,
}

pub fn pick<'a>(app: &'a App, name: &str) -> Result<&'a Graph<JsonState>, String> {
    app.graph(name).ok_or_else(|| {
        format!(
            "there is no graph `{name}`; defined: {}",
            app.graphs.keys().cloned().collect::<Vec<_>>().join(", ")
        )
    })
}

fn parse(flag: &str, text: &str) -> Result<Value, String> {
    serde_json::from_str(text).map_err(|e| format!("{flag} is not valid JSON: {e}"))
}

/// Runs the graph, asking at the terminal whatever it stops for. True when it ran to the end.
pub async fn run(cfg: &Config, graph: &Graph<JsonState>, args: Run) -> Result<bool, String> {
    let keeps = cfg
        .store
        .as_ref()
        .is_some_and(|s| s.threads.is_some() || s.postgres.is_some());
    if args.thread.is_some() && !keeps {
        return Err(
            "--thread needs somewhere to keep threads: set `store.threads` (a file) or `store.postgres`"
                .into(),
        );
    }
    if (args.resume.is_some() || args.continue_) && args.thread.is_none() {
        return Err("--resume and --continue need --thread".into());
    }
    let mut input = if let Some(answer) = &args.resume {
        GraphInput::Resume(parse("--resume", answer)?)
    } else if args.continue_ {
        GraphInput::Continue
    } else {
        match parse("--input", args.input.as_deref().unwrap_or("{}"))? {
            Value::Object(fields) => {
                let unknown = fields.keys().find(|f| {
                    let spec = cfg.graphs.get(graph.name());
                    spec.is_some_and(|g| !g.state.contains_key(*f))
                });
                if let Some(f) = unknown {
                    return Err(format!("--input: `{f}` is not a field of the state"));
                }
                GraphInput::Update(JsonUpdate(fields))
            }
            _ => return Err("--input must be an object of state fields".into()),
        }
    };
    let thread = args.thread.unwrap_or_else(Threads::new_thread_id);
    let mut modes = vec![StreamMode::Custom];
    if args.verbose {
        modes.push(StreamMode::Updates);
    }
    let run_cfg = RunConfig::thread(&thread).modes(modes);
    let mut stdin = std::io::stdin().lock();
    loop {
        let mut events = graph.stream_input(input, run_cfg.clone());
        while let Some(e) = events.next().await {
            let at = |node: &str| {
                let mut path = e.path.clone();
                path.push(node.into());
                path.join("/")
            };
            match &e.data {
                EventData::Update { node, update } => eprintln!("· {}: {update}", at(node)),
                EventData::Custom { node, data } => eprintln!("· {}: {data}", at(node)),
                _ => {}
            }
        }
        let r = events.finish().await.map_err(|e| e.to_string())?;
        let next = match r.status {
            GraphStatus::Interrupted => ask(&mut stdin, &r)?,
            _ => None,
        };
        let Some(next) = next else {
            let mut result = json!({"status": r.status, "state": r.state});
            if keeps {
                result["thread"] = json!(thread);
            }
            if !r.interrupts.is_empty() {
                result["interrupts"] = json!(r.interrupts);
            }
            println!("{result}");
            return Ok(r.is_completed());
        };
        input = next;
    }
}

/// Asks the open questions. `None` when nobody answers (end of input), so the run stays where it is.
fn ask(
    stdin: &mut impl BufRead,
    run: &GraphRun<JsonState>,
) -> Result<Option<GraphInput<JsonUpdate>>, String> {
    let mut line = |prompt: String| -> Result<Option<String>, String> {
        eprint!("\n{prompt} ");
        let _ = std::io::stderr().flush();
        let mut l = String::new();
        let n = stdin.read_line(&mut l).map_err(|e| e.to_string())?;
        Ok((n > 0).then(|| l.trim().to_string()))
    };
    if run.interrupts.is_empty() {
        let answer = line(format!("Next: {}. Continue? [y/N]", run.next.join(", ")))?;
        let yes = answer.is_some_and(|a| matches!(a.to_ascii_lowercase().as_str(), "y" | "yes"));
        return Ok(yes.then_some(GraphInput::Continue));
    }
    let mut answers = std::collections::BTreeMap::new();
    for i in &run.interrupts {
        if let Some(why) = &i.rejected {
            eprintln!("\nthe answer was not accepted: {why}");
        }
        let question = match &i.payload {
            Value::String(s) => s.clone(),
            other => serde_json::to_string_pretty(other).unwrap_or_default(),
        };
        let Some(text) = line(format!("{question}\n`{}` (text or JSON)>", i.node))? else {
            return Ok(None);
        };
        let answer = serde_json::from_str(&text).unwrap_or(Value::String(text));
        answers.insert(i.id.clone(), answer);
    }
    Ok(Some(GraphInput::ResumeMany(answers)))
}

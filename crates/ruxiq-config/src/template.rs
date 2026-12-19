//! `{{path.to.value}}` templates for workflow and graph definitions.
//!
//! The context has `inputs` (the workflow's inputs), `nodes` (finished nodes' outputs by id) and, inside a
//! `map` node, `item`. A string that is exactly one template keeps the value's type (a number stays a
//! number); templates inside longer text are written as text.

use serde_json::Value;

/// Finds `a.b.0.c` in a JSON value; numbers index into arrays.
pub fn lookup<'a>(root: &'a Value, path: &str) -> Option<&'a Value> {
    let mut cur = root;
    for seg in path.trim().split('.') {
        cur = match cur {
            Value::Object(m) => m.get(seg)?,
            Value::Array(a) => a.get(seg.parse::<usize>().ok()?)?,
            _ => return None,
        };
    }
    Some(cur)
}

fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Splits `s` into literal and `{{...}}` pieces.
fn pieces(s: &str) -> Vec<(bool, &str)> {
    let mut out = vec![];
    let mut rest = s;
    while let Some(i) = rest.find("{{") {
        let Some(j) = rest[i + 2..].find("}}") else {
            break;
        };
        if i > 0 {
            out.push((false, &rest[..i]));
        }
        out.push((true, &rest[i + 2..i + 2 + j]));
        rest = &rest[i + 2 + j + 2..];
    }
    if !rest.is_empty() {
        out.push((false, rest));
    }
    out
}

/// Renders one string. Errors name the missing path.
pub fn render_str(t: &str, ctx: &Value) -> Result<Value, String> {
    let parts = pieces(t);
    if let [(true, path)] = parts.as_slice() {
        return lookup(ctx, path)
            .cloned()
            .ok_or_else(|| format!("`{}` is not available here", path.trim()));
    }
    let mut out = String::new();
    for (is_tpl, p) in parts {
        if is_tpl {
            out.push_str(&text(
                lookup(ctx, p).ok_or_else(|| format!("`{}` is not available here", p.trim()))?,
            ));
        } else {
            out.push_str(p);
        }
    }
    Ok(Value::String(out))
}

/// Renders every string inside a JSON value.
pub fn render_value(v: &Value, ctx: &Value) -> Result<Value, String> {
    Ok(match v {
        Value::String(s) => render_str(s, ctx)?,
        Value::Array(a) => Value::Array(
            a.iter()
                .map(|x| render_value(x, ctx))
                .collect::<Result<_, _>>()?,
        ),
        Value::Object(m) => Value::Object(
            m.iter()
                .map(|(k, x)| Ok((k.clone(), render_value(x, ctx)?)))
                .collect::<Result<_, String>>()?,
        ),
        other => other.clone(),
    })
}

/// Renders as plain text; anything missing becomes empty (for conditions and prompts shown to people).
pub fn render_lossy(t: &str, ctx: &Value) -> String {
    pieces(t)
        .into_iter()
        .map(|(is_tpl, p)| {
            if is_tpl {
                lookup(ctx, p).map(text).unwrap_or_default()
            } else {
                p.to_string()
            }
        })
        .collect()
}

fn unquote(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

/// Where `op` is in `expr`, not counting what is inside `{{...}}`.
fn find_operator(expr: &str, op: &str) -> Option<usize> {
    let mut at = 0;
    for (is_tpl, p) in pieces(expr) {
        if is_tpl {
            at += p.len() + 4;
        } else {
            if let Some(i) = p.find(op) {
                return Some(at + i);
            }
            at += p.len();
        }
    }
    None
}

/// Evaluates a condition: `A op B` with `==`, `!=`, `>`, `>=`, `<`, `<=` or `contains`, comparing as numbers when both
/// sides are numbers. With no operator the text is true unless it is empty, `false`, `0` or `null`.
///
/// The operator is taken from the condition as written, never from the values filled in, so text from a model or a user
/// that happens to contain `==` is only text.
pub fn condition(expr: &str, ctx: &Value) -> bool {
    for op in [" contains ", "==", "!=", ">=", "<=", ">", "<"] {
        if let Some(i) = find_operator(expr, op) {
            let side = |s: &str| render_lossy(unquote(s), ctx);
            let (l, r) = (side(&expr[..i]), side(&expr[i + op.len()..]));
            if op == " contains " {
                return l.contains(&r);
            }
            let ord = match (l.trim().parse::<f64>(), r.trim().parse::<f64>()) {
                (Ok(a), Ok(b)) => a.partial_cmp(&b),
                _ => Some(l.trim().cmp(r.trim())),
            };
            let Some(ord) = ord else { return false };
            return match op {
                "==" => ord.is_eq(),
                "!=" => ord.is_ne(),
                ">=" => ord.is_ge(),
                "<=" => ord.is_le(),
                ">" => ord.is_gt(),
                _ => ord.is_lt(),
            };
        }
    }
    !matches!(render_lossy(expr, ctx).trim(), "" | "false" | "0" | "null")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn values_cannot_change_what_a_condition_means() {
        let ctx = json!({"kind": "x == x", "note": "1 contains 1", "op": "a >= b"});
        for expr in [
            "{{kind}} == refund",
            "{{note}} == ok",
            "{{op}} == \"a\"",
            "refund == {{kind}}",
            "{{kind}} contains refund",
        ] {
            assert!(!condition(expr, &ctx), "{expr}");
        }
        assert!(condition("{{kind}} == \"x == x\"", &ctx));
        assert!(condition("{{op}} contains >=", &ctx));
        assert!(condition("{{kind}} != refund", &ctx));
        assert!(condition("{{op}}", &ctx), "text without an operator");
    }
}

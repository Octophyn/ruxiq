use serde_json::Value;

use super::{Parsed, Parser};
use crate::error::{RagError, Result};

/// Renders each CSV row as one line of `column: value` pairs, so a row stays
/// together when chunked and is searchable by its column names.
#[derive(Debug, Clone)]
pub struct CsvParser {
    /// The field separator (default `,`).
    pub delimiter: u8,
    /// Rows beyond this are dropped (the parsed metadata says so).
    pub max_rows: usize,
}

impl Default for CsvParser {
    fn default() -> Self {
        Self {
            delimiter: b',',
            max_rows: 1_000_000,
        }
    }
}

impl Parser for CsvParser {
    fn name(&self) -> &str {
        "csv"
    }

    fn parse(&self, bytes: &[u8]) -> Result<Parsed> {
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(self.delimiter)
            .flexible(true)
            .from_reader(bytes);
        let headers: Vec<String> = reader
            .headers()
            .map_err(|e| RagError::Parse(format!("csv header: {e}")))?
            .iter()
            .map(str::to_owned)
            .collect();

        let mut lines = Vec::new();
        let mut truncated = false;
        for (n, record) in reader.records().enumerate() {
            if n >= self.max_rows {
                truncated = true;
                break;
            }
            let record = record.map_err(|e| RagError::Parse(format!("csv row {}: {e}", n + 2)))?;
            let line = record
                .iter()
                .enumerate()
                .filter(|(_, v)| !v.trim().is_empty())
                .map(|(i, v)| match headers.get(i) {
                    Some(h) if !h.is_empty() => format!("{h}: {}", v.trim()),
                    _ => v.trim().to_owned(),
                })
                .collect::<Vec<_>>()
                .join("; ");
            if !line.is_empty() {
                lines.push(line);
            }
        }
        let mut parsed = Parsed::plain(lines.join("\n"));
        parsed.metadata.insert("rows".into(), lines.len().into());
        parsed.metadata.insert("columns".into(), headers.into());
        if truncated {
            parsed.metadata.insert("truncated".into(), true.into());
        }
        Ok(parsed)
    }
}

/// JSON arrays of objects (and JSON Lines) become one `key: value` line per
/// object; any other JSON is pretty printed.
#[derive(Debug, Clone, Default)]
pub struct JsonParser;

fn scalar(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

fn flatten(prefix: &str, v: &Value, out: &mut Vec<String>) {
    match v {
        Value::Object(map) => {
            for (k, v) in map {
                let key = if prefix.is_empty() {
                    k.clone()
                } else {
                    format!("{prefix}.{k}")
                };
                flatten(&key, v, out);
            }
        }
        Value::Array(items) if items.iter().all(|i| !i.is_object() && !i.is_array()) => {
            let joined = items.iter().map(scalar).collect::<Vec<_>>().join(", ");
            if !joined.is_empty() {
                out.push(format!("{prefix}: {joined}"));
            }
        }
        Value::Array(items) => {
            for (i, item) in items.iter().enumerate() {
                flatten(&format!("{prefix}[{i}]"), item, out);
            }
        }
        other => {
            let s = scalar(other);
            if !s.is_empty() {
                out.push(format!("{prefix}: {s}"));
            }
        }
    }
}

fn record_line(v: &Value) -> String {
    let mut parts = Vec::new();
    flatten("", v, &mut parts);
    parts.join("; ")
}

impl Parser for JsonParser {
    fn name(&self) -> &str {
        "json"
    }

    fn parse(&self, bytes: &[u8]) -> Result<Parsed> {
        let text = std::str::from_utf8(bytes)
            .map_err(|_| RagError::Parse("json is not valid UTF-8".into()))?;

        let records: Option<Vec<Value>> = match serde_json::from_str::<Value>(text) {
            Ok(Value::Array(items)) if items.iter().all(Value::is_object) && !items.is_empty() => {
                Some(items)
            }
            Ok(_) => None,
            Err(whole_err) => {
                // not one document: try JSON Lines before giving up
                let lines: std::result::Result<Vec<Value>, _> = text
                    .lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(serde_json::from_str)
                    .collect();
                match lines {
                    Ok(v) if !v.is_empty() => Some(v),
                    _ => return Err(RagError::Parse(format!("invalid json: {whole_err}"))),
                }
            }
        };

        Ok(match records {
            Some(items) => {
                let mut parsed = Parsed::plain(
                    items
                        .iter()
                        .map(record_line)
                        .filter(|l| !l.is_empty())
                        .collect::<Vec<_>>()
                        .join("\n"),
                );
                parsed.metadata.insert("records".into(), items.len().into());
                parsed
            }
            None => {
                let parse = |e: serde_json::Error| RagError::Parse(format!("invalid json: {e}"));
                let value: Value = serde_json::from_str(text).map_err(parse)?;
                Parsed::plain(serde_json::to_string_pretty(&value).map_err(parse)?)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_rows_become_labelled_lines() {
        let csv = "name,role,notes\nAda,engineer,\nGrace,admiral,\"likes, commas\"\n,,\n";
        let p = CsvParser::default().parse(csv.as_bytes()).unwrap();
        assert_eq!(
            p.text,
            "name: Ada; role: engineer\nname: Grace; role: admiral; notes: likes, commas"
        );
        assert_eq!(p.metadata["rows"], 2);
        assert_eq!(
            p.metadata["columns"],
            serde_json::json!(["name", "role", "notes"])
        );
    }

    #[test]
    fn csv_handles_ragged_rows_delimiters_and_limits() {
        let p = CsvParser {
            delimiter: b';',
            max_rows: 1,
        }
        .parse(b"a;b\n1;2;3\n4;5\n")
        .unwrap();
        assert_eq!(p.text, "a: 1; b: 2; 3");
        assert_eq!(p.metadata["truncated"], true);
        assert_eq!(CsvParser::default().parse(b"").unwrap().text, "");
    }

    #[test]
    fn json_array_of_objects_is_flattened_per_record() {
        let json = r#"[{"id":1,"name":"Ada","tags":["a","b"],"address":{"city":"London"}},{"id":2,"name":null}]"#;
        let p = JsonParser.parse(json.as_bytes()).unwrap();
        let lines: Vec<_> = p.text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(
            lines[0].contains("name: Ada")
                && lines[0].contains("tags: a, b")
                && lines[0].contains("address.city: London")
        );
        assert_eq!(lines[1], "id: 2");
        assert_eq!(p.metadata["records"], 2);
    }

    #[test]
    fn json_lines_and_plain_documents() {
        let jl = JsonParser.parse(b"{\"a\":1}\n\n{\"a\":2}\n").unwrap();
        assert_eq!(jl.text, "a: 1\na: 2");
        let doc = JsonParser.parse(br#"{"title":"x","n":[1,2]}"#).unwrap();
        assert!(doc.text.contains("\"title\": \"x\"") && doc.text.contains('\n'));
    }

    #[test]
    fn invalid_json_is_a_parse_error() {
        assert!(matches!(
            JsonParser.parse(b"{nope"),
            Err(RagError::Parse(_))
        ));
        assert!(matches!(JsonParser.parse(&[0xff]), Err(RagError::Parse(_))));
    }
}

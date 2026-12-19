use serde_json::Value;

use crate::error::ToolError;

/// A compiled JSON Schema, checked against model-supplied arguments.
///
/// Remote and file `$ref`s are not resolved (the crate is built without those
/// features), so a schema can never make validation read files or fetch URLs.
pub struct SchemaValidator {
    validator: jsonschema::Validator,
}

impl SchemaValidator {
    /// Compiles `schema`; fails if it is not a valid JSON Schema.
    pub fn new(schema: &Value) -> Result<Self, ToolError> {
        let validator = jsonschema::validator_for(schema)
            .map_err(|e| ToolError::InvalidDefinition(format!("not a valid JSON schema: {e}")))?;
        Ok(Self { validator })
    }

    /// Ok if `instance` satisfies the schema; otherwise an error naming up to
    /// five problems in terms a model can act on.
    pub fn check(&self, instance: &Value) -> Result<(), ToolError> {
        let problems: Vec<String> = self
            .validator
            .iter_errors(instance)
            .take(5)
            .map(|e| {
                let at = e.instance_path().to_string();
                if at.is_empty() {
                    e.to_string()
                } else {
                    format!("{at}: {e}")
                }
            })
            .collect();
        if problems.is_empty() {
            Ok(())
        } else {
            Err(ToolError::InvalidInput(problems.join("; ")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn validator() -> SchemaValidator {
        SchemaValidator::new(&json!({
            "type": "object",
            "properties": {
                "city": {"type": "string", "minLength": 1},
                "days": {"type": "integer", "minimum": 1, "maximum": 14},
                "units": {"type": "string", "enum": ["metric", "imperial"]}
            },
            "required": ["city"],
            "additionalProperties": false
        }))
        .unwrap()
    }

    #[test]
    fn valid_arguments_pass() {
        validator()
            .check(&json!({"city": "Paris", "days": 3, "units": "metric"}))
            .unwrap();
        validator().check(&json!({"city": "Paris"})).unwrap();
    }

    #[test]
    fn problems_are_named_so_a_model_can_fix_them() {
        let msg = |v: Value| validator().check(&v).unwrap_err().to_string();
        assert!(msg(json!({})).contains("city"), "{}", msg(json!({})));
        let wrong_type = msg(json!({"city": 5}));
        assert!(wrong_type.contains("/city"), "{wrong_type}");
        assert!(msg(json!({"city": "x", "days": 99})).contains("/days"));
        assert!(msg(json!({"city": "x", "units": "kelvin"})).contains("/units"));
        assert!(msg(json!({"city": "x", "extra": true})).contains("extra"));
        assert!(msg(json!("not an object")).contains("object"));
    }

    #[test]
    fn at_most_five_problems_are_reported() {
        let v = SchemaValidator::new(&json!({"type": "object", "properties": {"a": {"type":"string"}, "b": {"type":"string"}, "c": {"type":"string"}, "d": {"type":"string"}, "e": {"type":"string"}, "f": {"type":"string"}, "g": {"type":"string"}}})).unwrap();
        let err = v
            .check(&json!({"a":1,"b":1,"c":1,"d":1,"e":1,"f":1,"g":1}))
            .unwrap_err()
            .to_string();
        assert_eq!(err.matches("; ").count(), 4);
    }

    #[test]
    fn broken_schemas_are_rejected_and_remote_refs_are_never_fetched() {
        assert!(matches!(
            SchemaValidator::new(&json!({"type": "nonsense"})),
            Err(ToolError::InvalidDefinition(_))
        ));
        // a $ref to a URL or file cannot be resolved offline, so it is an error, never a fetch
        for target in ["http://127.0.0.1:1/schema.json", "file:///etc/passwd"] {
            let r = SchemaValidator::new(&json!({"$ref": target}));
            assert!(r.is_err(), "{target} must not be resolved");
        }
    }
}

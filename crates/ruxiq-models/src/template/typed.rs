use std::marker::PhantomData;

use schemars::JsonSchema;
use serde::Serialize;

use super::TemplateError;
use super::text::{PromptTemplate, Vars};

/// A [`PromptTemplate`] whose variables are the fields of `T`.
///
/// Every placeholder is checked against `T`'s fields when the template is made, so a typo fails at start-up instead
/// of on the first request, and rendering takes a `T` instead of loose values.
///
/// ```
/// use ruxiq_models::template::{PromptTemplate, TypedTemplate};
/// use schemars::JsonSchema;
/// use serde::Serialize;
///
/// #[derive(Serialize, JsonSchema)]
/// struct Ticket { customer: String, priority: u8 }
///
/// let t: TypedTemplate<Ticket> = PromptTemplate::new("Help {customer} (priority {priority}).")?.typed()?;
/// let text = t.render(&Ticket { customer: "Ada".into(), priority: 1 })?;
/// assert_eq!(text, "Help Ada (priority 1).");
///
/// let typo = PromptTemplate::new("Help {custmer}.")?.typed::<Ticket>();
/// assert!(typo.is_err());
/// # Ok::<(), ruxiq_models::template::TemplateError>(())
/// ```
#[derive(Debug, Clone)]
pub struct TypedTemplate<T> {
    template: PromptTemplate,
    _values: PhantomData<fn(&T)>,
}

impl PromptTemplate {
    /// Checks the placeholders against the fields of `T` (the part before the first `.`, so `{user.name}` needs a
    /// field `user`).
    pub fn typed<T: JsonSchema + Serialize>(self) -> Result<TypedTemplate<T>, TemplateError> {
        let schema = serde_json::to_value(schemars::schema_for!(T)).unwrap_or_default();
        let fields = schema.get("properties").and_then(|p| p.as_object());
        for name in self.variables() {
            let top = name.split('.').next().unwrap_or(name);
            if !fields.is_some_and(|f| f.contains_key(top)) {
                return Err(TemplateError::NotAField {
                    name: name.clone(),
                    type_name: T::schema_name().into_owned(),
                });
            }
        }
        Ok(TypedTemplate {
            template: self,
            _values: PhantomData,
        })
    }
}

impl<T: Serialize> TypedTemplate<T> {
    /// Renders the fields of `values`.
    pub fn render(&self, values: &T) -> Result<String, TemplateError> {
        let json =
            serde_json::to_value(values).map_err(|e| TemplateError::Values(e.to_string()))?;
        let vars = Vars::from_json(json)?;
        self.template.render(&vars)
    }

    /// The underlying template.
    pub fn template(&self) -> &PromptTemplate {
        &self.template
    }
}

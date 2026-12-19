#![cfg(feature = "openapi")]
//! OpenAPI documents become tools that call the API with the model's arguments and the configured credentials.

use std::sync::{Arc, Mutex};

use ruxiq_tools::builtin::OpenApiToolset;
use ruxiq_tools::{Credential, Risk, StaticCredentials, Tool, ToolContext, ToolError};
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

type Reply = (u16, &'static str, String, Vec<(&'static str, String)>);

/// A tiny HTTP server: `handler(request_text) -> reply`. Returns its base URL and the requests it saw.
async fn serve(
    handler: impl Fn(&str) -> Reply + Send + Sync + 'static,
) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(vec![]));
    let (log, handler) = (seen.clone(), Arc::new(handler));
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = listener.accept().await else {
                return;
            };
            let (log, handler) = (log.clone(), handler.clone());
            tokio::spawn(async move {
                let mut buf = vec![0u8; 65536];
                let mut n = 0;
                let text = loop {
                    let k = s.read(&mut buf[n..]).await.unwrap_or(0);
                    if k == 0 {
                        return;
                    }
                    n += k;
                    let t = String::from_utf8_lossy(&buf[..n]).to_string();
                    if let Some(i) = t.find("\r\n\r\n") {
                        let len: usize = t[..i]
                            .lines()
                            .find_map(|l| {
                                l.to_lowercase()
                                    .strip_prefix("content-length:")
                                    .map(|v| v.trim().parse().unwrap())
                            })
                            .unwrap_or(0);
                        if t.len() >= i + 4 + len {
                            break t;
                        }
                    }
                };
                log.lock().unwrap().push(text.clone());
                let (status, ctype, body, extra) = handler(&text);
                let extra: String = extra.iter().map(|(k, v)| format!("{k}: {v}\r\n")).collect();
                let resp = format!(
                    "HTTP/1.1 {status} X\r\nContent-Type: {ctype}\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = s.write_all(resp.as_bytes()).await;
            });
        }
    });
    (base, seen)
}

const DOC: &str = r##"
openapi: 3.0.3
info: {title: Pets, version: "1"}
servers: [{url: "https://example.invalid/v1"}]
security: [{api_key: []}]
components:
  securitySchemes:
    api_key: {type: apiKey, in: header, name: X-Api-Key}
    basic: {type: http, scheme: basic}
  parameters:
    Limit: {name: limit, in: query, schema: {type: integer, maximum: 50}}
  schemas:
    Pet:
      type: object
      required: [name]
      properties:
        name: {type: string}
        tag: {type: string, nullable: true}
paths:
  /pets:
    get:
      operationId: listPets
      summary: List pets
      parameters:
        - $ref: "#/components/parameters/Limit"
        - {name: tags, in: query, schema: {type: array, items: {type: string}}}
        - {name: Authorization, in: header, schema: {type: string}}
      responses: {"200": {description: ok}}
    post:
      operationId: createPet
      summary: Create a pet
      requestBody:
        required: true
        content: {application/json: {schema: {$ref: "#/components/schemas/Pet"}}}
      responses: {"201": {description: created}}
  /pets/{petId}:
    parameters:
      - {name: petId, in: path, required: true, schema: {type: string}}
    get:
      operationId: showPetById
      parameters:
        - {name: X-Trace, in: header, schema: {type: string}}
      responses: {"200": {description: ok}}
    delete:
      operationId: deletePet
      security: [{basic: []}]
      responses: {"204": {description: gone}}
  /health:
    get:
      operationId: health
      security: []
      responses: {"200": {description: ok}}
"##;

fn by_name(tools: &[Arc<dyn Tool>], name: &str) -> Arc<dyn Tool> {
    tools
        .iter()
        .find(|t| t.spec().name == name)
        .cloned()
        .unwrap_or_else(|| panic!("no tool {name}"))
}

async fn call(t: &Arc<dyn Tool>, input: serde_json::Value) -> Result<String, ToolError> {
    t.call(&ToolContext::default(), input)
        .await
        .map(|o| o.to_model_text())
}

#[tokio::test]
async fn operations_become_tools_with_schemas_and_risk() {
    let tools = OpenApiToolset::parse(DOC).unwrap().tools().unwrap();
    let mut names: Vec<_> = tools.iter().map(|t| t.spec().name.clone()).collect();
    names.sort();
    assert_eq!(
        names,
        [
            "createPet",
            "deletePet",
            "health",
            "listPets",
            "showPetById"
        ]
    );

    let list = by_name(&tools, "listPets");
    let s = &list.spec();
    assert_eq!(
        (s.risk, s.read_only, s.description.as_str()),
        (Risk::Safe, true, "List pets")
    );
    assert_eq!(
        s.input_schema["properties"],
        json!({"limit": {"type": "integer", "maximum": 50}, "tags": {"type": "array", "items": {"type": "string"}}}),
        "refs resolved; Authorization header parameters ignored"
    );
    let create = by_name(&tools, "createPet");
    assert_eq!(create.spec().risk, Risk::Sensitive);
    assert_eq!(create.spec().input_schema["required"], json!(["body"]));
    assert_eq!(
        create.spec().input_schema["properties"]["body"]["properties"]["tag"],
        json!({"type": ["string", "null"]}),
        "3.0 nullable becomes a null type"
    );
    assert_eq!(by_name(&tools, "deletePet").spec().risk, Risk::Dangerous);
    assert_eq!(
        by_name(&tools, "showPetById").spec().input_schema["required"],
        json!(["petId"])
    );
}

#[tokio::test]
async fn selection_and_configuration_errors() {
    let only = OpenApiToolset::parse(DOC)
        .unwrap()
        .only(["listPets"])
        .name_prefix("pets_")
        .tools()
        .unwrap();
    assert_eq!(only.len(), 1);
    assert_eq!(only[0].spec().name, "pets_listPets");
    let ex = OpenApiToolset::parse(DOC)
        .unwrap()
        .exclude(["deletePet"])
        .tools()
        .unwrap();
    assert_eq!(ex.len(), 4);
    let typo = OpenApiToolset::parse(DOC)
        .unwrap()
        .only(["listPet"])
        .tools();
    assert!(matches!(typo, Err(ToolError::InvalidInput(m)) if m.contains("listPet")));
    assert!(
        OpenApiToolset::parse("swagger: '2.0'").is_err(),
        "Swagger 2 is refused"
    );
    let http = OpenApiToolset::parse(DOC)
        .unwrap()
        .base_url("http://api.example.com")
        .tools();
    assert!(http.is_err(), "plain http needs allow_private_addresses");
}

#[tokio::test]
async fn calls_carry_parameters_body_and_credentials() {
    let (base, seen) = serve(|req| {
        if req.starts_with("POST") {
            (
                201,
                "application/json",
                json!({"id": 1}).to_string(),
                vec![],
            )
        } else {
            (
                200,
                "application/json",
                json!({"ok": true}).to_string(),
                vec![],
            )
        }
    })
    .await;
    let creds = StaticCredentials::new()
        .with("api_key", Credential::token("k-123"))
        .with("basic", Credential::basic("ada", "pw"));
    let tools = OpenApiToolset::parse(DOC)
        .unwrap()
        .base_url(format!("{base}/v1"))
        .allow_private_addresses()
        .credentials(Arc::new(creds))
        .tools()
        .unwrap();

    call(
        &by_name(&tools, "listPets"),
        json!({"limit": 5, "tags": ["a b", "c"]}),
    )
    .await
    .unwrap();
    call(
        &by_name(&tools, "showPetById"),
        json!({"petId": "x/../y", "X-Trace": "t1"}),
    )
    .await
    .unwrap();
    let out = call(
        &by_name(&tools, "createPet"),
        json!({"body": {"name": "Rex"}}),
    )
    .await
    .unwrap();
    assert!(out.contains("\"id\""), "{out}");
    call(&by_name(&tools, "deletePet"), json!({"petId": "7"}))
        .await
        .unwrap();

    let seen = seen.lock().unwrap().clone();
    let lower: Vec<String> = seen.iter().map(|r| r.to_lowercase()).collect();
    assert!(
        seen[0].starts_with("GET /v1/pets?limit=5&tags=a+b&tags=c "),
        "{}",
        seen[0]
    );
    assert!(lower[0].contains("x-api-key: k-123"));
    assert!(
        seen[1].starts_with("GET /v1/pets/x%2F..%2Fy "),
        "{}",
        seen[1]
    );
    assert!(lower[1].contains("x-trace: t1"));
    assert!(
        seen[2].starts_with("POST /v1/pets ") && seen[2].ends_with(r#"{"name":"Rex"}"#),
        "{}",
        seen[2]
    );
    assert!(lower[3].starts_with("delete /v1/pets/7 "), "{}", lower[3]);
    assert!(
        lower[3].contains("authorization: basic ywrhonb3"),
        "{}",
        lower[3]
    );
    assert!(
        !lower[3].contains("x-api-key"),
        "only the operation's own scheme is sent"
    );
}

#[tokio::test]
async fn missing_credentials_and_unsafe_targets_are_refused() {
    let (base, seen) = serve(|_| (200, "application/json", "{}".into(), vec![])).await;
    let tools = OpenApiToolset::parse(DOC)
        .unwrap()
        .base_url(&base)
        .allow_private_addresses()
        .tools()
        .unwrap();
    assert!(matches!(
        call(&by_name(&tools, "listPets"), json!({})).await,
        Err(ToolError::Denied(_))
    ));
    call(&by_name(&tools, "health"), json!({}))
        .await
        .expect("security: [] needs no credentials");
    assert!(
        call(&by_name(&tools, "showPetById"), json!({"petId": ".."}))
            .await
            .is_err()
    );
    assert_eq!(
        seen.lock().unwrap().len(),
        1,
        "refused calls never reach the server"
    );

    // without allow_private_addresses, loopback is refused even though the URL is https
    let guarded = OpenApiToolset::parse(DOC)
        .unwrap()
        .base_url(base.replace("http://", "https://"))
        .credentials(Arc::new(
            StaticCredentials::new().with("api_key", Credential::token("k")),
        ))
        .tools()
        .unwrap();
    assert!(matches!(
        call(&by_name(&guarded, "health"), json!({})).await,
        Err(ToolError::Denied(_))
    ));
}

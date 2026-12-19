use async_trait::async_trait;
use deadpool_postgres::GenericClient;
use ruxiq_agent::RunState;
use ruxiq_session::{
    Artifact, ArtifactInfo, ArtifactScope, ArtifactStore, Commit, ScopedDelta, Session,
    SessionError, SessionEvent, SessionInfo, SessionKey, SessionOwner, SessionStore, apply_delta,
    is_user_artifact, merged_state, validate_name,
};
use serde_json::{Map, Value};
use tokio_postgres::types::Json;

use crate::PostgresStore;

type Result<T> = std::result::Result<T, SessionError>;

fn err(e: impl crate::Describe) -> SessionError {
    SessionError::Store(e.describe())
}

fn int(n: u64) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// The shared state of a scope (`user` empty for the app's).
async fn scope_state(
    c: &impl GenericClient,
    k: &SessionKey,
    user: &str,
    lock: bool,
) -> Result<Map<String, Value>> {
    let sql = if lock {
        "SELECT data FROM ruxiq_session_scopes WHERE tenant = $1 AND app = $2 AND user_id = $3 FOR UPDATE"
    } else {
        "SELECT data FROM ruxiq_session_scopes WHERE tenant = $1 AND app = $2 AND user_id = $3"
    };
    Ok(c.query_opt(sql, &[&k.tenant, &k.app, &user])
        .await
        .map_err(err)?
        .map(|r| r.try_get::<_, Json<Map<String, Value>>>(0).map(|j| j.0))
        .transpose()
        .map_err(err)?
        .unwrap_or_default())
}

/// Merges `delta` into a scope's state. The row is created if missing and locked, so concurrent writers merge rather
/// than overwrite. Callers lock the app scope before the user scope, so writers never wait on each other in a circle.
async fn update_scope(
    c: &impl GenericClient,
    k: &SessionKey,
    user: &str,
    delta: &Map<String, Value>,
) -> Result<()> {
    if delta.is_empty() {
        return Ok(());
    }
    c.execute(
        "INSERT INTO ruxiq_session_scopes (tenant, app, user_id, data) VALUES ($1, $2, $3, '{}')
         ON CONFLICT DO NOTHING",
        &[&k.tenant, &k.app, &user],
    )
    .await
    .map_err(err)?;
    let mut data = scope_state(c, k, user, true).await?;
    apply_delta(&mut data, delta);
    c.execute(
        "UPDATE ruxiq_session_scopes SET data = $4 WHERE tenant = $1 AND app = $2 AND user_id = $3",
        &[&k.tenant, &k.app, &user, &Json(&data)],
    )
    .await
    .map_err(err)?;
    Ok(())
}

async fn read(
    c: &impl GenericClient,
    k: &SessionKey,
    recent: Option<usize>,
) -> Result<Option<Session>> {
    let Some(row) = c
        .query_opt(
            "SELECT version, state, run, created_ms, updated_ms FROM ruxiq_sessions
             WHERE tenant = $1 AND app = $2 AND user_id = $3 AND id = $4",
            &[&k.tenant, &k.app, &k.user, &k.id],
        )
        .await
        .map_err(err)?
    else {
        return Ok(None);
    };
    let version: i64 = row.try_get(0).map_err(err)?;
    let own: Json<Map<String, Value>> = row.try_get(1).map_err(err)?;
    let run: Option<Json<RunState>> = row.try_get(2).map_err(err)?;
    let created: i64 = row.try_get(3).map_err(err)?;
    let updated: i64 = row.try_get(4).map_err(err)?;
    let limit = recent.map_or(i64::MAX, |n| int(n as u64));
    let events = c
        .query(
            "SELECT data FROM (SELECT seq, data FROM ruxiq_session_events
                 WHERE tenant = $1 AND app = $2 AND user_id = $3 AND session = $4 ORDER BY seq DESC LIMIT $5) e
             ORDER BY seq",
            &[&k.tenant, &k.app, &k.user, &k.id, &limit],
        )
        .await
        .map_err(err)?
        .into_iter()
        .map(|r| r.try_get::<_, Json<SessionEvent>>(0).map(|j| j.0).map_err(err))
        .collect::<Result<Vec<_>>>()?;
    let app = scope_state(c, k, "", false).await?;
    let user = scope_state(c, k, &k.user, false).await?;
    Ok(Some(Session::new(
        k.clone(),
        version as u64,
        merged_state(&own.0, &app, &user),
        events,
        run.map(|j| j.0),
        created as u64,
        updated as u64,
    )))
}

/// Sessions in PostgreSQL (tables `ruxiq_sessions`, `ruxiq_session_events`, `ruxiq_session_scopes`). Commits lock the
/// session's row, so many processes can share sessions safely.
#[async_trait]
impl SessionStore for PostgresStore {
    async fn create(&self, key: &SessionKey, state: Map<String, Value>) -> Result<Session> {
        key.validate()?;
        let mut c = self.client().await.map_err(err)?;
        let tx = c.transaction().await.map_err(err)?;
        let d = ScopedDelta::split(&state);
        let mut own = Map::new();
        apply_delta(&mut own, &d.session);
        let now = now_ms();
        let n = tx
            .execute(
                "INSERT INTO ruxiq_sessions (tenant, app, user_id, id, version, state, run, created_ms, updated_ms)
                 VALUES ($1, $2, $3, $4, 1, $5, NULL, $6, $6) ON CONFLICT DO NOTHING",
                &[&key.tenant, &key.app, &key.user, &key.id, &Json(&own), &now],
            )
            .await
            .map_err(err)?;
        if n == 0 {
            return Err(SessionError::Exists(key.id.clone()));
        }
        update_scope(&tx, key, "", &d.app).await?;
        update_scope(&tx, key, &key.user, &d.user).await?;
        let s = read(&tx, key, Some(0))
            .await?
            .ok_or_else(|| SessionError::Store("session vanished".into()))?;
        tx.commit().await.map_err(err)?;
        Ok(s)
    }

    async fn get(&self, key: &SessionKey, recent_events: Option<usize>) -> Result<Option<Session>> {
        let mut c = self.client().await.map_err(err)?;
        // one snapshot for the session, its events and the shared state
        let tx = c
            .build_transaction()
            .isolation_level(tokio_postgres::IsolationLevel::RepeatableRead)
            .read_only(true)
            .start()
            .await
            .map_err(err)?;
        let s = read(&tx, key, recent_events).await?;
        tx.commit().await.map_err(err)?;
        Ok(s)
    }

    async fn list(&self, owner: &SessionOwner) -> Result<Vec<SessionInfo>> {
        let c = self.client().await.map_err(err)?;
        c.query(
            "SELECT id, version, created_ms, updated_ms FROM ruxiq_sessions
             WHERE tenant = $1 AND app = $2 AND user_id = $3 ORDER BY updated_ms DESC, id",
            &[&owner.tenant, &owner.app, &owner.user],
        )
        .await
        .map_err(err)?
        .into_iter()
        .map(|r| {
            Ok(SessionInfo::new(
                r.try_get::<_, String>(0).map_err(err)?,
                r.try_get::<_, i64>(1).map_err(err)? as u64,
                r.try_get::<_, i64>(2).map_err(err)? as u64,
                r.try_get::<_, i64>(3).map_err(err)? as u64,
            ))
        })
        .collect()
    }

    async fn delete(&self, key: &SessionKey) -> Result<bool> {
        let mut c = self.client().await.map_err(err)?;
        let tx = c.transaction().await.map_err(err)?;
        tx.execute(
            "DELETE FROM ruxiq_session_events WHERE tenant = $1 AND app = $2 AND user_id = $3 AND session = $4",
            &[&key.tenant, &key.app, &key.user, &key.id],
        )
        .await
        .map_err(err)?;
        let n = tx
            .execute(
                "DELETE FROM ruxiq_sessions WHERE tenant = $1 AND app = $2 AND user_id = $3 AND id = $4",
                &[&key.tenant, &key.app, &key.user, &key.id],
            )
            .await
            .map_err(err)?;
        tx.commit().await.map_err(err)?;
        Ok(n > 0)
    }

    async fn commit(&self, key: &SessionKey, commit: Commit) -> Result<u64> {
        let mut c = self.client().await.map_err(err)?;
        let tx = c.transaction().await.map_err(err)?;
        let Some(row) = tx
            .query_opt(
                "SELECT version, state FROM ruxiq_sessions
                 WHERE tenant = $1 AND app = $2 AND user_id = $3 AND id = $4 FOR UPDATE",
                &[&key.tenant, &key.app, &key.user, &key.id],
            )
            .await
            .map_err(err)?
        else {
            return Err(SessionError::NotFound(key.id.clone()));
        };
        let version = row.try_get::<_, i64>(0).map_err(err)? as u64;
        if version != commit.expected_version {
            return Err(SessionError::Conflict {
                id: key.id.clone(),
                expected: commit.expected_version,
                actual: version,
            });
        }
        let mut own = row
            .try_get::<_, Json<Map<String, Value>>>(1)
            .map_err(err)?
            .0;
        let d = ScopedDelta::split(&commit.state_delta);
        apply_delta(&mut own, &d.session);
        update_scope(&tx, key, "", &d.app).await?;
        update_scope(&tx, key, &key.user, &d.user).await?;
        for e in &commit.events {
            tx.execute(
                "INSERT INTO ruxiq_session_events (tenant, app, user_id, session, data) VALUES ($1, $2, $3, $4, $5)",
                &[&key.tenant, &key.app, &key.user, &key.id, &Json(e)],
            )
            .await
            .map_err(err)?;
        }
        let run = commit.run.as_ref().map(Json);
        tx.execute(
            "UPDATE ruxiq_sessions SET version = version + 1, state = $5, run = COALESCE($6, run),
                 updated_ms = GREATEST(updated_ms, $7)
             WHERE tenant = $1 AND app = $2 AND user_id = $3 AND id = $4",
            &[
                &key.tenant,
                &key.app,
                &key.user,
                &key.id,
                &Json(&own),
                &run,
                &now_ms(),
            ],
        )
        .await
        .map_err(err)?;
        tx.commit().await.map_err(err)?;
        Ok(version + 1)
    }
}

/// `(tenant, app, user, session)` of a name; the session is empty for user-wide (`user:`) names.
fn location<'a>(scope: &'a ArtifactScope, name: &str) -> [&'a str; 4] {
    let session = if is_user_artifact(name) {
        ""
    } else {
        scope.id.as_str()
    };
    [&scope.tenant, &scope.app, &scope.user, session]
}

fn info(row: &tokio_postgres::Row, name: &str) -> Result<ArtifactInfo> {
    Ok(ArtifactInfo::new(
        name,
        row.try_get::<_, i64>("version").map_err(err)? as u64,
        row.try_get::<_, String>("mime_type").map_err(err)?,
        row.try_get::<_, i64>("size").map_err(err)? as u64,
        row.try_get::<_, i64>("created_ms").map_err(err)? as u64,
    ))
}

/// Artifacts in PostgreSQL (table `ruxiq_artifacts`, content as `bytea`). Fine for documents and small files; put
/// large media in object storage instead.
#[async_trait]
impl ArtifactStore for PostgresStore {
    async fn save(
        &self,
        scope: &ArtifactScope,
        name: &str,
        artifact: &Artifact,
    ) -> Result<ArtifactInfo> {
        validate_name(name)?;
        scope.validate()?;
        let [t, a, u, s] = location(scope, name);
        let c = self.client().await.map_err(err)?;
        let created = now_ms();
        // concurrent savers may pick the same next version; the primary key refuses all but one, and the rest retry
        for _ in 0..50 {
            let r = c
                .query_one(
                    "INSERT INTO ruxiq_artifacts (tenant, app, user_id, session, name, version, mime_type, data, created_ms)
                     SELECT $1, $2, $3, $4, $5, COALESCE(MAX(version), 0) + 1, $6, $7, $8 FROM ruxiq_artifacts
                     WHERE tenant = $1 AND app = $2 AND user_id = $3 AND session = $4 AND name = $5
                     RETURNING version",
                    &[&t, &a, &u, &s, &name, &artifact.mime_type, &artifact.data, &created],
                )
                .await;
            match r {
                Ok(row) => {
                    return Ok(ArtifactInfo::new(
                        name,
                        row.try_get::<_, i64>(0).map_err(err)? as u64,
                        &artifact.mime_type,
                        artifact.data.len() as u64,
                        created as u64,
                    ));
                }
                Err(e) if e.code() == Some(&tokio_postgres::error::SqlState::UNIQUE_VIOLATION) => {
                    continue;
                }
                Err(e) => return Err(err(e)),
            }
        }
        Err(SessionError::Store(format!(
            "could not claim a version of `{name}`: too much contention"
        )))
    }

    async fn load(
        &self,
        scope: &ArtifactScope,
        name: &str,
        version: Option<u64>,
    ) -> Result<Option<(ArtifactInfo, Artifact)>> {
        let [t, a, u, s] = location(scope, name);
        let c = self.client().await.map_err(err)?;
        let v = version.map(int);
        let Some(row) = c
            .query_opt(
                "SELECT version, mime_type, octet_length(data)::bigint AS size, created_ms, data FROM ruxiq_artifacts
                 WHERE tenant = $1 AND app = $2 AND user_id = $3 AND session = $4 AND name = $5
                   AND ($6::bigint IS NULL OR version = $6)
                 ORDER BY version DESC LIMIT 1",
                &[&t, &a, &u, &s, &name, &v],
            )
            .await
            .map_err(err)?
        else {
            return Ok(None);
        };
        let i = info(&row, name)?;
        let data: Vec<u8> = row.try_get("data").map_err(err)?;
        Ok(Some((i.clone(), Artifact::new(i.mime_type, data))))
    }

    async fn versions(&self, scope: &ArtifactScope, name: &str) -> Result<Vec<ArtifactInfo>> {
        let [t, a, u, s] = location(scope, name);
        let c = self.client().await.map_err(err)?;
        c.query(
            "SELECT version, mime_type, octet_length(data)::bigint AS size, created_ms FROM ruxiq_artifacts
             WHERE tenant = $1 AND app = $2 AND user_id = $3 AND session = $4 AND name = $5 ORDER BY version",
            &[&t, &a, &u, &s, &name],
        )
        .await
        .map_err(err)?
        .iter()
        .map(|r| info(r, name))
        .collect()
    }

    async fn list(&self, scope: &ArtifactScope) -> Result<Vec<String>> {
        let c = self.client().await.map_err(err)?;
        c.query(
            "SELECT DISTINCT name FROM ruxiq_artifacts
             WHERE tenant = $1 AND app = $2 AND user_id = $3 AND (session = $4 OR session = '') ORDER BY name",
            &[&scope.tenant, &scope.app, &scope.user, &scope.id],
        )
        .await
        .map_err(err)?
        .into_iter()
        .map(|r| r.try_get::<_, String>(0).map_err(err))
        .collect()
    }

    async fn delete(&self, scope: &ArtifactScope, name: &str) -> Result<bool> {
        let [t, a, u, s] = location(scope, name);
        let c = self.client().await.map_err(err)?;
        let n = c
            .execute(
                "DELETE FROM ruxiq_artifacts WHERE tenant = $1 AND app = $2 AND user_id = $3 AND session = $4 AND name = $5",
                &[&t, &a, &u, &s, &name],
            )
            .await
            .map_err(err)?;
        Ok(n > 0)
    }
}

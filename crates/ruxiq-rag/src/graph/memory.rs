use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::RwLock;

use async_trait::async_trait;
use serde_json::Value;

use super::GraphIndex;
use crate::error::{RagError, Result};
use crate::model::Chunk;

/// The widest entity name (in words) the linker looks for in a query.
const MAX_NAME_WORDS: usize = 6;

/// One stated fact, with the chunk that states it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Triple {
    /// Who or what the fact is about.
    pub subject: String,
    /// The relation.
    pub predicate: String,
    /// The other side.
    pub object: String,
    /// The chunk that states it.
    pub chunk_id: String,
}

/// What a graph holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphStats {
    /// Entities.
    pub entities: usize,
    /// Relations.
    pub relations: usize,
    /// Chunks that contributed.
    pub chunks: usize,
}

pub(super) struct Node {
    pub(super) name: String,
    kind: Option<String>,
    pub(super) chunks: HashSet<String>,
}

pub(super) struct Edge {
    pub(super) subject: String,
    pub(super) predicate: String,
    pub(super) object: String,
    chunk_id: String,
}

#[derive(Default)]
struct DocEntry {
    chunk_ids: Vec<String>,
    edge_ids: Vec<u64>,
}

#[derive(Default)]
pub(super) struct Inner {
    pub(super) nodes: HashMap<String, Node>,
    edges: HashMap<u64, Edge>,
    adj: HashMap<String, HashSet<u64>>,
    chunks: HashMap<String, Chunk>,
    chunk_nodes: HashMap<String, Vec<String>>,
    by_doc: HashMap<String, DocEntry>,
    next_edge: u64,
}

/// Lowercased alphanumeric words joined by single spaces; the identity of an entity.
pub(super) fn normalize(name: &str) -> String {
    name.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn str_of(v: &Value) -> Option<&str> {
    v.as_str().map(str::trim).filter(|s| !s.is_empty())
}

/// An entity name with its type, when known.
type EntityMention = (String, Option<String>);
/// Subject, predicate, object.
type RelationMention = (String, String, String);

/// Entities and relations a chunk's metadata declares.
fn extract(chunk: &Chunk) -> (Vec<EntityMention>, Vec<RelationMention>) {
    let kinds: HashMap<String, String> = chunk
        .metadata
        .get("entity_types")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|e| {
            Some((
                normalize(str_of(e.get("name")?)?),
                str_of(e.get("type")?)?.to_owned(),
            ))
        })
        .collect();
    let entities = chunk
        .metadata
        .get("entities")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(str_of)
        .map(|n| (n.to_owned(), kinds.get(&normalize(n)).cloned()))
        .collect();
    let relations = chunk
        .metadata
        .get("relations")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|r| {
            Some((
                str_of(r.get("subject")?)?.to_owned(),
                str_of(r.get("predicate")?)?.to_owned(),
                str_of(r.get("object")?)?.to_owned(),
            ))
        })
        .collect();
    (entities, relations)
}

impl Inner {
    pub(super) fn adj_of(&self, key: &str) -> Vec<u64> {
        let mut ids: Vec<u64> = self.adj.get(key).into_iter().flatten().copied().collect();
        ids.sort();
        ids
    }

    pub(super) fn edge(&self, id: u64) -> &Edge {
        &self.edges[&id]
    }

    fn mention(&mut self, name: &str, kind: Option<String>, chunk_id: &str) -> Option<String> {
        let key = normalize(name);
        if key.is_empty() {
            return None;
        }
        let node = self.nodes.entry(key.clone()).or_insert_with(|| Node {
            name: name.to_owned(),
            kind: None,
            chunks: HashSet::new(),
        });
        if node.kind.is_none() {
            node.kind = kind;
        }
        node.chunks.insert(chunk_id.to_owned());
        let seen = self.chunk_nodes.entry(chunk_id.to_owned()).or_default();
        if !seen.contains(&key) {
            seen.push(key.clone());
        }
        Some(key)
    }

    fn remove_doc(&mut self, doc_id: &str) -> usize {
        let Some(entry) = self.by_doc.remove(doc_id) else {
            return 0;
        };
        for edge_id in entry.edge_ids {
            if let Some(edge) = self.edges.remove(&edge_id) {
                for key in [&edge.subject, &edge.object] {
                    if let Some(set) = self.adj.get_mut(key) {
                        set.remove(&edge_id);
                    }
                }
            }
        }
        for chunk_id in &entry.chunk_ids {
            self.chunks.remove(chunk_id);
            for key in self.chunk_nodes.remove(chunk_id).unwrap_or_default() {
                if let Some(node) = self.nodes.get_mut(&key) {
                    node.chunks.remove(chunk_id);
                    if node.chunks.is_empty() {
                        self.nodes.remove(&key);
                        self.adj.remove(&key);
                    }
                }
            }
        }
        entry.chunk_ids.len()
    }

    /// Distance from the seeds to every node within `hops`, plus the edges walked with the distance of their nearer end.
    fn expand(&self, seeds: &[String], hops: usize) -> (HashMap<String, usize>, Vec<(u64, usize)>) {
        let mut dist: HashMap<String, usize> = seeds.iter().map(|s| (s.clone(), 0)).collect();
        let mut queue: VecDeque<String> = seeds.iter().cloned().collect();
        let mut walked: HashMap<u64, usize> = HashMap::new();
        while let Some(key) = queue.pop_front() {
            let d = dist[&key];
            if d >= hops {
                continue;
            }
            let mut edge_ids: Vec<&u64> = self.adj.get(&key).into_iter().flatten().collect();
            edge_ids.sort();
            for id in edge_ids {
                let edge = &self.edges[id];
                walked
                    .entry(*id)
                    .and_modify(|e| *e = (*e).min(d))
                    .or_insert(d);
                let other = if edge.subject == key {
                    &edge.object
                } else {
                    &edge.subject
                };
                if !dist.contains_key(other) {
                    dist.insert(other.clone(), d + 1);
                    queue.push_back(other.clone());
                }
            }
        }
        let mut walked: Vec<(u64, usize)> = walked.into_iter().collect();
        walked.sort();
        (dist, walked)
    }

    /// Entities named in `text`, longest names first, without overlapping matches.
    fn link(&self, text: &str) -> Vec<String> {
        let words: Vec<String> = normalize(text)
            .split(' ')
            .filter(|w| !w.is_empty())
            .map(str::to_owned)
            .collect();
        let mut covered = vec![false; words.len()];
        let mut found = Vec::new();
        for n in (1..=MAX_NAME_WORDS.min(words.len())).rev() {
            for start in 0..=words.len() - n {
                if covered[start..start + n].iter().any(|c| *c) {
                    continue;
                }
                let key = words[start..start + n].join(" ");
                if self.nodes.contains_key(&key) {
                    covered[start..start + n].iter_mut().for_each(|c| *c = true);
                    if !found.contains(&key) {
                        found.push(key);
                    }
                }
            }
        }
        found
    }
}

/// In-memory entity-relation graph over indexed chunks.
///
/// Entities are identified by their lowercased, punctuation-free name, so
/// "ACME Corp." and "acme corp" are one node. The graph is rebuilt by
/// re-ingesting (cheap when enrichment is cached); to keep it across restarts use
/// [`PersistentGraph`](super::PersistentGraph).
#[derive(Default)]
pub struct InMemoryGraph {
    pub(super) inner: RwLock<Inner>,
}

impl InMemoryGraph {
    /// An empty graph.
    pub fn new() -> Self {
        Self::default()
    }

    fn read(&self) -> Result<std::sync::RwLockReadGuard<'_, Inner>> {
        self.inner
            .read()
            .map_err(|_| RagError::Store("graph lock poisoned".into()))
    }

    /// What the graph holds.
    pub fn stats(&self) -> GraphStats {
        self.inner
            .read()
            .map(|i| GraphStats {
                entities: i.nodes.len(),
                relations: i.edges.len(),
                chunks: i.chunks.len(),
            })
            .unwrap_or(GraphStats {
                entities: 0,
                relations: 0,
                chunks: 0,
            })
    }

    /// Entities from `text` that exist in the graph, longest names first.
    pub fn link(&self, text: &str) -> Vec<String> {
        self.read().map(|g| g.link(text)).unwrap_or_default()
    }

    /// Display name and type of an entity, by any spelling.
    pub fn entity(&self, name: &str) -> Option<(String, Option<String>)> {
        let g = self.read().ok()?;
        g.nodes
            .get(&normalize(name))
            .map(|n| (n.name.clone(), n.kind.clone()))
    }

    /// Facts within `hops` relations of `entity`, nearest first.
    pub fn relations_about(&self, entity: &str, hops: usize) -> Vec<Triple> {
        let Ok(g) = self.read() else { return vec![] };
        let key = normalize(entity);
        if !g.nodes.contains_key(&key) {
            return vec![];
        }
        let (_, walked) = g.expand(&[key], hops.max(1));
        let mut walked = walked;
        walked.sort_by_key(|(id, d)| (*d, *id));
        walked
            .into_iter()
            .map(|(id, _)| {
                let e = &g.edges[&id];
                let name =
                    |k: &String| g.nodes.get(k).map_or_else(|| k.clone(), |n| n.name.clone());
                Triple {
                    subject: name(&e.subject),
                    predicate: e.predicate.clone(),
                    object: name(&e.object),
                    chunk_id: e.chunk_id.clone(),
                }
            })
            .collect()
    }

    /// Chunks supporting the question's entities and their neighbourhood, best first.
    ///
    /// A chunk mentioning an entity `d` relations from a mentioned one scores
    /// `1 / (1 + d)` for it; a chunk stating a relation walked at distance `d`
    /// scores the same. Evidence adds up across entities and relations.
    pub(super) fn chunks_near(&self, text: &str, hops: usize) -> Vec<(Chunk, f32)> {
        let Ok(g) = self.read() else { return vec![] };
        let seeds = g.link(text);
        if seeds.is_empty() {
            return vec![];
        }
        // walk from each question entity on its own and add the evidence up, so a
        // chunk that lies between two entities beats one that touches only one
        let mut scores: HashMap<&String, f32> = HashMap::new();
        for seed in &seeds {
            let (dist, walked) = g.expand(std::slice::from_ref(seed), hops);
            for (key, d) in &dist {
                for chunk_id in &g.nodes[key].chunks {
                    *scores.entry(chunk_id).or_insert(0.0) += 1.0 / (1.0 + *d as f32);
                }
            }
            for (edge_id, d) in walked {
                *scores.entry(&g.edges[&edge_id].chunk_id).or_insert(0.0) += 1.0 / (1.0 + d as f32);
            }
        }
        let mut ranked: Vec<(&String, f32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        ranked
            .into_iter()
            .filter_map(|(id, s)| Some((g.chunks.get(id)?.clone(), s)))
            .collect()
    }

    /// Undirected neighbour weights (number of relations between two entities), for community detection.
    pub(super) fn weighted_adjacency(&self) -> (Vec<String>, Vec<Vec<(usize, u32)>>) {
        let Ok(g) = self.read() else {
            return (vec![], vec![]);
        };
        let keys: Vec<String> = g
            .nodes
            .keys()
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let index: HashMap<&String, usize> = keys.iter().enumerate().map(|(i, k)| (k, i)).collect();
        let mut weights: Vec<HashMap<usize, u32>> = vec![HashMap::new(); keys.len()];
        for edge in g.edges.values() {
            if let (Some(&a), Some(&b)) = (index.get(&edge.subject), index.get(&edge.object))
                && a != b
            {
                *weights[a].entry(b).or_insert(0) += 1;
                *weights[b].entry(a).or_insert(0) += 1;
            }
        }
        let adjacency = weights
            .into_iter()
            .map(|m| {
                let mut v: Vec<(usize, u32)> = m.into_iter().collect();
                v.sort();
                v
            })
            .collect();
        (keys, adjacency)
    }
}

#[async_trait]
impl GraphIndex for InMemoryGraph {
    async fn replace_document(&self, doc_id: &str, chunks: &[Chunk]) -> Result<()> {
        let mut g = self
            .inner
            .write()
            .map_err(|_| RagError::Store("graph lock poisoned".into()))?;
        g.remove_doc(doc_id);
        let mut entry = DocEntry::default();
        for chunk in chunks {
            let (entities, relations) = extract(chunk);
            g.chunks.insert(chunk.id.clone(), chunk.clone());
            entry.chunk_ids.push(chunk.id.clone());
            for (name, kind) in entities {
                g.mention(&name, kind, &chunk.id);
            }
            for (subject, predicate, object) in relations {
                // relation endpoints are mentioned by the chunk even if not listed as entities
                let (Some(s), Some(o)) = (
                    g.mention(&subject, None, &chunk.id),
                    g.mention(&object, None, &chunk.id),
                ) else {
                    continue;
                };
                let id = g.next_edge;
                g.next_edge += 1;
                g.adj.entry(s.clone()).or_default().insert(id);
                g.adj.entry(o.clone()).or_default().insert(id);
                g.edges.insert(
                    id,
                    Edge {
                        subject: s,
                        predicate,
                        object: o,
                        chunk_id: chunk.id.clone(),
                    },
                );
                entry.edge_ids.push(id);
            }
        }
        g.by_doc.insert(doc_id.to_owned(), entry);
        Ok(())
    }

    async fn delete_document(&self, doc_id: &str) -> Result<usize> {
        Ok(self
            .inner
            .write()
            .map_err(|_| RagError::Store("graph lock poisoned".into()))?
            .remove_doc(doc_id))
    }
}

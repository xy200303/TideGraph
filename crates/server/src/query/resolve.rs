//! Key lookup and result decoration share the query's immutable graph. The
//! space name and its current metadata dictionary may point at a replacement.
use crate::error::tg_err_to_status;
use crate::flight::ticket::QueryTicket;
use arrow_array::{Array, RecordBatch, UInt32Array, builder::StringBuilder};
use arrow_schema::{DataType, Field, Schema};
use std::{
    collections::{HashMap, HashSet},
    fmt::Write,
    sync::Arc,
};
use tg_runtime::Graph;
use tonic::Status;

pub(crate) fn resolve(graph: &Graph, ticket: &mut QueryTicket) -> Result<(), Status> {
    let keys = ticket
        .source_key
        .iter()
        .chain(&ticket.target_key)
        .chain(&ticket.sink_key)
        .chain(&ticket.terminal_keys)
        .chain(ticket.pair_keys.iter().flatten())
        .chain(&ticket.seed_keys)
        .chain(&ticket.node_keys);
    if keys.clone().next().is_none() {
        return Ok(());
    }
    // Scan a disk dictionary once. Only query terms enter the reverse index.
    let mut requested = HashMap::new();
    let mut named = false;
    let mut csr = None;
    if let Some(disk) = graph.as_disk_catalog_arc() {
        if disk.has_node_names() {
            named = true;
            requested.extend(keys.map(|k| (k.trim(), None)));
            let mut index = 0u32;
            disk.visit_node_names(&mut |name| {
                if let Some(slot) = requested.get_mut(name) {
                    slot.get_or_insert(index);
                }
                index += 1;
                Ok(())
            })
            .map_err(tg_err_to_status)?;
        }
    } else if graph.node_names().is_some() {
        named = true;
        csr = Some(graph.as_csr().map_err(tg_err_to_status)?);
    }
    let lookup = |key: &str| {
        let k = key.trim();
        let id = if let Some(csr) = csr {
            csr.lookup_node_id(k)
        } else if named {
            requested.get(k).copied().flatten()
        } else {
            k.parse::<u32>()
                .ok()
                .filter(|&id| (id as usize) < graph.num_nodes())
        };
        id.ok_or_else(|| {
            Status::not_found(format!(
                "node key '{k}' not found in space '{}'",
                ticket.graph
            ))
        })
    };
    for (key, id) in [
        (&ticket.source_key, &mut ticket.source),
        (&ticket.target_key, &mut ticket.target),
        (&ticket.sink_key, &mut ticket.sink),
    ] {
        if let Some(key) = key {
            *id = Some(lookup(key)?);
        }
    }
    for (names, ids) in [
        (&ticket.terminal_keys, &mut ticket.terminals),
        (&ticket.seed_keys, &mut ticket.seeds),
        (&ticket.node_keys, &mut ticket.nodes),
    ] {
        if !names.is_empty() {
            let mut seen: HashSet<_> = ids.iter().copied().collect();
            seen.reserve(names.len());
            ids.reserve(names.len());
            for key in names {
                let id = lookup(key)?;
                if seen.insert(id) {
                    ids.push(id);
                }
            }
        }
    }
    ticket.pairs.reserve(ticket.pair_keys.len());
    for [a, b] in &ticket.pair_keys {
        ticket.pairs.push([lookup(a)?, lookup(b)?]);
    }
    Ok(())
}

pub(crate) fn attach(graph: &Graph, batch: RecordBatch) -> Result<RecordBatch, Status> {
    let schema = batch.schema();
    let Ok(i) = schema.index_of("node_id") else {
        return Ok(batch);
    };
    let ids = batch
        .column(i)
        .as_any()
        .downcast_ref::<UInt32Array>()
        .ok_or_else(|| Status::internal("expected UInt32 node_id"))?;
    if ids.null_count() != 0
        || ids
            .values()
            .iter()
            .any(|&id| id as usize >= graph.num_nodes())
    {
        return Err(Status::internal("invalid result node_id"));
    }
    let mut keys =
        StringBuilder::with_capacity(ids.len(), ids.len().saturating_mul(8).min(1 << 20));
    let mut bytes = 0;
    let mut append = |name: &str| -> tg_core::Result<()> {
        if name.len() > i32::MAX as usize - bytes {
            return Err(tg_core::Error::InvalidArgument(
                "external_id exceeds Arrow Utf8 capacity".into(),
            ));
        }
        bytes += name.len();
        keys.append_value(name);
        Ok(())
    };
    if let Some(names) = graph.node_names() {
        for &id in ids.values() {
            append(&names[id as usize]).map_err(tg_err_to_status)?;
        }
    } else if let Some(disk) = graph.as_disk_catalog_arc().filter(|d| d.has_node_names()) {
        let mut index = 0u32;
        if ids.values().windows(2).all(|pair| pair[0] <= pair[1]) {
            // Dense results usually follow ID order. Consume the dictionary
            // once without a second copy or a hash table for every vertex.
            let mut next = 0;
            disk.visit_node_names(&mut |name| {
                while ids.values().get(next) == Some(&index) {
                    append(name)?;
                    next += 1;
                }
                index += 1;
                Ok(())
            })
            .map_err(tg_err_to_status)?;
            if next != ids.len() {
                return Err(Status::internal("missing external node ID"));
            }
        } else {
            // Keep only selected names when Top-K arrives in score order.
            let mut selected: HashMap<u32, _> = ids.values().iter().map(|&id| (id, None)).collect();
            let mut text = String::new();
            disk.visit_node_names(&mut |name| {
                if let Some(slot) = selected.get_mut(&index) {
                    let begin = text.len();
                    if name.len() > i32::MAX as usize - begin {
                        return Err(tg_core::Error::InvalidArgument(
                            "external_id exceeds Arrow Utf8 capacity".into(),
                        ));
                    }
                    text.push_str(name);
                    *slot = Some(begin..text.len());
                }
                index += 1;
                Ok(())
            })
            .map_err(tg_err_to_status)?;
            for id in ids.values() {
                let range = selected
                    .get(id)
                    .and_then(Option::as_ref)
                    .ok_or_else(|| Status::internal("missing external node ID"))?;
                append(&text[range.clone()]).map_err(tg_err_to_status)?;
            }
        }
    } else {
        let mut text = String::with_capacity(10);
        for id in ids.values() {
            text.clear();
            write!(text, "{id}").map_err(|_| Status::internal("invalid numeric node ID"))?;
            append(&text).map_err(tg_err_to_status)?;
        }
    }
    let mut fields: Vec<Field> = schema.fields().iter().map(|f| (**f).clone()).collect();
    fields.push(Field::new("external_id", DataType::Utf8, false));
    let mut cols = batch.columns().to_vec();
    cols.push(Arc::new(keys.finish()));
    RecordBatch::try_new(
        Arc::new(Schema::new(fields).with_metadata(schema.metadata().clone())),
        cols,
    )
    .map_err(|e| Status::internal(format!("attach external_id: {e}")))
}

pub(crate) fn resolve_snapshot_key(
    snap: &tg_core::GraphSnapshot,
    space_mgr: &tg_core::SpaceManager,
    space_id: &str,
    key: &str,
) -> Option<u32> {
    if let Some(store) = space_mgr.meta_store()
        && let Ok(Some(id)) = store.lookup_space_id(space_id, key)
    {
        return Some(id);
    }
    if let Some(id) = snap.lookup_node_id(key) {
        return Some(id);
    }
    key.parse::<u32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flight::{TideGraphFlightService, results::build_node_columns};
    use arrow_array::StringArray;
    use serde_json::json;
    use tg_runtime::Engine;

    #[test]
    fn lazy_keys_follow_sorted_and_top_k_order() -> Result<(), Box<dyn std::error::Error>> {
        let dir = tg_core::artifact::staging_dir(&std::env::temp_dir())?;
        let prefix = dir.join("names");
        Graph::from_csr(
            tg_core::CsrGraph::from_edges(Some(3), &[(0, 1, 1.)], false)?.with_node_names(Some(
                ["first", "second", "third"].map(str::to_owned).to_vec(),
            ))?,
        )
        .export_ipc(&prefix)?;
        let graph = Graph::from_catalog(tg_core::DiskGraphCatalog::scan_ipc(&prefix, 1)?);
        let mut ticket: QueryTicket = serde_json::from_value(json!({
            "graph":"disk","op":"bfs","target_key":"third","terminal_keys":["first","second","first"]
        }))?;
        resolve(&graph, &mut ticket)?;
        assert_eq!(ticket.target, Some(2));
        assert_eq!(ticket.terminals, vec![0, 1]);
        for (ids, expected) in [
            (vec![0, 0, 2], ["first", "first", "third"]),
            (vec![2, 1, 2], ["third", "second", "third"]),
        ] {
            let batch = build_node_columns(
                "label",
                UInt32Array::from(ids),
                Arc::new(UInt32Array::from(vec![1, 2, 3])),
                HashMap::new(),
            )?;
            let result = attach(&graph, batch)?;
            let names = result
                .column(2)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or("wrong type")?;
            assert!(names.iter().eq(expected.map(Some)));
        }
        drop(graph);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn key_resolution_and_results_stay_on_the_acquired_snapshot()
    -> Result<(), Box<dyn std::error::Error>> {
        let svc = TideGraphFlightService::new(Engine::Cpu, None, None);
        let make = |names: [&str; 3]| -> tg_core::Result<Graph> {
            Ok(Graph::from_csr(
                tg_core::CsrGraph::from_edges(Some(3), &[(0, 1, 1.)], false)?
                    .with_node_names(Some(names.map(str::to_owned).to_vec()))?,
            ))
        };
        svc.insert_graph("pin_keys", make(["a", "b", "c"])?)?;
        let (pinned, _) = svc.query_snapshot("pin_keys", 0, false)?;
        svc.insert_graph("pin_keys", make(["c", "a", "b"])?)?;
        let mut ticket: QueryTicket = serde_json::from_value(json!({
            "graph":"pin_keys","op":"bfs","target_key":"b","pair_keys":[["c","a"]]
        }))?;
        resolve(&pinned, &mut ticket)?;
        assert_eq!(ticket.target, Some(1));
        assert_eq!(ticket.pairs, vec![[2, 0]]);
        ticket.target_key = Some("1".into());
        assert_eq!(
            resolve(&pinned, &mut ticket).err().map(|e| e.code()),
            Some(tonic::Code::NotFound)
        );
        let batch = build_node_columns(
            "label",
            UInt32Array::from(vec![2, 0, 2]),
            Arc::new(UInt32Array::from(vec![1, 2, 3])),
            HashMap::new(),
        )?;
        let result = attach(&pinned, batch)?;
        let names = result
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .ok_or("wrong type")?;
        assert_eq!(
            names.iter().collect::<Vec<_>>(),
            vec![Some("c"), Some("a"), Some("c")]
        );
        Ok(())
    }
}

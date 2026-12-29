//! `PropagateSpec` JSON ticket parser, Roaring mask slicer, and execution helper.
#![allow(clippy::result_large_err)]

use super::extract_masked_subgraph;
use crate::error::tg_err_to_status;
use crate::flight::results::build_propagate_batch;
use crate::flight::ticket::QueryTicket;
use arrow_array::RecordBatch;
use std::collections::HashMap;
use tg_runtime::{Engine, Graph, PropagateSpec};
use tonic::Status;

pub(crate) fn execute_propagate(
    g: &Graph,
    ticket: &QueryTicket,
    engine: Engine,
    mask_opt: Option<&[u8]>,
) -> std::result::Result<RecordBatch, Status> {
    let raw_spec = ticket
        .spec
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("op 'propagate' requires non-empty 'spec'"))?;
    let spec = parse_propagate_ticket_spec(g, ticket, raw_spec)?;
    if let Some(mask) = mask_opt {
        let (allowed, sub) = extract_masked_subgraph(g, mask)?;
        let sub_spec = slice_propagate_spec_for_mask(&spec, g.num_nodes(), &allowed)?;
        let res = sub
            .propagate_on(&sub_spec, engine)
            .map_err(tg_err_to_status)?;
        let mut meta = HashMap::new();
        meta.insert("iterations".to_string(), res.iterations.to_string());
        meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
        meta.insert("channels".to_string(), res.channels.to_string());
        build_propagate_batch(
            Some(&allowed),
            sub.num_nodes(),
            res.channels,
            &res.states,
            ticket.only_nonzero,
            ticket.top_k,
            meta,
        )
    } else {
        let res = g.propagate_on(&spec, engine).map_err(tg_err_to_status)?;
        let mut meta = HashMap::new();
        meta.insert("iterations".to_string(), res.iterations.to_string());
        meta.insert("residual_l1".to_string(), res.residual_l1.to_string());
        meta.insert("channels".to_string(), res.channels.to_string());
        build_propagate_batch(
            None,
            g.num_nodes(),
            res.channels,
            &res.states,
            ticket.only_nonzero,
            ticket.top_k,
            meta,
        )
    }
}

fn parse_channel_init_vec(
    val: Option<&serde_json::Value>,
    channels: usize,
    fallback_scalar: f32,
    field_name: &str,
) -> std::result::Result<Vec<f32>, Status> {
    let Some(v) = val else {
        return Ok(vec![fallback_scalar; channels]);
    };
    if let Some(num) = v.as_f64() {
        return Ok(vec![num as f32; channels]);
    }
    if let Some(arr) = v.as_array() {
        if arr.len() != channels {
            return Err(Status::invalid_argument(format!(
                "propagate spec '{}' length ({}) must match channels ({})",
                field_name,
                arr.len(),
                channels
            )));
        }
        let mut out = Vec::with_capacity(channels);
        for item in arr {
            let f = item.as_f64().ok_or_else(|| {
                Status::invalid_argument(format!(
                    "propagate spec '{}' must contain numbers",
                    field_name
                ))
            })?;
            out.push(f as f32);
        }
        return Ok(out);
    }
    Err(Status::invalid_argument(format!(
        "propagate spec '{}' must be a number or float array",
        field_name
    )))
}

fn parse_propagate_ticket_spec(
    g: &Graph,
    ticket: &QueryTicket,
    raw_spec: &serde_json::Value,
) -> std::result::Result<PropagateSpec, Status> {
    let mut spec_val: serde_json::Value = match raw_spec {
        serde_json::Value::String(s) => serde_json::from_str(s).map_err(|e| {
            Status::invalid_argument(format!("invalid propagate 'spec' JSON string: {}", e))
        })?,
        other => other.clone(),
    };
    let obj = spec_val
        .as_object_mut()
        .ok_or_else(|| Status::invalid_argument("propagate 'spec' must be a JSON object"))?;

    let has_explicit_max_iters = obj.contains_key("max_iters");
    let has_explicit_tol = obj.contains_key("tol_l1");

    let channels = obj
        .get("channels")
        .and_then(|v| v.as_u64())
        .map_or(1_usize, |c| c as usize);
    if channels == 0 {
        return Err(Status::invalid_argument(
            "propagate 'spec.channels' must be >= 1",
        ));
    }

    let need_auto_init = match obj.get("init_state") {
        None | Some(serde_json::Value::Null) => true,
        Some(serde_json::Value::Array(arr)) => arr.is_empty(),
        _ => false,
    };

    let auto_init_state = if need_auto_init {
        obj.remove("init_state");
        let n = g.num_nodes();
        let default_vec =
            parse_channel_init_vec(obj.get("default_init"), channels, 0.0, "default_init")?;
        let seed_vec = parse_channel_init_vec(obj.get("seed_init"), channels, 1.0, "seed_init")?;

        let mut init_state = Vec::with_capacity(n * channels);
        for _ in 0..n {
            init_state.extend_from_slice(&default_vec);
        }

        let mut seed_ids: Vec<u32> = ticket.seeds.clone();
        if let Some(arr) = obj.get("seeds").and_then(|v| v.as_array()) {
            for item in arr {
                if let Some(u) = item.as_u64() {
                    seed_ids.push(u as u32);
                }
            }
        }
        if let Some(arr) = obj.get("seed_keys").and_then(|v| v.as_array())
            && !arr.is_empty()
        {
            if let Ok(csr) = g.as_csr() {
                for item in arr {
                    if let Some(k) = item.as_str()
                        && let Some(uid) = csr.lookup_node_id(k)
                    {
                        seed_ids.push(uid);
                    }
                }
            } else if let Ok(Some(names)) = g.load_node_names() {
                let name_to_id: HashMap<&str, u32> = names
                    .iter()
                    .enumerate()
                    .map(|(idx, s)| (s.as_str(), idx as u32))
                    .collect();
                for item in arr {
                    if let Some(k) = item.as_str()
                        && let Some(&uid) = name_to_id.get(k)
                    {
                        seed_ids.push(uid);
                    }
                }
            }
        }

        for uid in seed_ids {
            let u = uid as usize;
            if u < n {
                let base = u * channels;
                init_state[base..(base + channels)].copy_from_slice(&seed_vec);
            }
        }
        Some(init_state)
    } else {
        None
    };

    // The Flight envelope owns seed initialization. Only versioned IR fields
    // are admitted by the rule decoder.
    for key in ["seeds", "seed_keys", "seed_init", "default_init"] {
        obj.remove(key);
    }
    let mut spec: PropagateSpec = serde_json::from_value(spec_val)
        .map_err(|e| Status::invalid_argument(format!("invalid PropagateSpec: {}", e)))?;
    if let Some(init_state) = auto_init_state {
        spec.init_state = init_state;
    }
    if !has_explicit_max_iters {
        spec.max_iters = ticket.max_iters.max(1);
    }
    if !has_explicit_tol {
        spec.tol_l1 = ticket.effective_tol();
    }
    Ok(spec)
}

fn slice_propagate_spec_for_mask(
    spec: &PropagateSpec,
    full_num_nodes: usize,
    allowed: &[u32],
) -> std::result::Result<PropagateSpec, Status> {
    let c = spec.channels.max(1);
    let sub_n = allowed.len();
    if allowed.iter().any(|&u| u as usize >= full_num_nodes) {
        return Err(Status::invalid_argument("invalid masked node"));
    }
    let mut sub_spec = spec.without_inputs();
    let sub_len = sub_n
        .checked_mul(c)
        .ok_or_else(|| Status::invalid_argument("masked state size overflow"))?;
    if full_num_nodes.checked_mul(c) == Some(spec.init_state.len()) {
        sub_spec.init_state.reserve_exact(sub_len);
        for &u in allowed {
            let start = u as usize * c;
            sub_spec
                .init_state
                .extend_from_slice(&spec.init_state[start..start + c]);
        }
    } else if spec.init_state.len() == sub_len {
        sub_spec.init_state.clone_from(&spec.init_state);
    } else {
        return Err(Status::invalid_argument(
            "propagation state matches neither full nor masked graph",
        ));
    }
    if let Some(nf) = &spec.node_features {
        sub_spec.node_features = Some(if nf.num_nodes == full_num_nodes {
            nf.select_rows(allowed).map_err(tg_err_to_status)?
        } else if nf.num_nodes == sub_n {
            nf.clone()
        } else {
            return Err(Status::invalid_argument(
                "propagation feature table matches neither full nor masked graph",
            ));
        });
    }
    Ok(sub_spec)
}

//! Inspect registered routes without running a kernel or starting a network job.
//! A positive entry still requires valid parameters and resource admission.
use serde_json::{Value, json};
use tidegraph::{self as tg, AnalyticsOp, BackingKind, Engine, Error, KernelOp, Support};

fn support(result: tg::Result<(String, Support)>) -> tg::Result<Value> {
    Ok(match result {
        Ok((owner, Support::Full)) => json!({"owner":owner,"support":"full"}),
        Ok((owner, Support::Partial(reason))) => {
            json!({"owner":owner,"support":"partial","constraint":reason})
        }
        Ok((_, Support::None(_))) | Err(Error::BackendUnsupported { .. }) => json!("unsupported"),
        Err(Error::BackendNotAvailable { .. }) => json!("unavailable"),
        Err(err) => return Err(err),
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tg::ensure_builtin_backends()?;
    let cluster = tg::register_inproc_cluster(2, Some("matrix_inproc"))?;
    let snapshot = tg::global_registry().snapshot();
    let mut backends = serde_json::Map::new();
    for info in tg::list_backends() {
        let engine = Engine::parse_str(&info.name)?;
        let mut analytics = serde_json::Map::new();
        let mut construction = serde_json::Map::new();
        // Raw error text and generation counters are specific to the host.
        // The matrix only records stable categories and declared constraints.
        if info.available {
            for op in AnalyticsOp::ALL {
                let probe = |kind| {
                    support(
                        snapshot
                            .resolve_analytics(&engine, op, kind, 8192, None)
                            .map(|owner| (owner.name().to_owned(), owner.supports(op, kind))),
                    )
                };
                analytics.insert(
                    op.as_str().into(),
                    json!({
                        "full": probe(BackingKind::InMemory)?,
                        "lazy": probe(BackingKind::DiskScanned)?,
                    }),
                );
            }
            for op in KernelOp::ALL {
                let route = snapshot
                    .resolve_kernel(&engine, op, 8192, 2)
                    .map(|owner| (owner.name().to_owned(), owner.supports_kernel(op)));
                construction.insert(op.as_str().into(), support(route)?);
            }
        }
        backends.insert(
            info.name,
            json!({
                "available": info.available, "tier": info.tier, "shard": info.has_shard,
                "analytics": analytics, "construction": construction,
            }),
        );
    }
    if !cluster.unregister() {
        return Err("lost benchmark registration".into());
    }
    let report = json!({
        "os": std::env::consts::OS, "arch": std::env::consts::ARCH,
        "num_edges":8192, "top_k":2, "backends":backends,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

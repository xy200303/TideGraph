use super::*;
use crate::planner::tests::planner;
use tg_core::edge_stage::EdgeLayout;
use tg_core::{PG_COPY_BINARY_SIGNATURE, PgColKind, artifact::staging_dir};

const COLUMNS: [PgColKind; 4] = [
    PgColKind::Int4,
    PgColKind::Int4,
    PgColKind::Float4,
    PgColKind::Int8,
];

fn edge_stream(rows: i32) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(21 + rows as usize * 38);
    bytes.extend_from_slice(PG_COPY_BINARY_SIGNATURE);
    bytes.extend_from_slice(&[0; 8]);
    for i in 0..rows {
        bytes.extend_from_slice(&4_i16.to_be_bytes());
        for data in [
            (i % 256).to_be_bytes(),
            ((i + 1) % 256).to_be_bytes(),
            (0.25_f32).to_be_bytes(),
        ] {
            bytes.extend_from_slice(&4_i32.to_be_bytes());
            bytes.extend_from_slice(&data);
        }
        bytes.extend_from_slice(&8_i32.to_be_bytes());
        bytes.extend_from_slice(&i64::from(i).to_be_bytes());
    }
    bytes.extend_from_slice(&(-1_i16).to_be_bytes());
    bytes
}

fn source(opts: &PgEdgeOpts) -> GraphSource<'_> {
    GraphSource::Postgres {
        dsn: "password=credential",
        query: "SELECT 1, 2 /* private */",
        opts,
    }
}

#[test]
fn offline_probe_never_opens_a_connection_or_exposes_sql() -> Result<()> {
    let planner = planner(16 << 20);
    let opts = PgEdgeOpts::default();
    let limits = PreflightOpts::default();
    let report = planner.preflight_import(source(&opts), &limits)?;
    assert_eq!(
        report.budget.available_host_bytes,
        Some((16 << 20) * 80 / 100)
    );
    assert!(report.pg_estimate.is_none() && report.recommendation.is_none());
    assert_eq!(report.import_verdict, Verdict::Uncertain);
    let json = serde_json::to_string(&report)?;
    assert!(!json.contains("credential") && !json.contains("private"));
    assert_eq!(planner.budget.usage(Resource::Host)?.reserved_bytes, 0);
    Ok(())
}

#[cfg(feature = "postgres")]
#[test]
fn rejects_tiny_limits_before_dsn_parsing() -> Result<()> {
    let opts = PgEdgeOpts::default();
    let planner = planner(1);
    for mode in [LoadMode::Auto, LoadMode::Full, LoadMode::Lazy] {
        let out = planner.load(source(&opts), mode, &PreflightOpts::default());
        assert!(matches!(
            out,
            Err(Error::BudgetExceeded {
                resource: Resource::Host,
                ..
            })
        ));
    }
    Ok(())
}

#[test]
fn copy_spills_once_and_preserves_every_temporal_edge_and_quota() -> Result<()> {
    let root = staging_dir(&std::env::temp_dir())?;
    let opts = PgEdgeOpts::new()
        .with_directed(false)
        .with_direct_node_ids(true)
        .with_chunk_nodes(8)
        .with_num_nodes_hint(Some(257))
        .with_cache_dir(&root);
    let planner = planner(128 << 20);
    let bytes = edge_stream(200_000);
    let read = |mode, host_limit_bytes, scratch_limit_bytes, buf: &[u8]| -> Result<ImportedGraph> {
        let limits = PreflightOpts {
            host_limit_bytes: Some(host_limit_bytes),
            scratch_limit_bytes,
            ..Default::default()
        };
        let mut admission = planner.stream_admission(source(&opts), mode, &limits)?;
        let mut last = None;
        let mut switches = 0;
        let graph = pg::read_pg_copy(buf, &COLUMNS, &opts, [], |d| {
            let layout = admission.admit(d)?;
            if last.is_some_and(|prev| prev != layout) {
                assert_eq!(layout, EdgeLayout::Buckets);
                switches += 1;
            }
            last = Some(layout);
            Ok(layout)
        })?;
        assert_eq!(switches, usize::from(mode == LoadMode::Auto));
        admission.finish(graph)
    };
    let released = || -> Result<()> {
        for resource in [Resource::Host, Resource::Scratch(0)] {
            assert_eq!(planner.budget.usage(resource)?.reserved_bytes, 0);
        }
        Ok(())
    };
    assert!(matches!(
        read(LoadMode::Full, 16 << 20, None, &bytes),
        Err(Error::BudgetExceeded {
            resource: Resource::Host,
            ..
        })
    ));
    assert!(matches!(
        read(LoadMode::Auto, 16 << 20, Some(0), &bytes),
        Err(Error::BudgetExceeded {
            resource: Resource::Scratch(0),
            ..
        })
    ));
    assert_eq!(std::fs::read_dir(&root)?.count(), 0);
    released()?;
    std::fs::write(root.join("sentinel"), b"keep")?;
    assert!(read(LoadMode::Auto, 16 << 20, None, &bytes[..bytes.len() - 1]).is_err());
    released()?;
    for entry in std::fs::read_dir(&root)? {
        let path = entry?.path();
        assert!(!path.join("data").exists());
        if path.is_dir() {
            for file in std::fs::read_dir(path)? {
                assert!(!file?.path().is_dir());
            }
        }
    }
    assert_eq!(std::fs::read(root.join("sentinel"))?, b"keep");
    let ImportedGraph::Resident(full) = read(LoadMode::Full, 64 << 20, Some(0), &bytes)? else {
        return Err(Error::Internal("full unexpectedly spilled".into()));
    };
    assert_eq!(full.num_nodes, 257);
    assert_eq!(full.indices.len(), 400_000);
    assert_eq!(full.indptr[256], 400_000);
    for mode in [LoadMode::Auto, LoadMode::Lazy] {
        let ImportedGraph::Catalog(disk) = read(mode, 16 << 20, None, &bytes)? else {
            return Err(Error::Internal("expected PG disk catalog".into()));
        };
        let restored = disk.materialize_in_memory()?;
        assert_eq!(restored.indptr, full.indptr);
        assert_eq!(restored.indices, full.indices);
        assert_eq!(restored.weights, full.weights);
        assert_eq!(restored.timestamps_ms, full.timestamps_ms);
        assert!(planner.budget.usage(Resource::Host)?.resident_bytes > 0);
    }
    drop(full);
    released()?;
    std::fs::remove_dir_all(root)?;
    Ok(())
}

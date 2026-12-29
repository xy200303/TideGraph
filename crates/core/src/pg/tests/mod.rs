use super::{cursor::PgBinaryCopyCursor, encode::*, *};
use crate::edge_stage::{EdgeLayout, StagedGraph};
use crate::{CsrGraph, DiskGraphCatalog, Result};
use std::fs;
#[cfg(feature = "postgres")]
mod mock_pg_wire;
fn push_pg_field(buf: &mut Vec<u8>, payload: Option<&[u8]>) {
    match payload {
        Some(bytes) => {
            buf.extend_from_slice(&(bytes.len() as i32).to_be_bytes());
            buf.extend_from_slice(bytes);
        }
        None => {
            buf.extend_from_slice(&(-1_i32).to_be_bytes());
        }
    }
}

fn build_pgvector_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + vals.len() * 4);
    out.extend_from_slice(&(vals.len() as u16).to_be_bytes());
    out.extend_from_slice(&0_u16.to_be_bytes());
    for &v in vals {
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}

fn build_float4_array_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(20 + vals.len() * 8);
    out.extend_from_slice(&1_i32.to_be_bytes()); // ndim = 1
    out.extend_from_slice(&0_i32.to_be_bytes()); // flags = 0
    out.extend_from_slice(&700_u32.to_be_bytes()); // elem_oid = FLOAT4
    out.extend_from_slice(&(vals.len() as i32).to_be_bytes()); // dim
    out.extend_from_slice(&1_i32.to_be_bytes()); // lbound = 1
    for &v in vals {
        out.extend_from_slice(&4_i32.to_be_bytes());
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}

#[test]
fn pg_copy_target_validation_blocks_injection() {
    let (sel, cpy) = parse_pg_copy_target("public.knn_edges (src_id, dst_id, score)").unwrap();
    assert_eq!(
        sel,
        "SELECT src_id, dst_id, score FROM public.knn_edges LIMIT 0"
    );
    assert_eq!(
        cpy,
        "COPY public.knn_edges (src_id, dst_id, score) FROM STDIN (FORMAT BINARY)"
    );

    let (sel2, cpy2) = parse_pg_copy_target("\"MySchema\".\"MyEdges\"").unwrap();
    assert_eq!(sel2, "SELECT * FROM \"MySchema\".\"MyEdges\" LIMIT 0");
    assert_eq!(
        cpy2,
        "COPY \"MySchema\".\"MyEdges\" FROM STDIN (FORMAT BINARY)"
    );

    for bad in [
        "",
        "edges; DROP TABLE users",
        "edges -- comment",
        "123_bad",
        "a.b.c",
        "edges ()",
        "edges (a, b; c)",
    ] {
        assert!(
            parse_pg_copy_target(bad).is_err(),
            "expected '{}' to be rejected",
            bad
        );
    }
}

#[test]
fn pg_temporal_scan_isolated_per_copy_and_aligned() {
    let root = std::env::temp_dir().join(format!(
        "tg-pg-temporal-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir(&root).unwrap();
    fs::write(root.join("sentinel"), b"keep").unwrap();
    let mut bytes = Vec::new();
    write_pg_binary_header(&mut bytes).unwrap();
    for (u, v, w, ts) in [
        (0i32, 2i32, 2f32, 42i64),
        (0, 2, 1., 11),
        (2, 0, 3., -2),
        (1, 1, 4., 10),
        (1, 1, 5., 5),
    ] {
        bytes.extend_from_slice(&4_i16.to_be_bytes());
        push_pg_field(&mut bytes, Some(&u.to_be_bytes()));
        push_pg_field(&mut bytes, Some(&v.to_be_bytes()));
        push_pg_field(&mut bytes, Some(&w.to_be_bytes()));
        push_pg_field(&mut bytes, Some(&ts.to_be_bytes()));
    }
    write_pg_binary_trailer(&mut bytes).unwrap();
    let cols = [
        PgColKind::Int4,
        PgColKind::Int4,
        PgColKind::Float4,
        PgColKind::Int8,
    ];
    let opts = PgEdgeOpts::new()
        .with_directed(false)
        .with_direct_node_ids(true)
        .with_num_nodes_hint(Some(4))
        .with_chunk_nodes(2);
    let expected = resident(bytes.as_slice(), &cols, &opts, None).unwrap();
    let scan = |data: &[u8]| buckets(data, &cols, &opts, None, &root);
    let old = scan(&bytes).unwrap();
    let next = scan(&bytes).unwrap();
    assert_ne!(old.backing_path(), next.backing_path());
    assert!(scan(&bytes[..bytes.len() - 8]).is_err());
    let graph = old.materialize_in_memory().unwrap();
    assert_eq!(graph.num_nodes, 4);
    assert_eq!(graph.num_edges(), 8);
    assert_eq!(graph.indptr, expected.indptr);
    assert_eq!(graph.indices, expected.indices);
    assert_eq!(graph.weights, expected.weights);
    assert_eq!(graph.timestamps_ms, expected.timestamps_ms);
    assert_eq!(fs::read(root.join("sentinel")).unwrap(), b"keep");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn pg_binary_copy_edges_vectors_and_out_of_core_catalog_roundtrip() {
    // 1. UUID vertex stream with isolated node + weighted edges:
    let u0: [u8; 16] = [
        0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44, 0x00,
        0x00,
    ];
    let u1: [u8; 16] = [
        0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44, 0x00,
        0x01,
    ];
    let u2_isolated: [u8; 16] = [
        0x55, 0x0e, 0x84, 0x00, 0xe2, 0x9b, 0x41, 0xd4, 0xa7, 0x16, 0x44, 0x66, 0x55, 0x44, 0x00,
        0x02,
    ];

    let mut nodes_stream = Vec::new();
    write_pg_binary_header(&mut nodes_stream).unwrap();
    for uuid in [&u0, &u1, &u2_isolated] {
        nodes_stream.extend_from_slice(&1_i16.to_be_bytes());
        push_pg_field(&mut nodes_stream, Some(uuid));
    }
    write_pg_binary_trailer(&mut nodes_stream).unwrap();
    let cfg = PgEdgeOpts::new();
    let mut c =
        import::Collector::new(&cfg, &[PgColKind::Uuid; 2], |_| Ok(EdgeLayout::Resident)).unwrap();
    c.nodes(nodes_stream.as_slice(), PgColKind::Uuid).unwrap();
    let StagedGraph::Resident(g) = c.finish().unwrap() else {
        panic!("unexpected layout")
    };
    let seed_names = g.node_names.as_ref().unwrap().to_vec();
    assert_eq!(seed_names.len(), 3);
    assert_eq!(seed_names[0], "550e8400-e29b-41d4-a716-446655440000");

    let mut edge_stream = Vec::new();
    write_pg_binary_header(&mut edge_stream).unwrap();
    edge_stream.extend_from_slice(&3_i16.to_be_bytes());
    push_pg_field(&mut edge_stream, Some(&u0));
    push_pg_field(&mut edge_stream, Some(&u1));
    push_pg_field(&mut edge_stream, Some(&0.875_f32.to_be_bytes()));
    write_pg_binary_trailer(&mut edge_stream).unwrap();

    let opts = PgEdgeOpts::new().with_directed(false).with_chunk_nodes(2);
    let col_kinds = [PgColKind::Uuid, PgColKind::Uuid, PgColKind::Float4];
    let csr = resident(
        edge_stream.as_slice(),
        &col_kinds,
        &opts,
        Some(seed_names.clone()),
    )
    .unwrap();
    assert_eq!(csr.num_nodes, 3, "isolated UUID vertex must be preserved");
    assert_eq!(csr.num_edges(), 2);
    assert_eq!(csr.edge_weight(0, 1).unwrap(), Some(0.875));

    // Round-trip UUID edge export (undirected emits canonical src <= dst = 1 row):
    let mut exported_bytes = Vec::new();
    let n_rows = encode_pg_copy_edges_binary(&mut exported_bytes, &csr, &col_kinds).unwrap();
    assert_eq!(n_rows, 1);
    let reloaded = resident(
        exported_bytes.as_slice(),
        &col_kinds,
        &opts,
        Some(seed_names.clone()),
    )
    .unwrap();
    assert_eq!(reloaded.indptr, csr.indptr);
    assert_eq!(reloaded.indices, csr.indices);

    // Out-of-core `buckets` + Ping-Pong catalog export:
    let tmp_dir = std::env::temp_dir().join(format!(
        "tg_pg_scan_codec_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let catalog = buckets(
        edge_stream.as_slice(),
        &col_kinds,
        &opts,
        Some(seed_names),
        &tmp_dir,
    )
    .unwrap();
    assert_eq!(catalog.num_nodes, 3);
    assert_eq!(catalog.num_edges, 2);
    let mut cat_export = Vec::new();
    let cat_rows =
        encode_pg_copy_catalog_edges_binary(&mut cat_export, &catalog, &col_kinds).unwrap();
    assert_eq!(cat_rows, 1);
    assert_eq!(cat_export, exported_bytes);
    let _ = fs::remove_dir_all(&tmp_dir);

    // 2. `pgvector` (`vector`), `halfvec`, and `float4[]` binary vector streams:
    let mut pgvec_stream = Vec::new();
    write_pg_binary_header(&mut pgvec_stream).unwrap();
    for (id, v) in [(1001_i64, [3.0_f32, 4.0]), (1002_i64, [0.0_f32, 5.0])] {
        pgvec_stream.extend_from_slice(&2_i16.to_be_bytes());
        push_pg_field(&mut pgvec_stream, Some(&id.to_be_bytes()));
        let vb = build_pgvector_bytes(&v);
        push_pg_field(&mut pgvec_stream, Some(&vb));
    }
    write_pg_binary_trailer(&mut pgvec_stream).unwrap();

    let vs = parse_pg_copy_vectors_binary(
        pgvec_stream.as_slice(),
        &[PgColKind::Int8, PgColKind::PgVector],
    )
    .unwrap();
    assert_eq!(vs.num_nodes, 2);
    assert_eq!(vs.dim, 2);
    assert_eq!(
        vs.node_names.as_deref(),
        Some(&["1001".to_string(), "1002".to_string()][..])
    );
    assert!((vs.normalized_data[0] - 0.6).abs() < 1e-6);
    assert!((vs.normalized_data[1] - 0.8).abs() < 1e-6);

    // `float4[]` (`real[]`):
    let mut arr_stream = Vec::new();
    write_pg_binary_header(&mut arr_stream).unwrap();
    arr_stream.extend_from_slice(&1_i16.to_be_bytes());
    let ab = build_float4_array_bytes(&[0.6, 0.8]);
    push_pg_field(&mut arr_stream, Some(&ab));
    write_pg_binary_trailer(&mut arr_stream).unwrap();
    let vs_arr =
        parse_pg_copy_vectors_binary(arr_stream.as_slice(), &[PgColKind::Float4Array]).unwrap();
    assert_eq!(vs_arr.num_nodes, 1);
    assert_eq!(vs_arr.dim, 2);

    // `halfvec` (`f16` 1.0 = 0x3C00, 0.0 = 0x0000):
    let mut hv_stream = Vec::new();
    write_pg_binary_header(&mut hv_stream).unwrap();
    hv_stream.extend_from_slice(&1_i16.to_be_bytes());
    let mut hvb = Vec::new();
    hvb.extend_from_slice(&2_u16.to_be_bytes());
    hvb.extend_from_slice(&0_u16.to_be_bytes());
    hvb.extend_from_slice(&0x3C00_u16.to_be_bytes());
    hvb.extend_from_slice(&0x0000_u16.to_be_bytes());
    push_pg_field(&mut hv_stream, Some(&hvb));
    write_pg_binary_trailer(&mut hv_stream).unwrap();
    let vs_hv =
        parse_pg_copy_vectors_binary(hv_stream.as_slice(), &[PgColKind::PgHalfVec]).unwrap();
    assert!((vs_hv.normalized_data[0] - 1.0).abs() < 1e-6);

    // 3. Score and label binary writeback encoders:
    let mut score_buf = Vec::new();
    let s_rows = encode_pg_copy_node_scores_binary(
        &mut score_buf,
        2,
        vs.node_names.as_deref(),
        &[0.42, 0.58],
        &[PgColKind::Int8, PgColKind::Float4],
    )
    .unwrap();
    assert_eq!(s_rows, 2);

    let mut label_buf = Vec::new();
    let l_rows = encode_pg_copy_node_labels_binary(
        &mut label_buf,
        2,
        vs.node_names.as_deref(),
        &[0, 1],
        &[PgColKind::Int8, PgColKind::Int4],
    )
    .unwrap();
    assert_eq!(l_rows, 2);
}

fn resident(
    bytes: &[u8],
    cols: &[PgColKind],
    opts: &PgEdgeOpts,
    seeds: Option<Vec<String>>,
) -> Result<Box<CsrGraph>> {
    let StagedGraph::Resident(g) =
        read_pg_copy(bytes, cols, opts, seeds.unwrap_or_default(), |_| {
            Ok(EdgeLayout::Resident)
        })?
    else {
        panic!("expected resident")
    };
    Ok(g)
}
fn buckets(
    bytes: &[u8],
    cols: &[PgColKind],
    opts: &PgEdgeOpts,
    seeds: Option<Vec<String>>,
    root: &std::path::Path,
) -> Result<Box<DiskGraphCatalog>> {
    let opts = opts.clone().with_cache_dir(root);
    let StagedGraph::Catalog(g) =
        read_pg_copy(bytes, cols, &opts, seeds.unwrap_or_default(), |_| {
            Ok(EdgeLayout::Buckets)
        })?
    else {
        panic!("expected catalog")
    };
    Ok(g)
}

#[test]
fn truncated_headers_and_oversized_fields_fail_before_buffer_growth() {
    let mut bytes = Vec::new();
    write_pg_binary_header(&mut bytes).unwrap();
    bytes[15..19].copy_from_slice(&1u32.to_be_bytes());
    assert!(PgBinaryCopyCursor::new(bytes.as_slice()).is_err());
    bytes[15..19].copy_from_slice(&0u32.to_be_bytes());
    bytes.extend_from_slice(&1i16.to_be_bytes());
    bytes.extend_from_slice(&i32::MAX.to_be_bytes());
    let mut cur = PgBinaryCopyCursor::new(bytes.as_slice()).unwrap();
    assert_eq!(cur.next_row_fields().unwrap(), Some(1));
    let mut buf = Vec::new();
    assert!(cur.read_field_into(&mut buf).is_err());
    assert_eq!(buf.capacity(), 0);
}

#[test]
fn time_decode_floors_sub_milliseconds_and_rejects_infinite_instants() {
    let decode = |us: i64| decode::decode_timestamp_ms(PgColKind::Timestamp, &us.to_be_bytes(), 1);
    for (us, ms) in [
        (-1001, -2),
        (-1000, -1),
        (-999, -1),
        (-1, -1),
        (0, 0),
        (999, 0),
        (1000, 1),
    ] {
        assert_eq!(decode(us).unwrap(), 946_684_800_000 + ms);
    }
    for us in [i64::MIN, i64::MAX] {
        assert!(decode(us).is_err());
        assert_eq!(
            decode::decode_timestamp_ms(PgColKind::Int8, &us.to_be_bytes(), 1).unwrap(),
            us
        );
    }
}

#[test]
fn empty_copy_still_rejects_wrong_field_types_before_admission() {
    use PgColKind::*;
    for (columns, role) in [
        (vec![Bool, Int4], "src"),
        (vec![Int4, Text], "dst"),
        (vec![Int4, Int4, Text], "weight"),
        (vec![Int4, Int4, Float4, Float8], "timestamp"),
        (vec![Int4, Int4, Float4, Int8, Int4], "additional"),
    ] {
        let opts = PgEdgeOpts::new().with_direct_node_ids(true);
        let result = read_pg_copy(std::io::empty(), &columns, &opts, [], |_| {
            panic!("invalid schema was admitted")
        });
        assert!(matches!(result,Err(crate::Error::InvalidArgument(s)) if s.contains(role)));
    }
}

#[test]
fn cancelled_copy_drops_partial_bucket_output() -> Result<()> {
    use crate::{CancellationToken, Error};
    let root = crate::artifact::staging_dir(&std::env::temp_dir())?;
    let cancel = CancellationToken::default();
    let opts = PgEdgeOpts::new()
        .with_cache_dir(&root)
        .with_cancellation(cancel.clone());
    let mut bytes = Vec::new();
    write_pg_binary_header(&mut bytes)?;
    for _ in 0..2 {
        bytes.extend_from_slice(&2_i16.to_be_bytes());
        push_pg_field(&mut bytes, Some(b"a"));
        push_pg_field(&mut bytes, Some(b"b"));
    }
    write_pg_binary_trailer(&mut bytes)?;
    let columns = [PgColKind::Text, PgColKind::Text];
    let mut collector = import::Collector::new(&opts, &columns, |_| Ok(EdgeLayout::Buckets))?;
    collector.edges(&bytes[..], &columns)?;
    cancel.cancel();
    assert!(matches!(collector.finish(), Err(Error::Cancelled)));
    assert_eq!(fs::read_dir(&root)?.count(), 0);
    fs::remove_dir_all(root)?;
    Ok(())
}

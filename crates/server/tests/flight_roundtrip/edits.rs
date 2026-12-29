//! Exercise the public client over HTTP/2, including producer failure at EOF.
use super::*;
use arrow_array::Int64Array;
use futures_util::{StreamExt, stream};
use tg_distributed::remote::{Channel, ImportOptions, SpaceClient};

fn edges(ids: &[i64]) -> RecordBatch {
    RecordBatch::try_from_iter([
        (
            "src",
            Arc::new(UInt32Array::from(vec![0; ids.len()])) as ArrayRef,
        ),
        (
            "dst",
            Arc::new(UInt32Array::from(vec![1; ids.len()])) as ArrayRef,
        ),
        (
            "edge_seq_id",
            Arc::new(Int64Array::from(ids.to_vec())) as ArrayRef,
        ),
    ])
    .unwrap()
}

#[test]
fn rust_client_edits_pinned_version() {
    const TOKEN: &str = "test-writer";
    let svc = TideGraphFlightService::new(Engine::Cpu, None, Some(TOKEN.into()));
    let manager = Arc::clone(svc.space_manager());
    let mut handle = start_flight_server("127.0.0.1:0", svc).unwrap();
    let endpoint = format!("http://{}", handle.addr());
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            let channel = Channel::from_shared(endpoint)
                .unwrap()
                .connect()
                .await
                .unwrap();
            let mut client = SpaceClient::new(channel.clone(), Some(TOKEN), 5000).unwrap();
            let opts = ImportOptions {
                mode: tg_core::LoadMode::Full,
                directed: false,
                seq_id: 10,
                edge_seq_id_col: Some("edge_seq_id".into()),
                ..Default::default()
            };
            let info = client
                .import_arrow(
                    "parallel",
                    stream::iter([Ok(edges(&[7, 8])), Ok(edges(&[9]))]),
                    3,
                    &opts,
                )
                .await
                .unwrap();
            assert_eq!((info.num_edges, info.logical_num_edges), (6, 3));
            let parent = client.edit_snapshot("parallel").await.unwrap();
            let space = manager.get_or_wake_space("parallel").unwrap();
            let before = space.load();
            let mut denied = SpaceClient::new(channel.clone(), Some("wrong-secret"), 5000).unwrap();
            let err = denied
                .edit_snapshot("parallel")
                .await
                .unwrap_err()
                .to_string();
            assert!(!err.contains("wrong-secret"));

            let failed = stream::iter([
                Ok(edges(&[7])),
                Ok(edges(&[8])),
                Err(tg_core::Error::Cancelled),
            ]);
            assert!(
                client
                    .remove_edges_by_id(&parent, failed, 2, 11, None)
                    .await
                    .is_err()
            );
            let mut impatient = SpaceClient::new(channel, Some(TOKEN), 150).unwrap();
            let stalled = stream::iter([Ok(edges(&[7])), Ok(edges(&[8]))]).chain(stream::pending());
            let err = impatient
                .remove_edges_by_id(&parent, stalled, 2, 11, None)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("deadline exceeded"), "{err}");
            assert_eq!(client.edit_snapshot("parallel").await.unwrap(), parent);

            let pages = || stream::iter([Ok(edges(&[7])), Ok(edges(&[8]))]);
            let receipt = client
                .remove_edges_by_id(&parent, pages(), 2, 11, None)
                .await
                .unwrap();
            assert_eq!(
                (
                    receipt.num_edges,
                    receipt.logical_num_edges,
                    receipt.applied_seq
                ),
                (2, 1, 11)
            );
            let next = client.edit_snapshot("parallel").await.unwrap();
            assert_ne!(next.revision, parent.revision);
            let err = client
                .remove_edges_by_id(&parent, pages(), 2, 12, None)
                .await
                .unwrap_err();
            assert!(err.to_string().contains("stale"), "{err}");
            assert_eq!(next, client.edit_snapshot("parallel").await.unwrap());
            for u in [0, 1] {
                let mut seen = Vec::new();
                before.visit_outgoing_row(u, |_, _, _, _, id| seen.push(id));
                seen.sort_unstable();
                assert_eq!(seen, [7, 8, 9]);
                seen.clear();
                space
                    .load()
                    .visit_outgoing_row(u, |_, _, _, _, id| seen.push(id));
                assert_eq!(seen, [9]);
            }
            let corrupt = stream::iter([Ok(edges(&[])), Err(tg_core::Error::Cancelled)]);
            assert!(
                client
                    .import_arrow("parallel", corrupt, 0, &opts)
                    .await
                    .is_err()
            );
            assert_eq!(next, client.edit_snapshot("parallel").await.unwrap());
            let empty = client
                .import_arrow("empty", stream::iter([Ok(edges(&[]))]), 0, &opts)
                .await
                .unwrap();
            assert_eq!(empty.num_edges, 0);
        });
    handle.shutdown();
}

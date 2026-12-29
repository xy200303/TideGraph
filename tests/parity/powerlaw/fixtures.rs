//! Synthetic power-law bipartite feature generators for cross-backend parity suites.
#![allow(unused_imports)]

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tidegraph::{
    self as tg, AnalyticsOp, AnalyticsPlugin, BackendTier, BackingKind, BuildOpts, CsrGraph,
    Engine, Error, FeatureSet, GraphView, PageRankResult, QualityObjective, Support,
    UNREACHABLE_HOP, WorkerServer,
};

pub(super) fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub(super) fn generate_powerlaw_feature_dataset(
    num_nodes: usize,
    weighted_idf: bool,
) -> FeatureSet {
    let mut seed = 0x2026_1211_CAFE_BEEF_u64;
    let mut node_names = Vec::with_capacity(num_nodes);
    let mut feature_sets = Vec::with_capacity(num_nodes);

    for i in 0..num_nodes {
        node_names.push(format!("NODE_{:09}", 110_000_000 + i));
        let mut feats = Vec::new();

        for hub in ["HUB_A", "HUB_B", "HUB_C", "HUB_D"] {
            if (next_rand(&mut seed) % 100) < 80 {
                feats.push(hub.to_string());
            }
        }

        let cluster_id = i % 6;
        for marker in 0..5 {
            if (next_rand(&mut seed) % 100) < 85 {
                feats.push(format!("RARE_SIG_C{}_M{}", cluster_id, marker));
            }
        }

        let extra = 2 + (next_rand(&mut seed) % 4) as usize;
        for _ in 0..extra {
            let f_id = next_rand(&mut seed) % 100;
            feats.push(format!("FEAT_{:03}", f_id));
        }

        feature_sets.push(feats);
    }

    tg::encode_features_slice(&node_names, &feature_sets, weighted_idf).unwrap()
}

//! Process-wide promises and worker-local candidate I/O have distinct scopes.
//! The application budget excludes untracked allocations and OS file caches.
use prost::Message;
use std::{
    fmt::Write,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
};

use tg_core::{Resource, process_budget};
use tg_distributed::WorkerState;

/// Per-service counters. A message is counted when decoded or yielded by
/// Flight, not when acknowledged by the peer. No extra encoding or buffering.
#[derive(Default)]
pub(super) struct FlightCounters {
    pub(super) sbm: std::sync::Arc<Traffic>,
    pub(super) edits: std::sync::Arc<Traffic>,
}

#[derive(Default)]
pub(super) struct Traffic {
    rx_bytes: AtomicU64,
    tx_bytes: AtomicU64,
    received: AtomicU64,
    sent: AtomicU64,
}

impl Traffic {
    pub(super) fn receive(&self, message: &impl Message) {
        self.rx_bytes
            .fetch_add(message.encoded_len() as u64, Relaxed);
        self.received.fetch_add(1, Relaxed);
    }

    pub(super) fn send(&self, message: &impl Message) {
        self.tx_bytes
            .fetch_add(message.encoded_len() as u64, Relaxed);
        self.sent.fetch_add(1, Relaxed);
    }
}

fn render_traffic(out: &mut String, name: &str, counters: &Traffic) {
    for (field, description, value) in [
        ("rx_bytes", "Protobuf bytes received", &counters.rx_bytes),
        ("tx_bytes", "Protobuf bytes yielded", &counters.tx_bytes),
        (
            "messages_received",
            "Flight messages received",
            &counters.received,
        ),
        ("messages_sent", "Flight messages yielded", &counters.sent),
    ] {
        let value = value.load(Relaxed);
        let _ = writeln!(
            out,
            "# HELP tidegraph_{name}_{field}_total {description} for authorized {name} requests.\n\
             # TYPE tidegraph_{name}_{field}_total counter\n\
             tidegraph_{name}_{field}_total {value}"
        );
    }
}

pub(super) fn render(worker: &WorkerState, counters: &FlightCounters) -> String {
    let mut out = String::with_capacity(4096);
    render_traffic(&mut out, "sbm", &counters.sbm);
    render_traffic(&mut out, "edge_edits", &counters.edits);
    for (prefix, resource, current) in [
        ("flight", Resource::Flight, "inflight"),
        ("host", Resource::Host, "reserved"),
        ("scratch", Resource::Scratch(0), "reserved"),
    ] {
        let Ok(usage) = process_budget().usage(resource) else {
            continue;
        };
        let limit = usage.limit_bytes.filter(|&n| n != usize::MAX);
        for (field, description, value) in [
            (
                current,
                "Current process reservations",
                Some(usage.reserved_bytes),
            ),
            ("peak", "Peak process reservations", Some(usage.peak_bytes)),
            ("limit", "Raw process limit, -1 if unset", limit),
            (
                "usable_limit",
                "Process limit after watermark, -1 if unset",
                limit.map(|n| usage.usable_bytes(n)),
            ),
        ] {
            let value = value.map_or(-1, |n| n as i128);
            let _ = writeln!(
                out,
                "# HELP tidegraph_worker_{prefix}_{field}_bytes {description} for tracked {prefix} bytes.\n\
                 # TYPE tidegraph_worker_{prefix}_{field}_bytes gauge\n\
                 tidegraph_worker_{prefix}_{field}_bytes {value}"
            );
        }
    }
    let io = worker.top_k_io();
    for (field, description, value) in [
        ("hits", "Blocks served from host memory", io.hits),
        (
            "evictions",
            "Blocks released from host memory",
            io.evictions,
        ),
        ("reads", "Blocks verified after scratch read", io.reads),
        ("writes", "Blocks written to scratch", io.writes),
        (
            "read_bytes",
            "Verified scratch payload bytes read",
            io.read_bytes,
        ),
        (
            "written_bytes",
            "Scratch payload bytes written",
            io.written_bytes,
        ),
    ] {
        let _ = writeln!(
            out,
            "# HELP tidegraph_worker_top_k_candidate_{field}_total {description} for Top-K candidates.\n\
             # TYPE tidegraph_worker_top_k_candidate_{field}_total counter\n\
             tidegraph_worker_top_k_candidate_{field}_total {value}"
        );
    }
    out
}

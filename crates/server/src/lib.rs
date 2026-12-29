//! `tg-server`: Unified single-port `tidegraphd` engine co-hosting:
//! - `tidegraph.v1.TideGraphService` (strongly-typed Protobuf v3 gRPC space lifecycle, Read-Your-Writes delta sync,
//!   single-flight PG pipelines, `ContextSubgraph` & `CausalSubgraph`),
//! - `Apache Arrow Flight` (`FlightService`: bulk zero-copy `RecordBatch` `DoPut`/`DoGet` + distributed worker `DoExchange`),
//! - HTTP `/readyz` & `/healthz` readiness probes.

#[cfg(feature = "flight")]
pub mod auth;
#[cfg(feature = "flight")]
pub mod flight_service;
#[cfg(feature = "flight")]
pub mod grpc_service;

/// Dropping an RPC future must also signal any detached blocking worker.
#[cfg(feature = "flight")]
struct CancelOnDrop(tg_core::CancellationToken);

#[cfg(feature = "flight")]
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// True when `tg-server` was compiled with `--features flight`.
#[inline]
pub const fn has_flight_service() -> bool {
    cfg!(feature = "flight")
}

//! `tg-server`: Unified single-port `tidegraphd` engine co-hosting `TideGraphService` gRPC,
//! `Apache Arrow Flight` (`FlightService`), and HTTP `/readyz`, `/healthz`, `/metrics` probes.

#[cfg(feature = "flight")]
pub mod auth;
#[cfg(feature = "flight")]
pub mod context;
#[cfg(feature = "flight")]
pub(crate) use context::CancelOnDrop;
#[cfg(feature = "flight")]
mod error;
#[cfg(feature = "flight")]
pub mod flight;
#[cfg(feature = "flight")]
pub use flight as flight_service;
#[cfg(feature = "flight")]
pub mod grpc;
#[cfg(feature = "flight")]
pub use grpc as grpc_service;
#[cfg(feature = "flight")]
mod health;
#[cfg(feature = "flight")]
pub mod listen;
#[cfg(feature = "flight")]
mod query;

/// True when `tg-server` was compiled with `--features flight`.
#[inline]
pub const fn has_flight_service() -> bool {
    cfg!(feature = "flight")
}

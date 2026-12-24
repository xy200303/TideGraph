//! `tg-server`: TideGraph single-process distributed worker (`TGD1` peer mesh)
//! and optional standard `Apache Arrow Flight` (gRPC) service (`--features flight`).

#[cfg(feature = "flight")]
pub mod flight_service;

/// True when `tg-server` was compiled with `--features flight`.
#[inline]
pub const fn has_flight_service() -> bool {
    cfg!(feature = "flight")
}

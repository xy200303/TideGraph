//! Standard `Apache Arrow Flight` data-plane and distributed worker mesh service.

mod action;
mod exchange;
mod get;
mod put;
pub(crate) mod results;
mod sbm;
mod service;
pub(crate) mod statistics;
pub(crate) mod ticket;
pub(crate) mod worker_metrics;

pub use crate::listen::{FlightServerHandle, serve_flight_blocking, start_flight_server};
pub(crate) use service::BoxFlightStream;
pub use service::{TRAFFIC_MODEL_EDGE_EDITS, TRAFFIC_MODEL_SBM, TideGraphFlightService};

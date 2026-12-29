//! Pure C99 ABI boundary (`include/tidegraph.h`) for TideGraph.
#![allow(
    clippy::missing_safety_doc,
    clippy::too_many_arguments,
    linker_messages
)]

pub mod api;
mod arrow_csr;
mod buffers;
mod columns;
mod error;
mod guard;
mod handles;
mod options;
mod scores;

pub use api::*;
pub use arrow_csr::*;
pub(crate) use buffers::alloc_c_string;
pub use buffers::*;
pub use error::{TgStatus, tg_last_error_message};
pub(crate) use guard::ffi_guard;
pub use handles::*;
pub use options::*;
pub(crate) use options::{
    checked_options, cstr_to_str, parse_optional_path, parse_optional_string, resolve_c_engine,
    resolve_c_lp_metric,
};
pub use scores::*;

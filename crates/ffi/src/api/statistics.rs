//! Statistical network inference (`ERGM` fit, simulation, and goodness-of-fit).

use crate::error::TgStatus;
use crate::guard::ffi_guard;
use crate::handles::TgGraph;
use crate::options::{TgEngine, cstr_to_str, resolve_c_engine};
use std::ffi::CString;
use std::os::raw::c_char;
use tg_core::Error;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_ergm_fit_json(
    graph: *const TgGraph,
    opts_json: *const c_char,
    engine: TgEngine,
    out_result_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || opts_json.is_null() || out_result_json.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_ergm_fit_json".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let opts_str = unsafe { cstr_to_str(opts_json, "opts_json")? };
        let eng = resolve_c_engine(engine)?;
        let json_out = g.ergm_fit_json(opts_str, eng)?;
        let c_str = CString::new(json_out)
            .map_err(|_| Error::InvalidArgument("ErgmFitResult contained interior NUL".into()))?;
        unsafe {
            *out_result_json = c_str.into_raw();
        }
        Ok(())
    })
}

/// Simulate a new binary simple [`TgGraph`] from an Exponential Random Graph Model via Tie-No-Tie (`TNT`) MCMC.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_ergm_simulate_json(
    graph: *const TgGraph,
    opts_json: *const c_char,
    engine: TgEngine,
    out_sim_graph: *mut *mut TgGraph,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || opts_json.is_null() || out_sim_graph.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_ergm_simulate_json".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let opts_str = unsafe { cstr_to_str(opts_json, "opts_json")? };
        let eng = resolve_c_engine(engine)?;
        let sim_g = g.ergm_simulate_json(opts_str, eng)?;
        unsafe {
            *out_sim_graph = Box::into_raw(Box::new(TgGraph { inner: sim_g }));
        }
        Ok(())
    })
}

/// Evaluate ERGM Goodness-of-Fit diagnostics (`ergm_gof`) from JSON [`tg_runtime::ErgmGofOpts`], writing JSON
/// [`tg_runtime::ErgmGofResult`] into `*out_result_json` (free via [`crate::tg_string_free`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tg_graph_ergm_gof_json(
    graph: *const TgGraph,
    opts_json: *const c_char,
    engine: TgEngine,
    out_result_json: *mut *mut c_char,
) -> TgStatus {
    ffi_guard(|| {
        if graph.is_null() || opts_json.is_null() || out_result_json.is_null() {
            return Err(Error::InvalidArgument(
                "null pointer in tg_graph_ergm_gof_json".into(),
            ));
        }
        let g = unsafe { &(*graph).inner };
        let opts_str = unsafe { cstr_to_str(opts_json, "opts_json")? };
        let eng = resolve_c_engine(engine)?;
        let json_out = g.ergm_gof_json(opts_str, eng)?;
        let c_str = CString::new(json_out)
            .map_err(|_| Error::InvalidArgument("ErgmGofResult contained interior NUL".into()))?;
        unsafe {
            *out_result_json = c_str.into_raw();
        }
        Ok(())
    })
}

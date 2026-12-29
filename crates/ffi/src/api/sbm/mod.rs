//! Stochastic Block Model (`tg_graph_sbm_fit`) C99 ABI entry point.

mod fit;
#[cfg(test)]
mod tests;

pub use fit::tg_graph_sbm_fit;

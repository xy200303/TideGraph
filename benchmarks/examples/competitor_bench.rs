//! CLI entry point for the multi-track TideGraph vs `petgraph` benchmark suite.

fn main() {
    if let Err(err) = tg_bench::operators::competitors::run() {
        eprintln!("competitor_bench failed: {err}");
        std::process::exit(1);
    }
}

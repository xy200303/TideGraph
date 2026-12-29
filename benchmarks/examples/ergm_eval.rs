//! CLI entry point for the native 64B-CSR ERGM oracle parity and scaling benchmark.

fn main() -> tidegraph::Result<()> {
    tg_bench::operators::ergm::run()
}

//! CLI entry point for the multi-backend numerical accuracy and ground-truth dump suite.

fn main() -> tidegraph::Result<()> {
    tg_bench::operators::accuracy::run()
}

//! CLI entry point for the adversarial dirty-data, boundary, and pathological topology suite.

fn main() -> tidegraph::Result<()> {
    tg_bench::operators::robustness::run()
}

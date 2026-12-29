"""Build the production Rust workspace from the Docker source set without benchmarks."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    target = ROOT / "target"
    target.mkdir(exist_ok=True)
    if not target.resolve().is_relative_to(ROOT):
        raise ValueError("target must stay within the workspace")
    with tempfile.TemporaryDirectory(prefix="prod-check-", dir=target) as work:
        src = Path(work).resolve()
        if src.parent != target.resolve():
            raise ValueError("unexpected temporary workspace")
        for name in ("Cargo.toml", "Cargo.lock", "README.md"):
            shutil.copyfile(ROOT / name, src / name)
        for name in ("crates", "tests"):
            shutil.copytree(ROOT / name, src / name, ignore=shutil.ignore_patterns("target", "__pycache__"))
        env = {**os.environ, "CARGO_TARGET_DIR": str(target)}
        data = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--no-deps", "--locked", "--format-version", "1"],
            cwd=src, env=env,
        ))
        sdk = next(p for p in data["packages"] if p["name"] == "tidegraph")
        examples = {t["name"] for t in sdk["targets"] if "example" in t["kind"]}
        tests = {t["name"] for t in sdk["targets"] if "test" in t["kind"]}
        if examples != {"viz_atlas"} or not tests:
            raise RuntimeError(f"unexpected targets {examples}, {tests}")
        subprocess.run(
            ["cargo", "check", "--workspace", "--all-targets", "--locked", "-j", "2"],
            check=True, cwd=src, env=env,
        )
        print(f"Standalone check passed for {len(data['packages'])} packages and {len(tests)} facade tests")


if __name__ == "__main__":
    main()

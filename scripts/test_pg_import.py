"""Exercise the postgres-enabled SDK against a disposable loopback cluster."""

import argparse
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from ephemeral_pg import postgres

ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20


def load_sdk(native):
    if native:
        sys.path.insert(0, str(ROOT / "sdks/python/src"))
        name = "tidegraph._native"
        loader = importlib.machinery.ExtensionFileLoader(name, str(native.resolve()))
        spec = importlib.util.spec_from_loader(name, loader)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        loader.exec_module(module)
    import tidegraph

    return tidegraph


def verify(tg, root, dsn, log):
    edges = ("SELECT (i%256)::int, ((i+1)%256)::int, 1::real, i::bigint "
             "FROM generate_series(0,199999) i")
    nodes = "SELECT 400::int"
    cache = root / "cache"
    settings = dict(directed=False, direct_node_ids=True, nodes_query=nodes,
                    chunk_nodes=8, cache_dir=str(cache), host_limit_bytes=16 * MIB)

    def copies(marker):
        # On failure PostgreSQL repeats the SQL as a STATEMENT diagnostic.
        return sum("COPY (" in line and marker in line and "STATEMENT:" not in line
                   for line in log.read_text(encoding="utf8", errors="replace").splitlines())

    local = tg.preflight_pg(dsn, edges, **settings)
    assert "pg_estimate" not in local and not cache.exists()
    plan = tg.preflight_pg(dsn, edges, explain_timeout_ms=2000, **settings)
    assert plan["pg_estimate"]["edge_rows"] == 200000, plan
    assert plan["pg_estimate"]["node_rows"] == 1 and plan["recommendation"] is None
    assert not copies("generate_series") and not cache.exists()
    assert "password" not in str(plan) and "generate_series" not in str(plan)

    def reject(args, query, expected):
        try:
            tg.import_pg(dsn, query, **args)
        except expected as err:
            assert "password" not in str(err)
        else:
            raise AssertionError("invalid or over-budget import succeeded")

    reject(dict(settings, mode="full"), edges, tg.TideGraphRuntimeError)
    reject(dict(settings, scratch_limit_bytes=0), edges, tg.TideGraphRuntimeError)
    assert not cache.exists()
    reject(dict(settings, mode="lazy", num_nodes_hint=300), edges, tg.InvalidArgumentError)
    reject(dict(mode="lazy", cache_dir=str(cache)), "SELECT 'ok'::text, E'a\\nb'::text",
           tg.InvalidArgumentError)
    reject(dict(settings, mode="lazy"), "SELECT 0, NULL::int", tg.InvalidArgumentError)
    # Validate metadata even if COPY would have no records or no non-NULL values.
    for i, (role, query, vertices) in enumerate([
        ("src", "SELECT 1.0::real, 2 WHERE false", nodes),
        ("dst", "SELECT 1, NULL::text", nodes),
        ("weight", "SELECT 1, 2, NULL::text", nodes),
        ("timestamp", "SELECT 1, 2, 1::real, NULL::text", nodes),
        ("nodes_query", "SELECT 1, 2", "SELECT NULL::text WHERE false"),
    ]):
        marker = f"invalid_role_{i}"
        args = dict(settings, nodes_query=vertices + f" /*{marker}*/")
        sql = query + f" /*{marker}*/"
        for mode in ("auto", "full", "lazy", "explain"):
            try:
                if mode == "explain":
                    tg.preflight_pg(dsn, sql, explain_timeout_ms=2000, **args)
                else:
                    tg.import_pg(dsn, sql, mode=mode, **args)
            except tg.InvalidArgumentError as error:
                assert role in str(error) and "password" not in str(error), str(error)
            else:
                raise AssertionError(f"accepted invalid {role} in {mode}")
        assert copies(marker) == 0
    print("PostgreSQL rejected all 20 invalid column roles before COPY")
    assert not list(cache.rglob("*.parquet")) and not list(cache.rglob("*.yaml"))
    # Terminate only the current COPY connection in the disposable cluster.
    # Send enough records first to leave the initial receive buffer behind.
    for mode in ("lazy", "full"):
        marker = f"interrupted_{mode}"
        partial = (
            "SELECT (i%256)::int, CASE WHEN i=100000 THEN "
            "pg_terminate_backend(pg_backend_pid())::int ELSE ((i+1)%256)::int END "
            f"FROM generate_series(0,100000) i /*{marker}*/"
        )
        scratch = root / marker
        args = dict(settings, mode=mode, cache_dir=str(scratch), host_limit_bytes=64 * MIB)
        reject(args, partial, tg.IoError)
        assert copies(marker) == 1
        assert not any(p.is_file() for p in scratch.rglob("*"))
        graph = tg.import_pg(dsn, "SELECT 1, 2", **args)
        assert graph.logical_num_edges == 1 and graph.degree(400) == 0
        del graph
    print("Interrupted COPY discarded partial results and allowed a fresh full/lazy import")
    for mode, cap in (("auto", 16), ("full", 64), ("lazy", 16), ("auto", 64)):
        marker = f"case_{mode}_{cap}"
        args = dict(settings, mode=mode, host_limit_bytes=cap * MIB,
                    nodes_query=nodes + f" /*nodes_{marker}*/")
        graph = tg.import_pg(dsn, edges + f" /*edges_{marker}*/", **args)
        assert graph.is_disk_scanned == (cap == 16)
        assert graph.num_nodes == 401 and graph.num_edges == 400000
        assert graph.logical_num_edges == 200000 and graph.degree(400) == 0
        assert copies("edges_" + marker) == copies("nodes_" + marker) == 1
        print(f"{marker} 401 vertices, 200000 logical edges, one COPY per input")
        del graph
    for mode in ("full", "lazy"):
        graph = tg.import_pg(
            dsn, "SELECT current_setting('transaction_isolation'), "
            "current_setting('transaction_read_only'), NULL::real, NULL::bigint",
            nodes_query="SELECT 'isolated'::text", mode=mode, cache_dir=str(cache),
        )
        assert graph.node_names() == ["isolated", "repeatable read", "on"]
        assert graph.edge_weight(1, 2) == 1.0
        env = dict(os.environ, PGUSER="tg_test", PGPASSWORD=dsn.split("password=")[1],
                   PGHOST="127.0.0.1", PGPORT=dsn.split("port=")[1].split()[0], PGDATABASE="postgres")
        table = f"export_{mode}"
        subprocess.run(
            ["psql", "-X", "-v", "ON_ERROR_STOP=1", "-c",
             f"CREATE TABLE {table} (a text, b text, w real)"],
            env=env, check=True, stdout=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert graph.export_pg(dsn, table) == 1
        check = tg.import_pg(dsn, f"SELECT a,b,w FROM {table}", mode="full")
        assert check.node_names() == ["repeatable read", "on"] and check.edge_weight(0, 1) == 1.0
    print("EXPLAIN, quota refusal, invalid input cleanup, isolation, names and export passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--parity", action="store_true", help="compare each temporal edge by external ID")
    parser.add_argument("--server", action="store_true", help="test the gRPC MountSpace route")
    args = parser.parse_args()
    tg = load_sdk(args.native)
    with tempfile.TemporaryDirectory(prefix="tg-pg-test-") as directory:
        root = Path(directory)
        with postgres(root) as (dsn, log):
            verify(tg, root, dsn, log)
            if args.parity:
                name = "import_fidelity::postgres_temporal_multisets"
                result = subprocess.run(
                    ["cargo", "test", "--locked", "-p", "tidegraph", "--features", "postgres",
                     "--test", "checkpoint_parity", "-j", "2", "--", "--ignored", "--exact", name],
                    env=dict(os.environ, TG_EPHEMERAL_PG_DSN=dsn, TIDEGRAPH_MAX_MATERIALIZE_BYTES="0"),
                    cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    encoding="utf8", errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                print(result.stdout.replace(dsn, "[redacted]"))
                result.check_returncode()
                if f"test {name} ... ok" not in result.stdout:
                    raise RuntimeError("temporal graph parity test did not run")
            if args.server:
                result = subprocess.run(
                    ["cargo", "test", "--locked", "-p", "tg-server", "--features", "postgres,redb",
                     "--test", "security_and_stability", "-j", "2", "--", "--ignored", "--exact",
                     "postgres_mount_modes"],
                    env=dict(os.environ, TG_EPHEMERAL_PG_DSN=dsn), cwd=ROOT,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    encoding="utf8", errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                print(result.stdout.replace(dsn, "[redacted]"))
                result.check_returncode()
                if "test postgres_mount_modes ... ok" not in result.stdout:
                    raise RuntimeError("gRPC mount acceptance test did not run")


if __name__ == "__main__":
    main()

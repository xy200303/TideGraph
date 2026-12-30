"""Exercise the installed SDK against an ephemeral loopback S3 endpoint.

Requires an object-store wheel and moto[s3,server] in the test environment.
No cloud credentials, Docker daemon or external bucket are used.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


def verify(root: Path, endpoint: str) -> None:
    import boto3
    import tidegraph as tg

    assert tg.has_object_store_backend()
    client = boto3.client("s3", endpoint_url=endpoint, region_name="us-east-1")
    bucket = "tg-fixture"
    client.create_bucket(Bucket=bucket)
    graph = tg.import_temporal_edges(
        [(0, 1, 2.0, -7), (0, 1, 3.0, 4), (3, 0, -1.0, 101)],
        directed=True, num_nodes=5,
    )
    path = root / "data"
    graph.export_graphar(str(path), chunk_nodes=2)
    objects = {file.relative_to(root).as_posix(): file.read_bytes()
               for file in path.rglob("*") if file.is_file()}
    target = "data/edge/node_sim_node/ordered_by_source/adj_list/chunk1.parquet"
    saved = objects.pop(target)
    uri = f"s3://{bucket}/data"
    for name, body in objects.items():
        client.put_object(Bucket=bucket, Key=name, Body=body)
    for body in (None, saved[:8]):
        if body is not None:
            client.put_object(Bucket=bucket, Key=target, Body=body)
        try:
            tg.import_graphar_uri(uri)
        except tg.TideGraphError as err:
            assert "tg-local-secret" not in str(err)
        else:
            raise AssertionError("incomplete GraphAr generation was accepted")
    client.put_object(Bucket=bucket, Key=target, Body=saved)
    restored = tg.import_graphar_uri(uri)
    assert restored.num_nodes == 5 and restored.num_edges == 3
    assert restored.csr_arrays() == graph.csr_arrays()
    assert restored.edge_timestamp_ms(3, 0) == 101
    assert restored.degree(4) == 0
    print("S3 loopback passed missing and truncated objects, repair, temporal edges and isolated IDs")


def main() -> None:
    from moto.server import ThreadedMotoServer

    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("AWS_")}
    env.update(AWS_ACCESS_KEY_ID="tg-local", AWS_SECRET_ACCESS_KEY="tg-local-secret",
               AWS_REGION="us-east-1", AWS_EC2_METADATA_DISABLED="true", NO_PROXY="127.0.0.1",
               AWS_CONFIG_FILE=os.devnull, AWS_SHARED_CREDENTIALS_FILE=os.devnull)
    with patch.dict(os.environ, env, clear=True), TemporaryDirectory(prefix="tg-s3-") as tmp:
        server = ThreadedMotoServer(ip_address="127.0.0.1", port=0, verbose=False)
        server.start()
        try:
            host, port = server.get_host_and_port()
            assert host == "127.0.0.1" and port > 0
            os.environ["AWS_ENDPOINT"] = endpoint = f"http://{host}:{port}"
            verify(Path(tmp), endpoint)
        finally:
            server.stop()


if __name__ == "__main__":
    main()

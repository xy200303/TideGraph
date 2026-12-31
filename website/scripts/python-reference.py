"""Regenerate the bilingual signature index from the installed preview SDK."""

import inspect
from pathlib import Path

import tidegraph as tg

DOCS = Path(__file__).resolve().parents[1] / "src/content/docs/sdk"
CLASSES = (
    tg.Graph,
    tg.FeatureSet,
    tg.VectorSet,
    tg.ImplicitGraph,
    tg.NeighborSampler,
    tg.NeighborBatch,
    tg.TrainingSnapshot,
    tg.TrainingWriter,
    tg.RemoteClient,
    tg.ClusterHandle,
    tg.WorkerServer,
    tg.MetaStore,
)


def signature(obj):
    sig = inspect.signature(obj)
    params = [p for p in sig.parameters.values() if p.name not in ("self", "cls")]
    return str(sig.replace(parameters=params))


def index():
    # Show the public spelling exported by the SDK, independent of the module layout.
    yield "## tidegraph"
    for name in sorted(tg.__all__):
        obj = getattr(tg, name)
        if inspect.isfunction(obj) or inspect.isbuiltin(obj):
            yield f"- `tg.{name}{signature(obj)}`"
    for cls in CLASSES:
        yield f"## {cls.__name__}"
        if cls in (tg.RemoteClient, tg.ImplicitGraph, tg.MetaStore):
            yield f"- `tg.{cls.__name__}{signature(cls)}`"
        for name, obj in inspect.getmembers(cls):
            if name.startswith("_"):
                continue
            if isinstance(obj, property):
                yield f"- `{name}`"
            elif callable(obj):
                yield f"- `{name}{signature(obj)}`"


if __name__ == "__main__":
    body = "\n".join(index()).replace("## ", "\n## ")
    for suffix in ("", ".en"):
        file = DOCS / f"python-reference{suffix}.mdx"
        intro = file.read_text(encoding="utf8").split("\n## ")[0].rstrip()
        file.write_text(intro + "\n" + body + "\n", encoding="utf8")

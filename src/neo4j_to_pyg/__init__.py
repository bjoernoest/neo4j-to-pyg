"""Export a Neo4j subgraph to a versioned Parquet snapshot, load it into PyG.

Two steps, usable apart:

    from neo4j_to_pyg import export            # Neo4j  -> Parquet snapshot
    from neo4j_to_pyg import load_hetero, keys_for   # snapshot -> HeteroData

`load_hetero` needs torch and torch_geometric, which are an extra, so it is
imported lazily: `pip install neo4j-to-pyg` on its own still gives a working
exporter.
"""
from __future__ import annotations

__all__ = ["export", "load", "load_hetero", "keys_for", "__version__"]

__version__ = "0.1.0"


def __getattr__(name: str):
    if name in ("load_hetero", "keys_for"):
        from . import load
        return getattr(load, name)
    if name in ("export", "load"):
        import importlib
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Build a PyG HeteroData from a snapshot written by neo4j_to_pyg.export.

    from neo4j_to_pyg import load_hetero, keys_for

    data = load_hetero("export/gene_go_2026_12", mmap=True)
    genes = keys_for("export/gene_go_2026_12", "Gene")   # index -> key
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _manifest(root: Path) -> dict[str, Any]:
    return json.loads((root / "manifest.json").read_text())


def _parquet(path: Path) -> Any:
    import pyarrow.parquet as pq
    return pq.read_table(path)


def keys_for(root: str | Path, label: str) -> np.ndarray:
    """Row index -> original database key, for mapping predictions back."""
    root = Path(root)
    table = _parquet(root / "nodes" / f"{label}.map.parquet")
    order = np.asarray(table.column("index"))
    keys = np.asarray(table.column("key"))
    out = np.empty_like(keys)
    out[order] = keys
    return out


def load_hetero(
    root: str | Path,
    mmap: bool = True,
    feature_key: str | None = None,
    edge_attrs: bool = False,
) -> Any:
    """Assemble a HeteroData.

    mmap          keep feature matrices on disk (recommended; see README)
    feature_key   which declared feature becomes `x`; default: the first one
    edge_attrs    also attach exported relationship properties as edge_attr
    """
    import torch
    from torch_geometric.data import HeteroData

    root = Path(root)
    man = _manifest(root)
    data = HeteroData()

    for label, stats in man["nodes"].items():
        data[label].num_nodes = stats["count"]
        feats = stats.get("features") or {}
        if not feats:
            continue
        name = feature_key if feature_key in feats else next(iter(feats))
        arr = np.load(
            root / "nodes" / f"{label}.{name}.npy",
            mmap_mode="r" if mmap else None,
        )
        # Trim padding if the node pass wrote fewer rows than it counted.
        arr = arr[: stats["count"]]
        data[label].x = torch.from_numpy(np.ascontiguousarray(arr))

    for slug, stats in man["edges"].items():
        rel_type = slug.split("__")[0]
        src, dst = stats["src"], stats["dst"]
        table = _parquet(root / "edges" / f"{slug}.parquet")
        si = torch.as_tensor(np.asarray(table.column("src_index")), dtype=torch.long)
        di = torch.as_tensor(np.asarray(table.column("dst_index")), dtype=torch.long)

        if stats.get("undirected"):
            # Stored once per relationship; materialised both ways here so the
            # Parquet stays a faithful record of what is in the database.
            si, di = torch.cat([si, di]), torch.cat([di, si])

        data[src, rel_type, dst].edge_index = torch.stack([si, di])

        if edge_attrs and stats.get("properties"):
            cols = []
            for p in stats["properties"]:
                col = np.asarray(table.column(p), dtype=np.float32)
                cols.append(np.nan_to_num(col))
            attr = torch.from_numpy(np.stack(cols, axis=1))
            if stats.get("undirected"):
                attr = torch.cat([attr, attr], dim=0)
            data[src, rel_type, dst].edge_attr = attr

    return data

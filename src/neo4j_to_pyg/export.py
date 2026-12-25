"""Export a Neo4j subgraph to Parquet + .npy for PyTorch Geometric.

Labels, relationship types and properties are declared in YAML at runtime;
nothing about the schema is hardcoded here.

Outputs, under <out_dir>/<snapshot name>/:
    manifest.json              provenance + counts + the config verbatim
    nodes/<Label>.parquet      one row per node, in index order
    nodes/<Label>.map.parquet  key -> index  (the file people lose)
    nodes/<Label>.<feat>.npy   float32 [num_nodes, dim], aligned to index
    edges/<TYPE>__<Src>__<Dst>.parquet   src_index, dst_index, properties

Indices are assigned in ascending key order, so re-running on an unchanged
database reproduces the same mapping.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

log = logging.getLogger("neo4j_export")

SCRIPT_VERSION = "0.1.0"
DEFAULT_BATCH = 50_000


# --------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------

@dataclass
class FeatureSpec:
    name: str
    dim: int
    property: str = ""        # defaults to `name`
    dtype: str = "float32"

    def __post_init__(self) -> None:
        self.property = self.property or self.name


@dataclass
class NodeSpec:
    label: str
    key: str
    properties: list[str] = field(default_factory=list)
    features: list[FeatureSpec] = field(default_factory=list)
    where: str = ""           # extra Cypher predicate on `n`


@dataclass
class EdgeSpec:
    type: str
    src: str
    dst: str
    properties: list[str] = field(default_factory=list)
    undirected: bool = False  # recorded in the manifest, applied at load time
    where: str = ""           # extra Cypher predicate on `r`

    @property
    def slug(self) -> str:
        return f"{self.type}__{self.src}__{self.dst}"


@dataclass
class Config:
    name: str
    out_dir: Path
    nodes: dict[str, NodeSpec]
    edges: list[EdgeSpec]
    batch_size: int = DEFAULT_BATCH
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text())
        snap = raw.get("snapshot") or {}
        if not snap.get("name"):
            raise ValueError("config: snapshot.name is required")

        nodes: dict[str, NodeSpec] = {}
        for label, spec in (raw.get("nodes") or {}).items():
            spec = spec or {}
            if not spec.get("key"):
                raise ValueError(f"config: nodes.{label}.key is required")
            nodes[label] = NodeSpec(
                label=label,
                key=spec["key"],
                properties=list(spec.get("properties") or []),
                features=[FeatureSpec(**f) for f in (spec.get("features") or [])],
                where=spec.get("where", ""),
            )
        if not nodes:
            raise ValueError("config: at least one node label is required")

        edges = [EdgeSpec(**e) for e in (raw.get("edges") or [])]
        for e in edges:
            for side in (e.src, e.dst):
                if side not in nodes:
                    raise ValueError(
                        f"config: edge {e.type} references undeclared label {side!r}"
                    )

        return cls(
            name=snap["name"],
            out_dir=Path(snap.get("out_dir", "./export")),
            nodes=nodes,
            edges=edges,
            batch_size=int(snap.get("batch_size", DEFAULT_BATCH)),
            raw=raw,
        )

    def fingerprint(self) -> str:
        blob = json.dumps(self.raw, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()


# --------------------------------------------------------------------------
# parquet sink (pyarrow is the only writer; kept behind one class so the
# orchestration above it can be exercised without pyarrow installed)
# --------------------------------------------------------------------------

class ParquetSink:
    """Append record batches to one Parquet file, schema fixed by the first."""

    def __init__(self, path: Path, compression: str = "zstd") -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        self._pa, self._pq = pa, pq
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None
        self._compression = compression
        self.rows = 0

    def write(self, columns: dict[str, list[Any]]) -> None:
        n = len(next(iter(columns.values()))) if columns else 0
        if n == 0:
            return
        table = self._pa.table(columns)
        if self._writer is None:
            self._writer = self._pq.ParquetWriter(
                self.path, table.schema, compression=self._compression
            )
        self._writer.write_table(table)
        self.rows += n

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()

    def __enter__(self) -> "ParquetSink":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


# --------------------------------------------------------------------------
# cypher
# --------------------------------------------------------------------------

def _q(ident: str) -> str:
    """Backtick-quote an identifier, escaping embedded backticks."""
    return "`" + ident.replace("`", "``") + "`"


def node_count_query(spec: NodeSpec) -> str:
    pred = f"n.{_q(spec.key)} IS NOT NULL"
    if spec.where:
        pred += f" AND ({spec.where})"
    return f"MATCH (n:{_q(spec.label)}) WHERE {pred} RETURN count(n) AS c"


def duplicate_key_query(spec: NodeSpec) -> str:
    """Count keys that occur more than once, and return one example.

    Keyset pagination advances with `key > $cursor`, so a duplicated key at a
    page boundary makes the exporter *skip* rows rather than repeat them --
    and every edge resolving through a skipped node is dropped too. Cheaper to
    ask directly than to infer it from a row-count mismatch.
    """
    pred = f"n.{_q(spec.key)} IS NOT NULL"
    if spec.where:
        pred += f" AND ({spec.where})"
    return (
        f"MATCH (n:{_q(spec.label)}) WHERE {pred} "
        f"WITH n.{_q(spec.key)} AS k, count(*) AS c WHERE c > 1 "
        f"RETURN count(k) AS dup_count, head(collect(k)) AS dup_example"
    )


def node_page_query(spec: NodeSpec, first: bool) -> str:
    preds = [f"n.{_q(spec.key)} IS NOT NULL"]
    if not first:
        preds.append(f"n.{_q(spec.key)} > $cursor")
    if spec.where:
        preds.append(f"({spec.where})")
    returns = [f"n.{_q(spec.key)} AS _key"]
    returns += [f"n.{_q(p)} AS {_q(p)}" for p in spec.properties]
    returns += [f"n.{_q(f.property)} AS {_q(f.name)}" for f in spec.features]
    return (
        f"MATCH (n:{_q(spec.label)}) WHERE {' AND '.join(preds)} "
        f"RETURN {', '.join(returns)} "
        f"ORDER BY n.{_q(spec.key)} LIMIT $batch"
    )


def edge_page_query(spec: EdgeSpec, src_key: str, dst_key: str, first: bool) -> str:
    """Compound keyset pagination on (source key, relationship elementId).

    Paginating on the source key alone silently truncates any node whose
    degree exceeds the batch size, which in a PPI graph means the hubs.
    """
    preds = [
        f"a.{_q(src_key)} IS NOT NULL",
        f"b.{_q(dst_key)} IS NOT NULL",
    ]
    if not first:
        preds.append(
            f"(a.{_q(src_key)} > $cursor "
            f"OR (a.{_q(src_key)} = $cursor AND elementId(r) > $cursor_rel))"
        )
    if spec.where:
        preds.append(f"({spec.where})")
    returns = [
        f"a.{_q(src_key)} AS _src",
        f"b.{_q(dst_key)} AS _dst",
        "elementId(r) AS _rid",
    ]
    returns += [f"r.{_q(p)} AS {_q(p)}" for p in spec.properties]
    return (
        f"MATCH (a:{_q(spec.src)})-[r:{_q(spec.type)}]->(b:{_q(spec.dst)}) "
        f"WHERE {' AND '.join(preds)} "
        f"RETURN {', '.join(returns)} "
        f"ORDER BY a.{_q(src_key)}, elementId(r) LIMIT $batch"
    )


def paginate(session: Any, query_fn: Any, batch: int) -> Iterator[list[dict]]:
    """Yield pages until one comes back short. query_fn(first) -> cypher."""
    cursor: Any = None
    cursor_rel: Any = None
    first = True
    while True:
        params = {"batch": batch}
        if not first:
            params["cursor"] = cursor
            params["cursor_rel"] = cursor_rel
        rows = [dict(r) for r in session.run(query_fn(first), **params)]
        if not rows:
            return
        yield rows
        if len(rows) < batch:
            return
        cursor = rows[-1].get("_src", rows[-1].get("_key"))
        cursor_rel = rows[-1].get("_rid")
        first = False


# --------------------------------------------------------------------------
# key -> index
# --------------------------------------------------------------------------

class KeyIndex:
    """Lookup from business key to row index.

    Keys arrive in ascending order from the node pass, so they are stored as a
    sorted array and resolved with searchsorted: vectorised, and far lighter
    than a Python dict at tens of millions of nodes.
    """

    def __init__(self, keys: list[Any]) -> None:
        self._keys = np.asarray(keys)
        self.size = len(keys)

    def lookup(self, keys: list[Any]) -> np.ndarray:
        """-> int64 array of indices, -1 where the key is unknown."""
        if not keys:
            return np.empty(0, dtype=np.int64)
        probe = np.asarray(keys, dtype=self._keys.dtype)
        pos = np.searchsorted(self._keys, probe)
        pos_clipped = np.clip(pos, 0, max(self.size - 1, 0))
        hit = (pos < self.size) & (self._keys[pos_clipped] == probe)
        return np.where(hit, pos, -1).astype(np.int64)


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------

def export_nodes(
    session: Any,
    spec: NodeSpec,
    out: Path,
    batch: int,
    sink_cls: Any = ParquetSink,
    check_keys: bool = True,
    strict_count: bool = True,
) -> tuple[KeyIndex, dict[str, Any]]:
    if check_keys:
        rec = session.run(duplicate_key_query(spec)).single()
        if rec and rec["dup_count"]:
            raise ValueError(
                f"{spec.label}: {rec['dup_count']} duplicate value(s) in key "
                f"{spec.key!r}, e.g. {rec['dup_example']!r}. Deduplicate or "
                f"choose a unique key property; pass check_keys=False to skip "
                f"this probe."
            )

    total = session.run(node_count_query(spec)).single()["c"]
    log.info("%s: %d nodes", spec.label, total)

    mmaps: dict[str, Any] = {}
    for f in spec.features:
        path = out / "nodes" / f"{spec.label}.{f.name}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        mmaps[f.name] = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.dtype(f.dtype), shape=(total, f.dim)
        )

    keys: list[Any] = []
    missing_features = {f.name: 0 for f in spec.features}
    props = sink_cls(out / "nodes" / f"{spec.label}.parquet")
    kmap = sink_cls(out / "nodes" / f"{spec.label}.map.parquet")

    try:
        for page in paginate(session, lambda first: node_page_query(spec, first), batch):
            page_keys = [r["_key"] for r in page]

            # ORDER BY guarantees ascending keys; a repeat means a duplicate
            # key, which would corrupt every edge that resolves through it.
            if keys and page_keys[0] <= keys[-1]:
                raise ValueError(
                    f"{spec.label}: key {page_keys[0]!r} is not strictly increasing "
                    f"-- duplicate values in {spec.key!r}?"
                )
            for a, b in zip(page_keys, page_keys[1:]):
                if b <= a:
                    raise ValueError(
                        f"{spec.label}: duplicate or unsorted key {b!r} in {spec.key!r}"
                    )

            start = len(keys)
            if start + len(page) > total:
                raise ValueError(
                    f"{spec.label}: more rows than the count query reported "
                    f"({start + len(page)} > {total}); is the database being written to?"
                )

            for f in spec.features:
                block = np.zeros((len(page), f.dim), dtype=np.dtype(f.dtype))
                for i, row in enumerate(page):
                    vec = row.get(f.name)
                    if vec is None:
                        missing_features[f.name] += 1
                        continue
                    if len(vec) != f.dim:
                        raise ValueError(
                            f"{spec.label}.{f.name}: node {row['_key']!r} has "
                            f"{len(vec)} values, config declares dim {f.dim}"
                        )
                    block[i] = vec
                mmaps[f.name][start:start + len(page)] = block

            if spec.properties:
                props.write(
                    {"_index": list(range(start, start + len(page))),
                     **{p: [r.get(p) for r in page] for p in spec.properties}}
                )
            kmap.write({"key": page_keys,
                        "index": list(range(start, start + len(page)))})
            keys.extend(page_keys)
    finally:
        props.close()
        kmap.close()
        for m in mmaps.values():
            m.flush()

    if len(keys) != total:
        msg = (
            f"{spec.label}: exported {len(keys)} rows but counted {total}. "
            f"Likely duplicate values in key {spec.key!r} (pagination skips "
            f"them), or the database was written to during the export."
        )
        if strict_count:
            raise ValueError(msg)
        log.warning("%s -- feature rows past the end stay zero", msg)

    stats = {
        "count": len(keys),
        "counted": total,
        "key": spec.key,
        "properties": spec.properties,
        "features": {f.name: {"dim": f.dim, "dtype": f.dtype,
                              "missing": missing_features[f.name]}
                     for f in spec.features},
    }
    return KeyIndex(keys), stats


def export_edges(
    session: Any,
    spec: EdgeSpec,
    nodes: dict[str, NodeSpec],
    index: dict[str, KeyIndex],
    out: Path,
    batch: int,
    sink_cls: Any = ParquetSink,
) -> dict[str, Any]:
    src_key = nodes[spec.src].key
    dst_key = nodes[spec.dst].key
    kept = dropped = 0

    sink = sink_cls(out / "edges" / f"{spec.slug}.parquet")
    try:
        qf = lambda first: edge_page_query(spec, src_key, dst_key, first)
        for page in paginate(session, qf, batch):
            si = index[spec.src].lookup([r["_src"] for r in page])
            di = index[spec.dst].lookup([r["_dst"] for r in page])
            keep = (si >= 0) & (di >= 0)
            dropped += int((~keep).sum())
            if not keep.any():
                continue
            rows = [r for r, k in zip(page, keep) if k]
            sink.write(
                {"src_index": si[keep].tolist(),
                 "dst_index": di[keep].tolist(),
                 **{p: [r.get(p) for r in rows] for p in spec.properties}}
            )
            kept += len(rows)
    finally:
        sink.close()

    if dropped:
        # An endpoint that passed the label match but is absent from the node
        # export -- usually a node whose key property is null, or excluded by
        # a node-level `where`. Silent data loss if nobody looks.
        log.warning("%s: dropped %d edges with unresolvable endpoints",
                    spec.slug, dropped)

    return {"count": kept, "dropped": dropped, "src": spec.src, "dst": spec.dst,
            "undirected": spec.undirected, "properties": spec.properties}


def server_version(session: Any) -> str:
    try:
        rec = session.run(
            "CALL dbms.components() YIELD name, versions, edition "
            "RETURN name, versions, edition"
        ).single()
        return f"{rec['name']} {rec['versions'][0]} ({rec['edition']})"
    except Exception as exc:  # privileges, Aura, a stubbed session in tests
        log.debug("version query failed: %s", exc)
        return "unknown"


def run_export(
    session: Any,
    cfg: Config,
    sink_cls: Any = ParquetSink,
    check_keys: bool = True,
) -> Path:
    out = cfg.out_dir / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)

    index: dict[str, KeyIndex] = {}
    node_stats: dict[str, Any] = {}
    for label, spec in cfg.nodes.items():
        index[label], node_stats[label] = export_nodes(
            session, spec, out, cfg.batch_size, sink_cls, check_keys=check_keys
        )

    edge_stats: dict[str, Any] = {}
    for spec in cfg.edges:
        edge_stats[spec.slug] = export_edges(
            session, spec, cfg.nodes, index, out, cfg.batch_size, sink_cls
        )

    manifest = {
        "snapshot": cfg.name,
        "exported_at": started.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "script_version": SCRIPT_VERSION,
        "config_sha256": cfg.fingerprint(),
        "neo4j": server_version(session),
        "key_uniqueness_checked": check_keys,
        "nodes": node_stats,
        "edges": edge_stats,
        "config": cfg.raw,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log.info("wrote %s", out / "manifest.json")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="schema YAML")
    ap.add_argument("--uri", default="bolt://localhost:7687")
    ap.add_argument("--user", default="neo4j")
    ap.add_argument("--database", default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--no-key-check", action="store_true",
                    help="skip the duplicate-key probe (one extra scan per label)")
    ap.add_argument("--print-queries", action="store_true",
                    help="print the Cypher that would run, then exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = Config.load(args.config)
    if args.batch_size:
        cfg.batch_size = args.batch_size

    if args.print_queries:
        for label, spec in cfg.nodes.items():
            print(f"--- {label} (duplicate probe)\n{duplicate_key_query(spec)}")
            print(f"--- {label} (count)\n{node_count_query(spec)}")
            print(f"--- {label} (page)\n{node_page_query(spec, first=False)}\n")
        for spec in cfg.edges:
            print(f"--- {spec.slug}\n"
                  f"{edge_page_query(spec, cfg.nodes[spec.src].key, cfg.nodes[spec.dst].key, first=False)}\n")
        return 0

    import os
    from neo4j import GraphDatabase

    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        print("set NEO4J_PASSWORD in the environment", file=sys.stderr)
        return 2

    driver = GraphDatabase.driver(args.uri, auth=(args.user, password))
    try:
        driver.verify_connectivity()
        with driver.session(database=args.database) as session:
            out = run_export(session, cfg, check_keys=not args.no_key_check)
    finally:
        driver.close()
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

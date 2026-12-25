"""The exporter end to end, without a database.

FakeSession answers exactly the queries the exporter builds (it calls the same
query builders to recognise them) with keyset-pagination semantics, so a small
batch size exercises multi-page exports, a hub with more edges than a page,
duplicate keys and unresolvable endpoints. The snapshot is then read back with
neo4j_to_pyg.load.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neo4j_to_pyg import export as ex  # noqa: E402
from neo4j_to_pyg import load as pyg_load  # noqa: E402

CONFIG = """
snapshot:
  name: people
  batch_size: 2
nodes:
  Person:
    key: email
    properties: [name]
    features:
      - { name: emb, dim: 3 }
  City:
    key: name
edges:
  - { type: KNOWS, src: Person, dst: Person, properties: [since], undirected: true }
  - { type: LIVES_IN, src: Person, dst: City }
"""


class Result(list):
    def single(self):
        return self[0] if self else None


class FakeSession:
    """An in-memory graph that speaks the exporter's Cypher, and nothing else."""

    def __init__(self, cfg: ex.Config, nodes: dict, edges: dict):
        self.cfg, self.nodes, self.edges = cfg, nodes, edges
        self.queries: list[str] = []

    def run(self, query: str, **params):
        self.queries.append(query)
        for label, spec in self.cfg.nodes.items():
            rows = [n for n in self.nodes[label] if n.get(spec.key) is not None]
            if query == ex.duplicate_key_query(spec):
                keys = [n[spec.key] for n in rows]
                dups = sorted({k for k in keys if keys.count(k) > 1})
                return Result([{"dup_count": len(dups), "dup_example": dups[0] if dups else None}])
            if query == ex.node_count_query(spec):
                return Result([{"c": len(rows)}])
            for first in (True, False):
                if query == ex.node_page_query(spec, first):
                    rows = sorted(rows, key=lambda n: n[spec.key])
                    if not first:
                        rows = [n for n in rows if n[spec.key] > params["cursor"]]
                    out = [{"_key": n[spec.key],
                            **{p: n.get(p) for p in spec.properties},
                            **{f.name: n.get(f.property) for f in spec.features}}
                           for n in rows[: params["batch"]]]
                    return Result(out)
        for spec in self.cfg.edges:
            sk, dk = self.cfg.nodes[spec.src].key, self.cfg.nodes[spec.dst].key
            for first in (True, False):
                if query == ex.edge_page_query(spec, sk, dk, first):
                    rows = sorted(self.edges[spec.type], key=lambda e: (e["src"], e["rid"]))
                    if not first:
                        c, cr = params["cursor"], params["cursor_rel"]
                        rows = [e for e in rows if e["src"] > c or (e["src"] == c and e["rid"] > cr)]
                    return Result([{"_src": e["src"], "_dst": e["dst"], "_rid": e["rid"],
                                    **{p: e.get(p) for p in spec.properties}}
                                   for e in rows[: params["batch"]]])
        if query.startswith("CALL dbms.components"):
            raise RuntimeError("not available")
        raise AssertionError(f"unexpected query: {query}")


def people():
    nodes = {
        "Person": [
            {"email": f"{n}@x", "name": n.title(), "emb": [i, i + 0.5, -i]}
            for i, n in enumerate(["ada", "bob", "cy", "dee", "eve"])
        ] + [{"email": None, "name": "no key"}],
        "City": [{"name": "Oslo"}, {"name": "Bergen"}],
    }
    knows = [("ada@x", f"{n}@x") for n in ["bob", "cy", "dee", "eve"]]  # ada: a hub
    knows += [("bob@x", "cy@x"), ("eve@x", "ghost@x")]                 # ghost: unresolvable
    edges = {
        "KNOWS": [{"src": a, "dst": b, "rid": f"5:r{i:02d}", "since": 2000 + i}
                  for i, (a, b) in enumerate(knows)],
        "LIVES_IN": [{"src": "ada@x", "dst": "Oslo", "rid": "5:l1"},
                     {"src": "bob@x", "dst": "Bergen", "rid": "5:l2"}],
    }
    return nodes, edges


@pytest.fixture
def cfg(tmp_path):
    path = tmp_path / "schema.yaml"
    path.write_text(CONFIG)
    cfg = ex.Config.load(path)
    cfg.out_dir = tmp_path / "export"
    return cfg


def test_export_and_read_back(cfg):
    nodes, edges = people()
    out = ex.run_export(FakeSession(cfg, nodes, edges), cfg)

    man = json.loads((out / "manifest.json").read_text())
    assert man["nodes"]["Person"]["count"] == 5          # the null-key node is skipped
    assert man["nodes"]["City"]["count"] == 2
    assert man["edges"]["KNOWS__Person__Person"] == {
        "count": 5, "dropped": 1, "src": "Person", "dst": "Person",
        "undirected": True, "properties": ["since"]}
    assert man["edges"]["LIVES_IN__Person__City"]["count"] == 2
    assert man["neo4j"] == "unknown"

    # Indices follow ascending key order, and keys_for maps them back.
    keys = pyg_load.keys_for(out, "Person")
    assert list(keys) == ["ada@x", "bob@x", "cy@x", "dee@x", "eve@x"]
    assert list(pyg_load.keys_for(out, "City")) == ["Bergen", "Oslo"]

    # Every one of the hub's four edges survives a batch size of 2.
    import pyarrow.parquet as pq
    knows = pq.read_table(out / "edges" / "KNOWS__Person__Person.parquet").to_pydict()
    assert sum(1 for s in knows["src_index"] if s == 0) == 4
    assert sorted(zip(knows["src_index"], knows["dst_index"]))[:2] == [(0, 1), (0, 2)]
    assert sorted(knows["since"]) == [2000, 2001, 2002, 2003, 2004]

    emb = np.load(out / "nodes" / "Person.emb.npy")
    assert emb.shape == (5, 3) and emb.dtype == np.float32
    assert emb[1].tolist() == [1.0, 1.5, -1.0]           # bob, row 1


def test_duplicate_keys_are_refused(cfg):
    nodes, edges = people()
    nodes["City"].append({"name": "Oslo"})
    with pytest.raises(ValueError, match="duplicate value"):
        ex.run_export(FakeSession(cfg, nodes, edges), cfg)


def test_feature_dimension_is_checked(cfg):
    nodes, edges = people()
    nodes["Person"][2]["emb"] = [1.0, 2.0]
    with pytest.raises(ValueError, match="config declares dim 3"):
        ex.run_export(FakeSession(cfg, nodes, edges), cfg)


@pytest.mark.parametrize("bad, message", [
    ("snapshot: {}\nnodes: {A: {key: k}}", "snapshot.name"),
    ("snapshot: {name: s}\nnodes: {A: {}}", "nodes.A.key"),
    ("snapshot: {name: s}\nnodes: {}", "at least one node label"),
    ("snapshot: {name: s}\nnodes: {A: {key: k}}\nedges: [{type: R, src: A, dst: B}]", "undeclared label 'B'"),
])
def test_config_errors_name_the_problem(tmp_path, bad, message):
    path = tmp_path / "bad.yaml"
    path.write_text(bad)
    with pytest.raises(ValueError, match=message):
        ex.Config.load(path)


def test_identifiers_are_quoted():
    spec = ex.NodeSpec(label="Odd`Label", key="my key")
    q = ex.node_page_query(spec, first=True)
    assert "`Odd``Label`" in q and "`my key`" in q


def test_print_queries_needs_no_database(cfg, tmp_path, capsys):
    path = tmp_path / "schema.yaml"
    path.write_text(CONFIG)
    assert ex.main(["--config", str(path), "--print-queries"]) == 0
    assert "MATCH (n:`Person`)" in capsys.readouterr().out


def test_load_hetero(cfg):
    pytest.importorskip("torch_geometric")
    nodes, edges = people()
    out = ex.run_export(FakeSession(cfg, nodes, edges), cfg)
    data = pyg_load.load_hetero(out)
    assert data["Person"].num_nodes == 5
    assert tuple(data["Person"].x.shape) == (5, 3)

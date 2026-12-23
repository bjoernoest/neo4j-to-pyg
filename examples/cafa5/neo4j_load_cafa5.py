"""Load the CAFA5 data VantageGO uses into Neo4j, and emit the matching
export config so the round trip works.

Reads what ``cafa5.data`` and ``cafa5.string_net`` produce:

    data_cafa5/processed/proteins.parquet      accession, taxon, is_train, is_target
    data_cafa5/processed/labels_<ASPECT>.npz   scipy CSR, proteins x terms, PROPAGATED
    data_cafa5/processed/terms_<ASPECT>.tsv    one GO id per line, column order of the npz
    <obo>                                      go-basic.obo
    data_cafa5/raw/string/v11.5/               <taxon>.protein.links.detailed.v11.5.txt.gz
                                               <taxon>.protein.aliases.v11.5.txt.gz

Two modes:

    --mode csv   (default) write import-ready CSVs plus the Cypher to load them.
                 The only sane option at full scale: the propagated BPO matrix
                 alone has tens of millions of non-zeros, and no driver loop
                 will finish.
    --mode bolt  batched UNWIND through the driver. For a subset you want to
                 query straight away.

    python examples/cafa5/neo4j_load_cafa5.py --processed data_cafa5/processed \
        --obo data_cafa5/raw/eval/full_evaluation/go-basic.obo \
        --string-dir data_cafa5/raw/string/v11.5 \
        --aspect BPO --out neo4j_import/

The annotation edges are PROPAGATED, as the matrix is: a protein annotated to a
term is also annotated to its ancestors. That is what the model trains on, so
it is what the graph should hold -- but it means the count is far larger than
the number of curated annotations, and `propagated: true` is set on every edge
so a query can tell.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import logging
import sys
from pathlib import Path
from typing import Iterable, Iterator

log = logging.getLogger("neo4j_load_cafa5")

ASPECTS = ("BPO", "MFO", "CCO")
ASPECT_NAMESPACE = {
    "BPO": "biological_process",
    "MFO": "molecular_function",
    "CCO": "cellular_component",
}

#: STRING detailed links columns after protein1/protein2.
STRING_CHANNELS = (
    "neighborhood", "fusion", "cooccurence", "coexpression",
    "experimental", "database", "textmining",
)


# ---------------------------------------------------------------------------
# GO
# ---------------------------------------------------------------------------

def parse_obo(path: Path, rels: tuple[str, ...] = ("is_a", "part_of")) -> tuple[dict, list]:
    """-> ({go_id: {name, namespace, obsolete, alt_ids}}, [(child, rel, parent)]).

    Only a flat read: enough for nodes and hierarchy edges, not a reasoner.
    """
    terms: dict[str, dict] = {}
    edges: list[tuple[str, str, str]] = []
    current: dict | None = None

    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line == "[Term]":
                current = {"id": "", "name": "", "namespace": "",
                           "obsolete": False, "alt_ids": []}
                continue
            if line.startswith("["):          # [Typedef] and friends
                current = None
                continue
            if current is None or not line:
                continue

            key, _, value = line.partition(": ")
            if key == "id":
                current["id"] = value
                terms[value] = current
            elif key == "name":
                current["name"] = value
            elif key == "namespace":
                current["namespace"] = value
            elif key == "alt_id":
                current["alt_ids"].append(value)
            elif key == "is_obsolete" and value == "true":
                current["obsolete"] = True
            elif key == "is_a" and "is_a" in rels:
                parent = value.split("!")[0].strip()
                if current["id"]:
                    edges.append((current["id"], "IS_A", parent))
            elif key == "relationship":
                bits = value.split()
                if len(bits) >= 2 and bits[0] in rels:
                    edges.append((current["id"], bits[0].upper(), bits[1]))

    return terms, edges


# ---------------------------------------------------------------------------
# STRING
# ---------------------------------------------------------------------------

def read_aliases(path: Path, keep: set[str] | None = None) -> dict[str, str]:
    """STRING id -> UniProt accession, from a STRING aliases file."""
    out: dict[str, str] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            bits = line.rstrip("\n").split("\t")
            if len(bits) < 3:
                continue
            string_id, alias, source = bits[0], bits[1], bits[2]
            if "UniProt" not in source:
                continue
            if keep is not None and alias not in keep:
                continue
            out.setdefault(string_id, alias)
    return out


def string_edges(
    links_path: Path, aliases: dict[str, str], min_score: int
) -> Iterator[tuple[str, str, int, dict]]:
    """(accession_a, accession_b, combined_score, per-channel scores).

    Only edges whose BOTH endpoints map to a CAFA accession are emitted; the
    count of dropped ones is the caller's to report.
    """
    opener = gzip.open if links_path.suffix == ".gz" else open
    with opener(links_path, "rt", encoding="utf-8", errors="replace") as handle:
        header = handle.readline().split()
        try:
            combined = header.index("combined_score")
        except ValueError:
            combined = len(header) - 1
        channel_at = {c: header.index(c) for c in STRING_CHANNELS if c in header}

        for line in handle:
            bits = line.split()
            if len(bits) <= combined:
                continue
            a = aliases.get(bits[0])
            b = aliases.get(bits[1])
            if not a or not b or a == b:
                continue
            score = int(bits[combined])
            if score < min_score:
                continue
            # Undirected: emit once, in a stable order.
            if a > b:
                a, b = b, a
            yield a, b, score, {c: int(bits[i]) for c, i in channel_at.items()}


# ---------------------------------------------------------------------------
# CSV writing
# ---------------------------------------------------------------------------

class CsvOut:
    def __init__(self, path: Path, header: list[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.handle = open(path, "w", newline="")
        self.writer = csv.writer(self.handle)
        self.writer.writerow(header)
        self.rows = 0

    def write(self, row: Iterable) -> None:
        self.writer.writerow(list(row))
        self.rows += 1

    def close(self) -> None:
        self.handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


LOAD_CYPHER = """// Generated by neo4j_load_cafa5.py. Copy the CSVs into the database's
// import/ directory, then run this file with cypher-shell.
//
//   cypher-shell -u neo4j -p "$NEO4J_PASSWORD" -f load.cypher
//
// Constraints first: the MERGEs below are unusably slow without them.

CREATE CONSTRAINT protein_accession IF NOT EXISTS
  FOR (p:Protein) REQUIRE p.accession IS UNIQUE;
CREATE CONSTRAINT term_go_id IF NOT EXISTS
  FOR (t:Term) REQUIRE t.go_id IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///proteins.csv' AS row
CALL (row) {
  MERGE (p:Protein {accession: row.accession})
  SET p.taxon = toInteger(row.taxon),
      p.is_train = row.is_train = 'true',
      p.is_target = row.is_target = 'true'
} IN TRANSACTIONS OF 10000 ROWS;

LOAD CSV WITH HEADERS FROM 'file:///terms.csv' AS row
CALL (row) {
  MERGE (t:Term {go_id: row.go_id})
  SET t.name = row.name, t.namespace = row.namespace,
      t.aspect = row.aspect, t.obsolete = row.obsolete = 'true'
} IN TRANSACTIONS OF 10000 ROWS;

LOAD CSV WITH HEADERS FROM 'file:///term_edges.csv' AS row
CALL (row) {
  MATCH (c:Term {go_id: row.child})
  MATCH (p:Term {go_id: row.parent})
  MERGE (c)-[:IS_A]->(p)
} IN TRANSACTIONS OF 10000 ROWS;

// Propagated: a protein annotated to a term is annotated to its ancestors too.
LOAD CSV WITH HEADERS FROM 'file:///annotations.csv' AS row
CALL (row) {
  MATCH (p:Protein {accession: row.accession})
  MATCH (t:Term {go_id: row.go_id})
  MERGE (p)-[a:ANNOTATED_TO]->(t)
  SET a.aspect = row.aspect, a.propagated = true
} IN TRANSACTIONS OF 10000 ROWS;

LOAD CSV WITH HEADERS FROM 'file:///string_edges.csv' AS row
CALL (row) {
  MATCH (a:Protein {accession: row.accession_a})
  MATCH (b:Protein {accession: row.accession_b})
  MERGE (a)-[r:STRING]->(b)
  SET r.combined_score = toInteger(row.combined_score),
      r.experimental = toInteger(row.experimental),
      r.database = toInteger(row.database),
      r.coexpression = toInteger(row.coexpression),
      r.textmining = toInteger(row.textmining),
      r.neighborhood = toInteger(row.neighborhood),
      r.fusion = toInteger(row.fusion),
      r.cooccurence = toInteger(row.cooccurence)
} IN TRANSACTIONS OF 10000 ROWS;
"""


def export_config(aspect: str, min_string_score: int) -> str:
    """The neo4j_export.py schema that reads this graph back out."""
    return f"""# Generated by neo4j_load_cafa5.py -- reads back what it loaded.
snapshot:
  name: cafa5_{aspect.lower()}
  out_dir: ./export
  batch_size: 50000

nodes:
  Protein:
    key: accession
    properties: [taxon, is_train, is_target]
  Term:
    key: go_id
    properties: [name, namespace, aspect]
    where: "n.aspect = '{aspect}'"

edges:
  - type: STRING
    src: Protein
    dst: Protein
    undirected: true
    properties: [combined_score, experimental, database, coexpression, textmining]
    where: "r.combined_score >= {min_string_score}"

  - type: ANNOTATED_TO
    src: Protein
    dst: Term
    properties: [aspect, propagated]

  - type: IS_A
    src: Term
    dst: Term
    properties: []
"""


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--processed", required=True, type=Path,
                    help="data_cafa5/processed")
    ap.add_argument("--obo", required=True, type=Path)
    ap.add_argument("--string-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("neo4j_import"))
    ap.add_argument("--aspect", default="BPO", choices=[*ASPECTS, "all"])
    ap.add_argument("--min-string-score", type=int, default=400,
                    help="STRING combined score cutoff (the model uses 400)")
    ap.add_argument("--max-annotations", type=int, default=0,
                    help="stop after this many annotation rows; 0 means all")
    ap.add_argument("--mode", default="csv", choices=["csv", "bolt"])
    ap.add_argument("--uri", default="bolt://localhost:7687")
    ap.add_argument("--user", default="neo4j")
    ap.add_argument("--database", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s %(message)s")
    aspects = list(ASPECTS) if args.aspect == "all" else [args.aspect]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import pandas as pd
    import scipy.sparse as sp

    # --- proteins ---------------------------------------------------------
    proteins = pd.read_parquet(args.processed / "proteins.parquet")
    log.info("proteins: %d", len(proteins))
    with CsvOut(out / "proteins.csv",
                ["accession", "taxon", "is_train", "is_target"]) as sink:
        for row in proteins.itertuples(index=False):
            sink.write([row.accession, int(row.taxon),
                        str(bool(row.is_train)).lower(),
                        str(bool(row.is_target)).lower()])
    accessions = list(proteins.accession)
    keep = set(accessions)

    # --- terms and hierarchy ----------------------------------------------
    go_terms, go_edges = parse_obo(args.obo)
    log.info("obo: %d terms, %d hierarchy edges", len(go_terms), len(go_edges))

    aspect_terms: dict[str, list[str]] = {}
    for aspect in aspects:
        path = args.processed / f"terms_{aspect}.tsv"
        aspect_terms[aspect] = [
            line.strip() for line in path.read_text().splitlines() if line.strip()
        ]
        log.info("%s: %d terms", aspect, len(aspect_terms[aspect]))

    wanted_terms = {t for terms in aspect_terms.values() for t in terms}
    aspect_of = {t: a for a, terms in aspect_terms.items() for t in terms}
    with CsvOut(out / "terms.csv",
                ["go_id", "name", "namespace", "aspect", "obsolete"]) as sink:
        for go_id in sorted(wanted_terms):
            entry = go_terms.get(go_id, {})
            sink.write([
                go_id, entry.get("name", ""),
                entry.get("namespace", ASPECT_NAMESPACE.get(aspect_of[go_id], "")),
                aspect_of[go_id], str(bool(entry.get("obsolete"))).lower(),
            ])

    with CsvOut(out / "term_edges.csv", ["child", "relation", "parent"]) as sink:
        kept = 0
        for child, relation, parent in go_edges:
            # Only edges inside the scored vocabulary: an edge to a term the
            # graph does not hold would fail its MATCH and load nothing.
            if child in wanted_terms and parent in wanted_terms:
                sink.write([child, relation, parent])
                kept += 1
    log.info("hierarchy edges kept: %d of %d", kept, len(go_edges))

    # --- annotations -------------------------------------------------------
    total_annotations = 0
    with CsvOut(out / "annotations.csv",
                ["accession", "go_id", "aspect"]) as sink:
        for aspect in aspects:
            npz = args.processed / f"labels_{aspect}.npz"
            if not npz.exists():
                log.warning("%s missing; skipping %s annotations", npz, aspect)
                continue
            y = sp.load_npz(npz).tocoo()
            terms = aspect_terms[aspect]
            log.info("%s annotations: %d non-zeros (propagated)", aspect, y.nnz)
            for row, col in zip(y.row, y.col):
                if args.max_annotations and total_annotations >= args.max_annotations:
                    log.warning("stopping at --max-annotations %d; the graph is "
                                "a SUBSET and must not be used for counts",
                                args.max_annotations)
                    break
                sink.write([accessions[row], terms[col], aspect])
                total_annotations += 1
    log.info("annotation rows written: %d", total_annotations)

    # --- STRING -------------------------------------------------------------
    string_rows = 0
    if args.string_dir and args.string_dir.exists():
        links = sorted(args.string_dir.glob("*.protein.links.detailed.*.txt.gz"))
        log.info("string: %d taxon link files", len(links))
        with CsvOut(out / "string_edges.csv",
                    ["accession_a", "accession_b", "combined_score",
                     *STRING_CHANNELS]) as sink:
            for links_path in links:
                taxon = links_path.name.split(".")[0]
                alias_path = next(
                    args.string_dir.glob(f"{taxon}.protein.aliases.*.txt.gz"), None
                )
                if alias_path is None:
                    log.warning("no aliases for taxon %s; its edges cannot be "
                                "mapped to accessions and are skipped", taxon)
                    continue
                aliases = read_aliases(alias_path, keep)
                for a, b, score, channels in string_edges(
                    links_path, aliases, args.min_string_score
                ):
                    sink.write([a, b, score,
                                *[channels.get(c, 0) for c in STRING_CHANNELS]])
                    string_rows += 1
        log.info("string edges written: %d", string_rows)
    else:
        log.warning("no --string-dir: the graph will have no interaction edges, "
                    "which is most of what the model uses")

    # --- the loader and the matching exporter config -------------------------
    (out / "load.cypher").write_text(LOAD_CYPHER)
    (out / "export_schema.yaml").write_text(
        export_config(aspects[0], args.min_string_score)
    )
    manifest = {
        "aspects": aspects,
        "proteins": len(proteins),
        "terms": len(wanted_terms),
        "hierarchy_edges": kept,
        "annotation_rows": total_annotations,
        "annotations_truncated": bool(args.max_annotations
                                      and total_annotations >= args.max_annotations),
        "string_edges": string_rows,
        "min_string_score": args.min_string_score,
        "propagated": True,
        "obo": str(args.obo),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))

    if args.mode == "bolt":
        return load_over_bolt(out, args)

    print(json.dumps(manifest, indent=2))
    print(f"\nCSVs in {out}. Copy them into the database's import/ directory, then:")
    print(f"  cypher-shell -u {args.user} -p \"$NEO4J_PASSWORD\" -f {out}/load.cypher")
    print(f"Read it back out with:")
    print(f"  neo4j-export --config {out}/export_schema.yaml")
    return 0


def load_over_bolt(out: Path, args) -> int:
    """Batched UNWIND for a subset. Not for the full propagated matrix."""
    import os

    from neo4j import GraphDatabase

    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        print("set NEO4J_PASSWORD in the environment", file=sys.stderr)
        return 2

    batches = [
        ("proteins.csv",
         "UNWIND $rows AS row MERGE (p:Protein {accession: row.accession}) "
         "SET p.taxon = toInteger(row.taxon), "
         "    p.is_train = row.is_train = 'true', "
         "    p.is_target = row.is_target = 'true'"),
        ("terms.csv",
         "UNWIND $rows AS row MERGE (t:Term {go_id: row.go_id}) "
         "SET t.name = row.name, t.namespace = row.namespace, t.aspect = row.aspect"),
        ("term_edges.csv",
         "UNWIND $rows AS row MATCH (c:Term {go_id: row.child}) "
         "MATCH (p:Term {go_id: row.parent}) MERGE (c)-[:IS_A]->(p)"),
        ("string_edges.csv",
         "UNWIND $rows AS row MATCH (a:Protein {accession: row.accession_a}) "
         "MATCH (b:Protein {accession: row.accession_b}) "
         "MERGE (a)-[r:STRING]->(b) "
         "SET r.combined_score = toInteger(row.combined_score)"),
        ("annotations.csv",
         "UNWIND $rows AS row MATCH (p:Protein {accession: row.accession}) "
         "MATCH (t:Term {go_id: row.go_id}) MERGE (p)-[a:ANNOTATED_TO]->(t) "
         "SET a.aspect = row.aspect, a.propagated = true"),
    ]

    driver = GraphDatabase.driver(args.uri, auth=(args.user, password))
    written = {}
    try:
        driver.verify_connectivity()
        with driver.session(database=args.database) as session:
            for statement in (
                "CREATE CONSTRAINT protein_accession IF NOT EXISTS "
                "FOR (p:Protein) REQUIRE p.accession IS UNIQUE",
                "CREATE CONSTRAINT term_go_id IF NOT EXISTS "
                "FOR (t:Term) REQUIRE t.go_id IS UNIQUE",
            ):
                session.run(statement)

            for name, cypher in batches:
                path = out / name
                if not path.exists():
                    continue
                count = 0
                with open(path, newline="") as handle:
                    rows = []
                    for row in csv.DictReader(handle):
                        rows.append(row)
                        if len(rows) >= 10000:
                            session.run(cypher, rows=rows)
                            count += len(rows)
                            rows = []
                            log.info("%s: %d", name, count)
                    if rows:
                        session.run(cypher, rows=rows)
                        count += len(rows)
                written[name] = count
                log.info("%s: %d rows", name, count)
    finally:
        driver.close()

    print(json.dumps(written, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

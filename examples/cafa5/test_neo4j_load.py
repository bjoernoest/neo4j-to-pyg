"""Tests for the CAFA5 -> Neo4j loader: OBO parsing, STRING mapping, CSV
shaping and the generated export config. No database, no real data."""
import csv
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "neo4j_load_cafa5", ROOT / "neo4j_load_cafa5.py"
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  {detail}" if not cond and detail else ""))
    if not cond:
        FAILURES.append(name)


tmp = Path(tempfile.mkdtemp())

# --- OBO --------------------------------------------------------------------

obo = tmp / "go.obo"
obo.write_text("""format-version: 1.2

[Term]
id: GO:0000001
name: mitochondrion inheritance
namespace: biological_process
is_a: GO:0048308 ! organelle inheritance
is_a: GO:0048311 ! mitochondrion distribution

[Term]
id: GO:0048308
name: organelle inheritance
namespace: biological_process
alt_id: GO:0099999

[Term]
id: GO:0048311
name: mitochondrion distribution
namespace: biological_process
relationship: part_of GO:0048308 ! organelle inheritance

[Term]
id: GO:0000039
name: obsolete thing
namespace: biological_process
is_obsolete: true

[Typedef]
id: part_of
name: part of
""")

terms, edges = mod.parse_obo(obo)
check("terms are parsed", len(terms) == 4, str(len(terms)))
check("name and namespace are read",
      terms["GO:0000001"]["name"] == "mitochondrion inheritance"
      and terms["GO:0000001"]["namespace"] == "biological_process")
check("alt ids are collected", terms["GO:0048308"]["alt_ids"] == ["GO:0099999"])
check("obsolete is flagged", terms["GO:0000039"]["obsolete"] is True)
check("a live term is not obsolete", terms["GO:0000001"]["obsolete"] is False)
check("is_a edges are read and the comment stripped",
      ("GO:0000001", "IS_A", "GO:0048308") in edges, str(edges))
check("both parents of a multi-parent term are kept",
      sum(1 for e in edges if e[0] == "GO:0000001") == 2)
check("part_of relationships are read",
      ("GO:0048311", "PART_OF", "GO:0048308") in edges)
check("Typedef stanzas are not parsed as terms", "part_of" not in terms)
check("relationships can be restricted",
      not any(e[1] == "PART_OF" for e in mod.parse_obo(obo, rels=("is_a",))[1]))

# --- STRING aliases ----------------------------------------------------------

aliases_path = tmp / "9606.protein.aliases.v11.5.txt"
aliases_path.write_text(
    "#string_protein_id\talias\tsource\n"
    "9606.ENSP001\tP12345\tUniProt_AC\n"
    "9606.ENSP001\tOTHER\tEnsembl\n"
    "9606.ENSP002\tQ67890\tUniProt_AC\n"
    "9606.ENSP003\tZZZZZZ\tUniProt_AC\n"
)
aliases = mod.read_aliases(aliases_path)
check("UniProt aliases are read", aliases["9606.ENSP001"] == "P12345")
check("non-UniProt sources are ignored", "OTHER" not in aliases.values())
check("an accession filter is applied",
      set(mod.read_aliases(aliases_path, {"P12345"})) == {"9606.ENSP001"})

# --- STRING links ------------------------------------------------------------

links_path = tmp / "9606.protein.links.detailed.v11.5.txt"
links_path.write_text(
    "protein1 protein2 neighborhood fusion cooccurence coexpression "
    "experimental database textmining combined_score\n"
    "9606.ENSP002 9606.ENSP001 0 0 0 150 800 0 90 900\n"      # mapped, high
    "9606.ENSP001 9606.ENSP002 0 0 0 150 800 0 90 900\n"      # the reverse
    "9606.ENSP001 9606.ENSP003 0 0 0 0 0 0 120 120\n"         # below cutoff
    "9606.ENSP001 9606.ENSP999 0 0 0 0 900 0 0 900\n"         # unmapped partner
)
pairs = list(mod.string_edges(links_path, aliases, min_score=400))
check("only edges above the score cutoff are emitted", len(pairs) == 2, str(pairs))
check("endpoints are mapped to accessions",
      all({a, b} == {"P12345", "Q67890"} for a, b, _, _ in pairs))
check("the pair order is stable so both directions collapse",
      all(a < b for a, b, _, _ in pairs))
check("per-channel scores are carried",
      pairs[0][3]["experimental"] == 800 and pairs[0][3]["textmining"] == 90)
check("an unmapped partner drops the edge",
      not any("ZZZZZZ" in (a, b) for a, b, _, _ in pairs))

# --- CSV writing ---------------------------------------------------------------

with mod.CsvOut(tmp / "out" / "x.csv", ["a", "b"]) as sink:
    sink.write(["1", "2"])
    sink.write(["3", "4"])
rows = list(csv.DictReader(open(tmp / "out" / "x.csv")))
check("the header is written and rows follow",
      rows == [{"a": "1", "b": "2"}, {"a": "3", "b": "4"}])
check("the row count is tracked", mod.CsvOut(tmp / "out" / "y.csv", ["a"]).rows == 0)

# --- the generated Cypher and export config --------------------------------------

cypher = mod.LOAD_CYPHER
check("constraints come before the loads",
      cypher.index("CREATE CONSTRAINT") < cypher.index("LOAD CSV"))
check("loads are batched in transactions", "IN TRANSACTIONS OF" in cypher)
check("annotation edges are marked propagated", "a.propagated = true" in cypher)
check("proteins load before the edges that match them",
      cypher.index("proteins.csv") < cypher.index("string_edges.csv")
      and cypher.index("terms.csv") < cypher.index("annotations.csv"))

config = mod.export_config("BPO", 400)
check("the export config is valid YAML and names both labels",
      "Protein:" in config and "Term:" in config)
check("the export config filters the aspect", "n.aspect = 'BPO'" in config)
check("the export config carries the STRING cutoff",
      "r.combined_score >= 400" in config)
check("STRING is declared undirected, as it is loaded",
      "undirected: true" in config)
try:
    import yaml
    parsed = yaml.safe_load(config)
    check("the export config parses and keys match the loader",
          parsed["nodes"]["Protein"]["key"] == "accession"
          and parsed["nodes"]["Term"]["key"] == "go_id")
    check("every declared edge type is one the loader writes",
          {e["type"] for e in parsed["edges"]} == {"STRING", "ANNOTATED_TO", "IS_A"})
except ImportError:
    print("SKIP  yaml parse of the export config (pyyaml not installed)")

print()
print(f"{len(FAILURES)} failure(s)" if FAILURES else "all checks passed")
sys.exit(1 if FAILURES else 0)

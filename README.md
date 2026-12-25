# neo4j-to-pyg

Get a graph out of Neo4j and into a model, reproducibly.

<img src="docs/images/header.svg" alt="neo4j-to-pyg: Neo4j to a schema file to a versioned Parquet snapshot to a PyG HeteroData object, with indices assigned in ascending key order" width="860">


| script | does |
| --- | --- |
| `neo4j_to_pyg.export` | reads labels, relationship types and properties named in a YAML file, and writes a versioned Parquet snapshot |
| `neo4j_to_pyg.load` | turns that snapshot into a PyG `HeteroData`, and maps row indices back to database keys |

The schema is the only place the graph is described: nothing about it is
hardcoded. Indices are assigned in ascending key order, so re-running on an
unchanged database reproduces the same mapping -- which is what makes a
snapshot something a paper can cite and a rerun can reproduce. The manifest
records counts, provenance and the config verbatim.

```bash
pip install "neo4j-to-pyg @ git+https://github.com/bjoernoest/neo4j-to-pyg"
pip install "neo4j-to-pyg[pyg] @ git+https://github.com/bjoernoest/neo4j-to-pyg"   # with PyG
```

That installs the `neo4j-export` command and the `neo4j_export` and `pyg_load`
modules. Or use the two files in `src/` directly: they need `neo4j pyyaml numpy
pyarrow`, plus `torch torch_geometric` for loading.

## Export

```bash
export NEO4J_PASSWORD=...
neo4j-export --config schema.yaml --uri bolt://localhost:7687
neo4j-export --config schema.yaml --print-queries   # see the Cypher, run nothing
```

The schema is the only place the graph is described; the script hardcodes no
labels.

```yaml
snapshot:
  name: people_2026_12        # output folder name
  out_dir: ./export
nodes:
  Person:
    key: email                # unique property; required
    properties: [name, joined]
    features:                 # numeric vectors stored as .npy
      - { name: embedding, dim: 128 }
  City:
    key: name
edges:
  - { type: LIVES_IN, src: Person, dst: City }
  - { type: KNOWS, src: Person, dst: Person, undirected: true, properties: [since] }
```

Output, under `<out_dir>/<name>/`:

```
manifest.json                 counts, provenance, the config verbatim
nodes/<Label>.parquet         one row per node, in index order
nodes/<Label>.map.parquet     key -> index
nodes/<Label>.<feature>.npy   float32 [num_nodes, dim]
edges/<TYPE>__<Src>__<Dst>.parquet
```

Indices follow ascending key order, so re-exporting an unchanged database gives
the same mapping. The export refuses duplicate keys unless `--no-key-check`.

## Load

```python
from neo4j_to_pyg import load_hetero, keys_for

data = load_hetero("export/people_2026_12", mmap=True)   # features stay on disk
emails = keys_for("export/people_2026_12", "Person")      # index -> key
```

`keys_for` is how a prediction on row 512 becomes a statement about a real
node again.

## Tests

```bash
pytest
```

The export runs end to end against an in-memory stand-in for a Neo4j session
that answers the exporter's own queries. It uses a page size of 2, so the tests
cover multi-page exports, a node with more edges than one page, duplicate keys,
edges to unknown nodes, feature dimensions and config errors. Then
`pyg_load` reads the snapshot back. The `HeteroData` test runs only where
`torch_geometric` is installed.

## Worked example

[`examples/cafa5/`](examples/cafa5) loads the CAFA5 protein-function data --
a protein–GO-term graph -- into Neo4j and writes the matching export schema,
so the round trip works end to end. It is an example, not part of the package.
Its test needs no database and no real data:

```bash
python examples/cafa5/test_neo4j_load.py
```

## Related

[cypher2cytoscape](https://github.com/bjoernoest/cypher2cytoscape) draws the
same database in a page: Cypher results onto a Cytoscape.js graph, from Neo4j
or from Relate running in the browser.

## License

MIT. See [LICENSE](LICENSE).

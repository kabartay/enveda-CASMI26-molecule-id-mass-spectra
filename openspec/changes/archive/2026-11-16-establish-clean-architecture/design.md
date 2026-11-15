## Context

Full description of layers and ports: docs/ARCHITECTURE.md. This file records why the shape was chosen.

## Goals / Non-Goals

**Goals:** swap generators and rankers without touching use cases; test rules without data or RDKit;
one code path for local validation and the Kaggle notebook.

**Non-Goals:** plugin registries, dependency-injection frameworks, config files. Wiring is plain
Python in `casmi/interfaces/`.

## Decisions

- **Ports are `typing.Protocol`s**, not base classes: adapters need no import of the application layer
  to satisfy them, and tests pass small fakes.
- **The metric is split in two.** Turning SMILES into a key needs RDKit (adapter); the reciprocal-rank
  rule on keys is pure (domain). The use case `evaluate` joins them through the `StructureKeyer` port.
- **Folds are a hash of the structure key**, not a stored table, so any streaming pass can tell
  whether a row is held out. Alternative considered: a precomputed fold table (needs a full pass and a
  file to keep in sync).
- **Streaming references** through pyarrow record batches with per-batch polars filters. Alternative:
  `pl.scan_parquet(...).collect()` with predicate pushdown; equally lean for metadata but materialises
  all selected peak lists at once.
- **numpy is allowed in the domain**: peak lists are arrays and the bootstrap is vectorised.

## Risks / Trade-offs

- Python-level cosine is slow for millions of comparisons; when library search needs it, a faster
  adapter (vectorised binning, or a compiled kernel) can implement the same generator port.
- Reading one library still decodes every row group (4.8 GB peak). Per-library cache files are a likely
  follow-up.

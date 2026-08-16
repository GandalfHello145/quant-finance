# Reproducibility

## Definition used by this project

A run is computationally reproducible when the same source revision, environment,
configuration, input snapshot, and seed reproduce the reported numerical results within
documented floating-point tolerances.

This is stronger than recording a notebook output and weaker than claiming bitwise equality
across all processors and accelerator libraries.

## Run identity

The run identifier is the first twelve hexadecimal characters of

```math
\operatorname{run\_id}
=
\operatorname{prefix}_{12}
\left(
\operatorname{SHA256}\left(\operatorname{canonicalJSON}(\mathcal P)\right)
\right),
```

where the payload $\mathcal P$ contains the configuration hash, data hash, source hash, seed,
Python version, core package versions, platform, and package-schema version. Canonical JSON
uses sorted keys and fixed separators. Consequently, dictionary key order does not change the
hash.

## Manifest

Every completed run records:

- creation time in UTC;
- full configuration and its SHA-256 digest;
- input-data digest;
- executing package-source digest;
- global experiment seed;
- Python, NumPy, pandas, SciPy, scikit-learn, Matplotlib, and PyYAML versions;
- operating-system information;
- Git commit when executed in a checkout; and
- leakage-control declarations.

The timestamp is provenance; it is not part of the deterministic run identifier.
The source digest covers packaged Python and YAML resources, so uncommitted code changes and
wheel installations still receive distinct identities even when no Git revision is available.

## Randomness

Simulation accepts an explicit `numpy.random.Generator`. The pipeline calls
`seed_everything`, which seeds Python, legacy NumPy state, and optional PyTorch state, then
returns a modern generator.

Core random-forest baselines use a fixed seed and single-threaded fitting by default. This
avoids last-bit aggregation differences caused by parallel tree scheduling in repeated
content-addressed runs; callers may override that tradeoff outside the core pipeline.

Setting `PYTHONHASHSEED` inside a running interpreter cannot retroactively change hashes
already created by that process. For strict process-level determinism, set it before launch:

```bash
PYTHONHASHSEED=20260714 qflab demo --config configs/demo.yaml
```

PyTorch deterministic algorithms are requested when available. Accelerator results can still
depend on hardware, driver, and library versions; these versions should accompany reported
deep-learning results.

## Data snapshots

The offline simulator is generated from versioned code. External data should be snapshotted
and hashed because repeating a provider request at a later date may return revised values.

Generated artifacts are not treated as source code. The report and manifest should be
regenerated from committed inputs and configuration.

## Artifact integrity and publication

A completed `artifact_index.json` lists every file in the run bundle. Every payload file other
than the index itself has a streaming SHA-256 digest. `scripts/verify_artifacts.py` checks:

1. the required artifact set;
2. equality of the actual and indexed inventories;
3. equality of the manifest and index run identifiers;
4. equality of the manifest and verified artifact paths; and
5. every recorded content digest.

The pipeline writes a new run to a hidden staging directory beside the final destination. Only
after tables, figures, report, manifest, index, and checksums have been produced does it rename
the staged directory to the content-addressed run path. If a valid completed run with the same
ID already exists, the pipeline verifies its inventory and checksums, retains it immutably, and
discards the redundant staging bundle only when all substantive payload hashes also match.
An invalid collision or divergent rerun is rejected rather than overwritten. Thus a failed
computation cannot replace a preceding completed bundle with a partially written directory.

The index does not hash itself, since embedding its own digest would be self-referential. Its
contents are instead checked through the inventory, run identifier, and version-controlled
verification procedure.

## Floating-point comparisons

Tests use tolerances derived from the algorithm:

- exact identities where operations are deterministic and well-conditioned;
- small absolute/relative tolerance for analytic numerical methods;
- seed-fixed tolerances for simulation; and
- convergence bands, not exact equality, for Monte Carlo estimates.

Plots and Markdown reports are not compared byte-for-byte.

## Clean-room checklist

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
qflab demo --config configs/demo.yaml
pytest
ruff check src tests examples scripts
```

The offline demo must complete from an empty artifact directory without credentials or
network access.

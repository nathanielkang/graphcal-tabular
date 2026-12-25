# GraphCal

**Target-frequency balancing can miss rare feature configurations at otherwise common targets.** GraphCal builds a nearest-neighbor graph in joint feature–target space, allocates sparse-node budgets, draws shrinkage-stabilized local Gaussian proposals, and screens candidates before training. Activation is decided separately on a held-out sample.

<p align="center">
  <img src="figures/graphcal_motivation.png" alt="Motivation: similar targets can sit in separated feature regions, so target-only oversampling need not help where the regressor lacks local support" width="96%">
</p>

<p align="center">
  <img src="figures/graphcal_pipeline.png" alt="GraphCal pipeline: joint neighborhoods and proposals, distance and residual screens, then independent activation after fitting" width="96%">
</p>

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/smoke_test.py
```

Full revision-protocol driver (configurable datasets, methods, and seeds):

```bash
python scripts/run_revision_protocol.py --help
```

Three optional GraphCal variants can be added to `--methods` without changing the default comparison:

- `graphcal_patch_ridge` builds distance-capped joint patches, copies categorical coordinates from the sparse anchor, and assigns targets from a locally weighted numerical ridge plus a centered in-patch residual.
- `graphcal_reliability` keeps the current Ledoit–Wolf generator, drops hard screens, and trains with reliability-weighted absolute error at a locked synthetic balance of 0.25.
- `graphcal_predictive` rebuilds the graph in a kernel-ridge predictive metric with an isotropic floor and capped error-coupled budgets, while regional evaluation stays on the Euclidean sparse set.

```bash
python scripts/run_revision_protocol.py --methods vanilla graphcal graphcal_patch_ridge graphcal_reliability graphcal_predictive --pilot
```

Dataset caches for the revision protocol live under `data/revision_cache/` after you run the prepare / OpenML ingest scripts. Pickle caches are **not** shipped in this mirror (file-size limits); rebuild them locally:

```bash
python scripts/prepare_revision_data.py
python scripts/add_hunt_openml_datasets.py   # optional extra OpenML sets
```

## Layout

| Path | Role |
|------|------|
| `src/graphcal/` | Augmenter, activation, revision models and baselines, loaders |
| `scripts/` | Smoke test, revision protocol, tuning and screening helpers |
| `third_party/` | Vendored baseline pieces (e.g. SMOGN / CEMS adaptations) |
| `tests/` | Guarantee / smoke unit tests |
| `figures/` | README plates (motivation, pipeline) |

## Citation

Please cite the accompanying manuscript once a DOI or preprint identifier is available.

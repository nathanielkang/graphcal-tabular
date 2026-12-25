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

- `graphcal_tangent` draws unshrunk mutual-neighbor tangent pairs in continuous joint coordinates and copies raw categorical values from the sparse anchor.
- `graphcal_survival` keeps the current Ledoit–Wolf generator, drops hard screens, and trains with empirical survival weights and decoupled importance-sampled mini-batches.
- `graphcal_invmetric` rebuilds the graph in a closed-form inverse-regression predictive metric, then runs inherited GraphCal proposals and screens in that geometry, while regional evaluation stays on the Euclidean sparse set.

```bash
python scripts/run_revision_protocol.py --methods vanilla graphcal graphcal_tangent graphcal_survival graphcal_invmetric --pilot
```

Rebuild the dataset caches before a protocol run:

```bash
python scripts/prepare_revision_data.py
python scripts/add_hunt_openml_datasets.py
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

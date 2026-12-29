# Trust Your Neighbors Halfway: Calibrated Residual Correction for Neural Regression

A trained neural regressor often makes similar errors on similar inputs. ResiShrink, short for residual shrinkage, keeps the network frozen, estimates the error at a new input from the errors of nearby training points, and adds only as much of that estimate as the training data supports.

<p align="center">
  <img src="figures/results.png" alt="Change in test MAE for each correction method, and the fitted trust level on each dataset" width="100%">
</p>

Left: change in test MAE relative to the uncorrected network on nine datasets (five splits, one seed). Right: the trust level fitted on each dataset.

## Quick start

```bash
pip install -r requirements.txt
python example.py                # synthetic example, no download
python tests/test_resishrink.py  # unit tests
```

To reproduce the benchmark:

```bash
python prepare_data.py
python run_experiments.py --outdir results/main --workers 8
python score_results.py --outdir results/main
```

A short trial on one dataset:

```bash
python prepare_data.py --datasets forest_fires
python run_experiments.py --outdir results/trial --datasets forest_fires --splits 101 --methods vanilla resishrink quinlan resmem controls --workers 1
python score_results.py --outdir results/trial
```

## Method

Given a frozen network $f$ and its $n$ fitting rows $(x_i, y_i)$, store the residuals $r_i = y_i - f(x_i)$. The corrected prediction for a query $x$ is

$$\hat{y}(x) = f(x) + \alpha\,\hat{r}(x).$$

The whole procedure is `resishrink_correct` in `resishrink/correction.py`.

### Gradient-weighted distance

`sensitivity_g` differentiates the network output with respect to the standardized fitting inputs $\tilde{x}_i$. The weight of feature $j$ is its mean absolute gradient, divided by the average over features:

$$v_j = \frac{1}{n}\sum_i \left|\frac{\partial f}{\partial \tilde{x}_{ij}}\right|, \qquad g_j = \frac{v_j}{\frac{1}{d}\sum_l v_l}, \qquad u = g \odot \tilde{x}.$$

Neighbors are the closest fitting rows under Euclidean distance in $u$. Features the network relies on therefore count more. Distance ties go to the lower row index.

### Local residual estimate

`num_neighbors` sets $k = \min(\lceil 2\sqrt{n}\rceil, 50, n-1)$. For each query, `local_weighted_median` takes the $k$ nearest fitting rows at distances $d_j$, sets the bandwidth $h$ to the smallest distance above $10^{-8}$ (or 1 if there is none), and weights each neighbor by $w_j = \exp(-d_j^2 / 2h^2)$. The estimate $\hat{r}(x)$ is the weighted median of the neighbors' residuals: after sorting, the first residual at which the cumulative weight reaches half the total.

### Trust level

For every fitting row, compute the same estimate $\hat{r}_{-i}$ with that row excluded. `exact_l1_alpha` then solves

$$\alpha^* = \arg\min_{\alpha \in [0,1]} \sum_i |r_i - \alpha\,\hat{r}_{-i}|.$$

Because $|r_i - \alpha q_i| = |q_i|\,|r_i/q_i - \alpha|$, the minimizer is the weighted median of the ratios $r_i/\hat{r}_{-i}$ with weights $|\hat{r}_{-i}|$, clipped to $[0, 1]$. Rows with $|\hat{r}_{-i}| \le 10^{-12}$ are ignored, and $\alpha^* = 0$ if none remain. One value is shared by all queries. It needs no validation split and no grid search.

On this leave-one-out objective the fitted level cannot be worse than $\alpha = 0$ (no correction) or $\alpha = 1$ (full correction). That holds for the fitting rows only and is not a guarantee on test data.

### Using it on your own arrays

```python
from resishrink import fit_mlp, resishrink_correct

model = fit_mlp(x_fit, y_fit, x_tune, y_tune, seed=0)
pred, info = resishrink_correct(model, x_fit, y_fit, x_test)
print(info["alpha"], info["k"], info["g"])
```

Inputs are numeric 2-D arrays. The tuning arrays are used only for early stopping of the network.

## Experimental protocol

**Splits** (`resishrink/data.py`). A fixed half of each dataset forms the pool; the other half is never used. Each split seed (101, 202, 303, 404, 505) shuffles the pool and divides it into fitting (50%), tuning (10%), test (30%) and an unused 10%. Fitting sets larger than 800 rows are subsampled to 800. The default training seed is 11.

**Preprocessing** (`resishrink/preprocessing.py`). Numeric gaps are filled with the fitting median. Categorical columns are replaced by smoothed target means (smoothing 10). Fitting rows get leave-one-out encodings, and unseen categories get the fitting mean.

**Network** (`resishrink/model.py`). Inputs and targets are standardized. The network has hidden layers of 256 and 128 ReLU units and is trained on absolute error with Adam (weight decay $10^{-4}$, batch size 128) for at most 200 epochs. Training stops after 20 epochs without improvement in tuning MAE, and the best epoch is kept. Two learning rates, $10^{-3}$ and $3\times10^{-3}$, are tried and the one with lower tuning MAE wins; ties keep the first. All correction methods share this one network.

**Evaluation** (`resishrink/evaluation.py`). The metric is MAE in original target units. For scoring only, rows are also split into sparse and dense regions. Density is the inverse mean distance to the $k$ nearest fitting rows in standardized (features, target) space, with the same $k$ rule. Fitting rows below the 30th density percentile are sparse, and each test row takes the label of its nearest fitting row.

**Aggregation** (`score_results.py`). MAE is averaged over seeds within a split and then over splits. Methods are ranked within each dataset and the ranks averaged. Relative change is $100\,(\text{MAE}/\text{MAE}_{\text{vanilla}} - 1)$ per dataset, then averaged.

## Compared methods

`--methods` accepts individual names or the group names `correction`, `imbalance`, `controls` and `tabular`. The default is the first three groups. Wherever several settings are listed, the one with the lowest tuning MAE is used.

### Post-hoc corrections (`resishrink/baselines.py`)

| Name | Implementation | Selected on tuning MAE |
|---|---|---|
| `vanilla` | Uncorrected network | learning rate |
| `resishrink` | ResiShrink, described above | nothing |
| `quinlan` | Composite-target correction: mean of neighbor residuals weighted by $1/(d+0.5)$, on standardized inputs | $k \in \{3, 9\}$ |
| `resmem` | Kernel mean of residuals in the 128-d penultimate embedding, weights $\exp(-d/\sigma)$; $\sigma_0$ is the median 50th-neighbor distance | $k \in \{10, 50\}$, $\sigma \in \{0.25, 1\}\sigma_0$ |
| `gp_resid` | Gaussian process on residuals, Matérn 3/2 plus white noise, one optimizer restart | isotropic or per-feature length scales |
| `gbm_resid` | Histogram gradient boosting on residuals with absolute loss, learning rate 0.05, up to 500 iterations; iteration count chosen with patience 50 | 7 or 31 leaves |
| `cs_correct` | Residual propagation on a symmetric 10-NN graph over fitting and query rows, propagation weight 0.8, 50 iterations | scale $\in \{0.5, 1, 2\}$ |

### Training-time imbalance methods (`resishrink/imbalance.py`, `resishrink/model.py`)

These retrain the same network. Each epoch uses as many samples as there are fitting rows. Pairs below give the settings for the two learning rates.

| Name | Implementation |
|---|---|
| `smoter` | Oversampling only: 30% extra rows interpolated among the outer target deciles |
| `smogn` | SMOGN with decile/median relevance and no undersampling; all real rows kept. If relevance knots coincide, no rows are added |
| `cems` | Curvature-based manifold sampling, 30% extra rows, noise scale 0.1 / 0.25 |
| `lds` | Absolute loss weighted by inverse smoothed label density (50 bins) |
| `balanced_mse` | Batch Monte Carlo Balanced MSE, noise scale 0.5 / 1.0 |
| `conr` | Absolute loss plus contrastive regularizer, weight 0.01 / 0.1 |
| `prime` | Absolute loss plus proxy-based regularizer with 20 proxies, weight 0.1 / 1.0 |

### Controls

| Name | Purpose |
|---|---|
| `resishrink_euclid` | `resishrink` with all feature weights set to 1 |
| `resishrink_full` | Same network, neighbors and weights as `resishrink`, with the trust level fixed at 1 |
| `resishrink_mean` | Same network, neighbors and weights as `resishrink`, with a weighted mean in place of the weighted median; the trust level is refitted by the same absolute-error rule |
| `quinlan_shrunk`, `resmem_shrunk` | The selected baseline scaled by a trust level fitted with the same rule |
| `shift` | Adds the median tuning residual to every prediction |

### Standalone tabular models (`resishrink/tabular.py`)

Optional models trained from scratch on the raw columns: `extratrees` (500 trees, feature fraction 1.0 or 0.33), `gp`, `catboost` (MAE loss, depth 4 or 6), `realmlp`, `tabm` and `tabpfn`. The last four need `pip install catboost pytabkit tabpfn`. If those packages conflict with your environment, install them in a second one and set `TABULAR_PYTHON` to its interpreter; `resishrink/tabular_worker.py` then runs there.

## Datasets

`prepare_data.py` downloads the data into `data/` (override with `RESISHRINK_DATA_DIR`) and checks each shape.

| Name | Source | Rows | Inputs | Categorical |
|---|---|---|---|---|
| `abalone` | OpenML 183 | 4177 | 8 | 1 |
| `california` | scikit-learn | 20640 | 8 | 0 |
| `bike` | OpenML 44063 | 17379 | 11 | 7 |
| `wine` | OpenML 287 | 6497 | 11 | 0 |
| `energy` | OpenML 1472, second response removed | 768 | 8 | 2 |
| `airfoil` | UCI Airfoil Self-Noise | 1503 | 5 | 0 |
| `superconductor` | OpenML 44964 | 21263 | 81 | 0 |
| `cpu` | OpenML 573 | 8192 | 21 | 0 |
| `forest_fires` | UCI Forest Fires | 517 | 12 | 2 |

`resishrink/forest_fires_order.txt` fixes the row order of the Forest Fires table so that the splits stay the same.

## Outputs and cost

Each results directory holds `ledger.csv` (one row per dataset, split, seed and method, including the chosen setting, `alpha` and `k`), per-job checkpoints in `jobs/`, predictions in `preds/`, and summaries in `scores/`. Rerunning the same command resumes from finished jobs. A failed job makes the run incomplete, and the scorer refuses to summarize it.

The default grid is 45 jobs and takes roughly three CPU hours, most of it in `gp_resid`. Results can shift slightly across library versions and hardware.

To repeat the default comparison with three training seeds:

```bash
python run_experiments.py --outdir results/main_seeds --seeds 11 22 33 --workers 8
python score_results.py --outdir results/main_seeds
```

That grid is 135 jobs and takes roughly nine CPU hours, again dominated by the Gaussian-process residual fits. Finished jobs are reused if the same command is resumed. The scorer averages MAE over seeds within each split, then over splits.

## Layout

```
example.py            minimal usage on synthetic data
prepare_data.py       download datasets
run_experiments.py    benchmark runner
score_results.py      ranks and relative changes
resishrink/           method, network, baselines, data and evaluation
tests/                unit tests
third_party/          vendored SMOGN and CEMS code with their licenses
figures/              README figure
```

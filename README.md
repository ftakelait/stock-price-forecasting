# Cross-Sectional Stock Relative-Return Prediction

Research code for ranking a fixed panel of 494 S&P 500 stocks by the likelihood of outperforming the index by more than two percentage points at any point over the next ten trading sessions. The model uses a shared two-layer LSTM, 60-session windows of 13 relative-return features, sector embeddings, and a ListNet-inspired cross-entropy objective over each daily cross-section.

## Run the experiments

From the root of either local folder, create or update the environment and activate it.

```sh
conda env create -f environment.yml
conda activate sp_forecast
python -m stock_ranking.experiment --mode audit
python -m stock_ranking.experiment --mode baselines --output results/complete-baselines
python -m stock_ranking.experiment --output results/complete-full
python -m stock_ranking.experiment --protocol purged --ablation no_sector --ablation pointwise --output results/purged-full
```

Use a new output directory for each run. Use `--mode heuristics` for a quick check with random and momentum baselines. The code runs offline from the local price snapshot. An external Git checkout needs the snapshot described in [data/README.md](data/README.md).

| Protocol | Training sessions | Validation sessions | Test sessions | Label coverage |
| --- | ---: | ---: | ---: | --- |
| `archive` | 435 | 253 | 251 | Historical notebook convention, with partial year-end outcomes and zero-positive dates excluded |
| `complete` (default) | 435 | 253 | 242 | Ten future sessions required. Training and validation labels can cross the next partition boundary |
| `purged` | 425 | 243 | 242 | The label horizon must end within its own partition |

The training window starts April 11, 2018 after feature and sequence warm-up. Training ends in 2019, validation uses 2020, and test uses 2021. Means and standard deviations are fitted on training windows. The momentum baselines use 1-, 20-, and 260-session relative returns and a composite with normalized inverse-lag weights. Logistic regression uses the flattened 60-by-13 standardized window with L2 regularization. All methods evaluated in a run use the same test dates and ticker ordering. For each method, the runner averages daily ROC-AUC, Precision@10, and Recall@10 and keeps the per-day results and scores.

## Project layout

| Path | Contents |
| --- | --- |
| `stock_ranking/` | Panel construction, model training, baselines, and evaluation |
| `configs/` | Architecture, optimization, and split settings |
| `data/` | Local inputs, fixed universe, source notes, and price checksums |
| `manuscript/` | Abstract and original course draft |
| `results/` | Reported table and run outputs |
| `legacy/` | Local archive of older notebooks, pipelines, data copies, logs, and submission materials |

The [reported results](results/reported.csv) come from the supplied draft. See [results/README.md](results/README.md) for differences between the draft, the archived notebook, and the current runs. The fixed December 2021 universe introduces look-ahead and selection bias when studied back through 2018. The purged protocol addresses label overlap only. Building a point-in-time universe with delisting coverage and evaluating a portfolio with execution timing and costs remain follow-up experiments.

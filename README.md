# Does a graph help time-series foundation models in spatio-temporal forecasting?

Univariate time-series foundation models such as Chronos-Bolt forecast every sensor of a road network on its own. This project tests whether a small graph adapter on top of a frozen Chronos-Bolt-small improves traffic forecasts, and which kind of graph helps. We run the same experiments on METR-LA, PEMS-BAY and PEMS08 and forecast 15, 30 and 60 minutes ahead.

## Main findings

- Training a small head on the frozen model (M1) lowers the 60-minute MAE of zero-shot Chronos-Bolt by 20% on METR-LA, 27% on PEMS-BAY and 36% on PEMS08. Graph models add at most 6% on top of this.
- A GAT on self-loops only (M4) has exactly the same size as the road-graph GAT (M2) but sees no other sensors. Against this control, the road graph helps on METR-LA at 15 and 30 minutes and on PEMS-BAY at every horizon. On PEMS08 it does not help.
- Which neighbours help depends on the horizon. For 15-minute forecasts on the speed datasets, road neighbours do better than shuffled or learned neighbours. For 60-minute forecasts, a graph learned without the road map beats the road graph on all three datasets.
- A graph built from correlated Chronos-Bolt errors (M9) beats the road graph on METR-LA at every horizon, but not on PEMS-BAY or PEMS08.
- The best model on both speed datasets is the hybrid M8 (two-way road GAT plus a learned graph), with a 60-minute MAE of 3.834 on METR-LA and 1.991 on PEMS-BAY.

Differences are tested with a Wilcoxon signed-rank test on daily MAE, with a Bonferroni correction (p < 0.001).

## Models

All trained models share the same pipeline. Chronos-Bolt runs once per sensor and forecast origin, and its forecasts and embeddings are cached. A projection layer combines the embedding, the zero-shot quantiles and calendar features. An optional graph block is added as a residual, and an MLP head predicts a correction to the zero-shot forecast. Only the adapter is trained.

| Model | Graph block                                                                                |
| ----- | ------------------------------------------------------------------------------------------ |
| M0    | None: zero-shot Chronos-Bolt median                                                        |
| M1    | None: MLP head only                                                                        |
| M2    | 2-layer GAT, road graph                                                                    |
| M3    | 2-layer GAT, shuffled road graph (10 shuffles)                                             |
| M4    | 2-layer GAT, self-loops only (same size as M2, no neighbours)                              |
| M5    | 2-layer neighbour averaging, road graph (no attention)                                     |
| M6    | 2-layer GAT, directed road graph (one direction)                                           |
| M7    | GAT with separate branches for the two road directions                                     |
| M7c   | Control for M7: both branches on the symmetric graph                                       |
| M8    | Hybrid: M7 plus a learned-graph branch (top-10 neighbours), mixed by a gate                |
| M8c   | Control for M8: learned graph replaced by the road graph                                   |
| M9    | 2-layer GAT, error-correlation graph (10 sensors with the most correlated training errors) |
| M10   | 2-layer GAT, road graph plus error-correlation graph                                       |
| M11   | 2-layer GAT, learned top-K graph only (K = road graph's average number of neighbours)      |
| M12   | 2-layer averaging, dense learned graph only (Graph WaveNet style)                          |

## Repository layout

| Path                                                                   | What it is                                                                                            |
| ---------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `M7-M12/metrla.ipynb`, `M7-M12/pems_bay.ipynb`, `M7-M12/pems_08.ipynb` | Final runs of M0 to M5 and M9 to M12, with training curves, one notebook per dataset                  |
| `M7-M12/Results/`                                                      | Result tables (CSV) and figures (PNG) from these final runs, one folder per dataset                   |
| `metrladataset.ipynb`, `pem-bay-dataset.ipynb`, `pem08.ipynb`          | Final runs with `RUN_ABLATIONS = True`, the source of M6 to M8c. Results are in the notebook outputs. |
| `11december-10permutations-more-datasets.ipynb`                        | The same final notebook without outputs                                                               |
| `dl-project.ipynb`, `m0_m6_adjacency_ablations.ipynb`                  | Mid-term notebooks (earlier setup and older model numbering, kept for reference)                      |

Both sets of final runs use the same settings. The models they share (M1 to M5) give identical results.

## How to run

1. Open a final notebook in Google Colab and choose a GPU runtime (Runtime > Change runtime type > T4 GPU).
2. In the config cell, set `DATASET` to `"METR-LA"`, `"PEMS-BAY"` or `"PEMS08"`.
3. Set `RUN_ABLATIONS = True` to also train M6 to M8c (15 extra runs).
4. Run all cells. Run the notebook once per dataset.

The notebook downloads the data itself:

- METR-LA and PEMS-BAY speed data from the SkyTraffic mirror on Hugging Face (`MintBruce/SkyTraffic`)
- METR-LA and PEMS-BAY road distances from the [DCRNN repository](https://github.com/liyaguang/DCRNN)
- PEMS08 flow data and road links from the [ASTGCN repository](https://github.com/Davidham3/ASTGCN)

Main settings: 24-hour context (288 steps), 12-step horizon, chronological 70/10/20 split, early-stopping patience 10, at most 100 epochs. Test origins are taken every 5 minutes, except on PEMS-BAY, where every third origin is used because the full test cache needs about 8 GB of RAM. M2 runs with 5 seeds, M3 with 10 shuffles, and all other models with 3 seeds (5 on PEMS08).

## Output files

Each run saves its tables in `cache/<dataset>/`, and the last cell zips them for download.

| File                  | Contents                                                                                            |
| --------------------- | --------------------------------------------------------------------------------------------------- |
| `results_*.csv`       | MAE, RMSE and MAPE at 15, 30 and 60 minutes for every model (mean and standard deviation over runs) |
| `runs_*.csv`          | The same metrics for every single run                                                               |
| `gains_*.csv`         | Gain of each model over M1                                                                          |
| `control_gains_*.csv` | Gain of each model over its same-size control                                                       |
| `shuffles_*.csv`      | How many of the 10 shuffled graphs the road graph beats at each horizon                             |
| `paired_*.csv`        | Wilcoxon test on daily MAE for each pair of models, with p-values                                   |
| `runs_*.png`          | Test MAE of every run for M1, M2, M3 and M5                                                         |
| `curves_*.png`        | Training loss and validation MAE per epoch (seed 0)                                                 |

# Drift-stream evaluation: online router adaptation

`run_drift.py` measures how routers behave when the query distribution shifts
after deployment. Routers start from a warm start on general NLP queries, then
receive a stream of new-domain queries in phases. A router that keeps adapting
(by periodic retraining or by the incremental `update()` of the kNN, MLP, MF
and Elo trainers) is compared with one that never changes.

Files:

| File | Role |
|---|---|
| `drift_stream.py` | builds the warm start, stream phases and held-out sets; reward and training labels |
| `run_drift.py` | prequential runner, strategies, metrics, confidence intervals |
| `configs/drift.yaml` | defaults (phases, window size, seeds, reward weights, strategies, hyperparameter overrides) |
| `../tests/test_drift_stream.py` | synthetic offline tests |

## Protocol

**Data.** The stream is built from the xRouteBench files that `download_data.py`
writes to `data/<scenario>/routing_data_{train,test}.jsonl`, together with the
embeddings from `generate_embeddings.py` (`query_embeddings_{train,test}.pt`).
Every query was run against all 18 candidate models, so each (query, model)
outcome can be replayed and no model is called.

Two properties of these files are handled explicitly:

- `embedding_id` restarts at 0 in every scenario and split, and
  `llmrouter_generic/train` has 4489 ids for 4487 query texts. A stream item is
  therefore keyed by **(scenario, split, embedding_id)**, and its embedding is
  read from that scenario/split's tensor. Internally every item gets one global
  id, which becomes the `embedding_id` handed to the routers, and the item key
  becomes their `query` field, so two items with the same text are never merged.
- Each row is one (query, model) pair. Rows are grouped per item to get the
  outcomes of all models. An item without exactly one row per model is an error.

**Phases** (defaults in `configs/drift.yaml`):

| Phase | Stream queries | Held-out evaluation set |
|---|---|---|
| warm start | `llmrouter_generic/train` (4489 items) | none |
| P0 control | 1000 sampled from `llmrouter_generic/test` | the other 2729 generic test queries |
| P1 memory | `memory_locomo` + `memory_longmemeval` train (1162) | union of both test splits (415) |
| P2 timeseries | `timeseries` train (976) | `timeseries` test (127) |
| P3 multimodal | `multimodal_mathvista` + `multimodal_geometry3k` train (1280) | union of both test splits (161) |
| P4 recurrence (off; `--recurrence`) | 500 warm-start queries again | generic held-out (same as P0) |

`personalized` and `video` are excluded, and the config loader rejects them.
The P0 sample uses a fixed `split_seed`, so the held-out sets are the same for
every run seed. The run seed shuffles the order within each phase and seeds model
initialisation.

**Leakage checks.** Query texts must not overlap between the warm start, each
stream phase and the held-out sets. Held-out ids must not enter the stream or
the warm start. The counts are logged as `[leakage] ...` and any non-zero count
raises. The only exemption is the deliberate overlap between the recurrence
phase and the warm start; it is still counted and logged.

**Prequential test-then-train.** The stream is cut into windows of 100 queries.
Windows never cross a phase boundary, so the last window of a phase is shorter
(62, 76 and 80 queries for P1, P2 and P3). For each window:

1. The current router routes every query in the window.
2. Each choice is scored by replaying the recorded performance and cost of that
   (query, model) pair.
3. The outcomes of all models for the window are revealed (full-information
   feedback), and the strategy adapts.

**Reward.** `reward = alpha * norm(perf) - beta * norm(cost)`, where `cost` is the
price cost from `run_pipeline.row_costs`. The min-max normalisers are computed
**once from the warm-start rows** and stay fixed for the whole run (they are not
recomputed per window or per file). Stream values are not clipped, so a query
more expensive than anything in the warm start gets a normalised cost above 1.
The defaults run `(alpha, beta) = (1, 0)` and `(0.8, 0.2)`.

**Training labels.** The trainers label each query with the row that has the
highest `performance` (pandas `groupby(...).idxmax()`, first maximum in row
order). The drift runner writes `performance = reward` and, with the default
`--label-rule cheapest`, orders each query's rows by reward descending and then
cost ascending. The repo's own label code then picks **the cheapest model among
the maximum-reward models**, with no change to the trainers. This matters
because many benchmark scores are binary and ties are common.
`--label-rule repo` keeps the source-file order and reproduces the repo's
behaviour for comparison.

**Held-out evaluation.** Held-out reward always comes from the router's state at
that moment. The runner evaluates it at these points:

- after the warm start (`start`), on every held-out set;
- after the last window of each phase (the phase boundary), on every held-out set;
  the boundary after the last phase is the end of the run;
- at the start of each phase and after every window, on the current phase's
  held-out set (used for the adaptation delay).

## Interleaved stream

`--stream-mode {blocks,interleaved}` defaults to `blocks`, preserving the phase
protocol above. Blocks favour trackers: a global per-model mean can follow a
single dominant domain. Interleaved streams favour query-aware routers, which
can choose different models for queries from different domains in the same window.

Interleaved mode combines all P0–P3 stream queries into one `MIX` phase and
shuffles the union with the run seed before cutting windows of 100. The warm
start, sampled 1000 P0 queries, fixed normalisers, labels, leakage assertions and
held-out sets stay the same (generic 2729, memory 415, timeseries 127,
multimodal 161). Recurrence cannot be combined with this mode.

All strategies and retraining cadences remain available. `ref:best_fixed` is
the best single model over the whole mixed stream. `ref:best_fixed_domain`
chooses the hindsight best fixed model for each scenario label, including
separate labels within memory and multimodal. This strong reference knows the
domain. Oracle, largest and smallest references remain available. Signed
cumulative regret against both fixed references is recorded per window and in
the summary, alongside regret against retrain-all and oracle, reward,
performance, cost and update seconds.

Held-out reward is recorded separately for the original P0–P3 groups at the
start, every 10 windows (`window_N`), and at the end (`MIX`). Adaptation delay,
its offline training runs, and phase-relative forgetting are omitted because
there are no domain transitions. Files use `<run-name>_interleaved` with the
same JSON/CSV layout; JSON config records `stream_mode` for both modes.

```bash
python benchmark_pipeline/run_drift.py --stream-mode interleaved --routers knnrouter,elorouter --seeds 1 --alpha 1 --beta 0 --run-name mix_smoke
```

## Strategies

Each learned router runs under these strategies:

| Strategy | Behaviour |
|---|---|
| `static` | trained once on the warm start, never changed |
| `retrain_all_R{1,5}` | retrained from scratch every R windows on everything seen so far (warm start + stream) |
| `retrain_slide_R{1,5}` | retrained every R windows on the most recent 1000 queries, with the warm start (in seeded random order) treated as preceding the stream |
| `incremental` | `trainer.update(window rows)` after every window (kNN memory append, MLP / MF fine-tuning with replay, online K-factor Elo) |

Routers and their strategies by default: kNN, MLP and Elo run all four. MF runs
`static` and `incremental` only, because its retraining is slow. SVM has no
incremental update and runs `static` and the retrain strategies. The
hyperparameters are those in `configs/hparams.yaml`, with the overrides under
`hparams:` in `drift.yaml` (kNN `n_jobs: 1`, SVM `probability: false`, and the
`online_*` / `replay_ratio` settings used by `update()`).

References. These do not learn and are scored on the same windows:

| Reference | Choice |
|---|---|
| `ref:oracle` | per query, the cheapest maximum-reward model (a ceiling only) |
| `ref:best_fixed_phase` | the single best model of each phase in hindsight (highest total reward on the phase's stream) |
| `ref:largest_llm` / `ref:smallest_llm` | the repo's size-based baselines |
| in-domain offline router | the same router type trained only on one phase's stream queries and evaluated on that phase's held-out set; used for the adaptation delay |

**Trackers** are router-free baselines that always run, including with
`--routers none`. Each keeps a per-model running mean of the same reward, with
the same fixed warm-start normalisers, starting from the warm-start mean reward
of each model. After every window the tracker sends all queries of the next
window, and the held-out queries, to the model with the highest mean. Ties go to
the model with the lowest warm-start mean cost.

| Tracker | Update after each window |
|---|---|
| `tracker:g{gamma}` | `mean = gamma * mean + (1 - gamma) * window mean`, for gamma in `tracker_gammas` (default 0.5, 0.8, 0.95) |
| `tracker:retrain_all` | plain mean over everything seen (warm start + stream); the reference for the trackers' regret against retrain-all |
| `tracker:static` | never updated (the warm-start best model) |

For the trackers' adaptation delay, the static reference is `tracker:static` and
the in-domain reference is the phase's best fixed model on its held-out set.

## Metrics

Each run (strategy x seed) records:

- **Per window:** mean performance, cost and reward of the routed choices, and
  the wall-clock time of the update or retrain after the window.
- **Cumulative regret** after each window:
  - `regret_best_fixed`: against the best fixed model of the current phase in hindsight;
  - `regret_retrain_all`: against the `retrain_all` router of the same type with
    the smallest R (R=1 by default), on the same windows;
  - `regret_oracle`: against the per-query oracle.

  Only the oracle regret is non-decreasing by construction. The other two are
  signed and go down whenever the strategy beats its reference.
- **Held-out reward** at `start` and at every phase boundary, on every held-out set.
- **Adaptation delay** per phase: the number of stream queries after the phase
  boundary until the phase's held-out reward closes 90% of the gap between the
  static router and the in-domain offline router. It is reported as a count of
  queries and of windows (resolution: one window; 0 means the target was
  already met at the boundary),
  as `not reached`, or as `no gap` when the in-domain router is not better than
  the static one.
- **Forgetting:** the change in reward on the generic (P0) held-out set, at the
  end against the start (`change_vs_start`) and against the end of P0
  (`change_vs_control`). Negative values mean forgetting.
- **Update time** per window: mean, max and total.

The summary over seeds gives the mean and a bootstrap 95% confidence interval
over seeds for every scalar metric. For held-out rewards and forgetting it also
gives a bootstrap 95% interval over held-out queries: the per-query rewards are
averaged over seeds and then resampled (2000 resamples). With one seed the
interval over seeds collapses to a single point.

Outputs:

- `results/drift/<run>_a<alpha>_b<beta>.json`: config, data sizes, leakage
  counts, reward normalisers, references, in-domain rewards, every run, and the summary.
- `results/drift/<run>_summary.csv`: one row per (alpha, beta, strategy).

## Reproduce

```bash
cd benchmark_pipeline

# 1. Data (public, no token) and embeddings (Qwen3-Embedding-0.6B)
python download_data.py
python generate_embeddings.py --device mps        # or cuda; cpu works but is slow

# 2. Full default run: 5 seeds, (1, 0) and (0.8, 0.2), all routers in drift.yaml
python run_drift.py

# Quick smoke: one seed, kNN and Elo, performance only
python run_drift.py --routers knnrouter,elorouter --seeds 1 --alpha 1 --beta 0 --run-name smoke

# References and trackers only (about one minute per seed)
python run_drift.py --routers none --run-name trackers

# Repo label rule for comparison, and the recurrence phase
python run_drift.py --label-rule repo --run-name drift_repo_labels
python run_drift.py --recurrence --run-name drift_recurrence

# Tests (synthetic, offline)
cd .. && python -m pytest tests/test_drift_stream.py tests/test_online_update.py
```

Useful flags: `--routers`, `--seeds N` (seeds 0..N-1), `--alpha/--beta` (a single
pair), `--window`, `--label-rule {cheapest,repo}`, `--recurrence`,
`--data-dir`, `--pool-dir`, `--out-dir`, `--run-name`, `--device`, `--verbose`.
Threads are pinned to 1 (BLAS environment variables and `torch.set_num_threads(1)`),
because results depend on the thread count.

## RESULTS

Hypothesis: learning from newly revealed outcomes improves reward over a frozen
warm-start router, and incremental updates approach full retraining at lower cost.
The results support improvement for kNN and MLP, but not a consistent Elo gain;
simple trackers outperform the library routers.

All tables report mean stream reward [bootstrap 95% CI over seeds], rounded to
four decimals, from the generated summary CSVs. A collapsed interval reflects
no variation across the evaluated seeds, not certainty about other datasets.
Window size is 100; retrain-all below is `retrain_all_R1`. Blocks preserve domain
boundaries; interleaved shuffles the same query union across domains. kNN and Elo
use five seeds (0–4), MLP three (0–2), performance only. There is no real-data MLP
run at (0.8, 0.2). Commands below run from the repository root with the default
config; they also produce the R5 and sliding-window results in the CSVs.

Library routers (winner-label kNN uses Euclidean distance):

**Blocks.** Sources: `full_knn_elo_summary.csv`, `full_mlp_summary.csv`.

| Router | (alpha, beta) | Static | Incremental | Retrain-all |
| --- | --- | --- | --- | --- |
| knnrouter | (1.0, 0.0) | 0.4272 [0.4272, 0.4272] | 0.4369 [0.4351, 0.4394] | 0.4369 [0.4351, 0.4394] |
| elorouter | (1.0, 0.0) | 0.4357 [0.4357, 0.4357] | 0.4355 [0.4352, 0.4357] | 0.4357 [0.4357, 0.4357] |
| knnrouter | (0.8, 0.2) | 0.3363 [0.3363, 0.3363] | 0.3424 [0.3408, 0.3445] | 0.3424 [0.3408, 0.3445] |
| elorouter | (0.8, 0.2) | 0.3444 [0.3444, 0.3444] | 0.3442 [0.3439, 0.3444] | 0.3444 [0.3444, 0.3444] |
| mlprouter | (1.0, 0.0) | 0.3957 [0.3842, 0.4097] | 0.4314 [0.4299, 0.4326] | 0.4294 [0.4275, 0.4311] |

```bash
python benchmark_pipeline/run_drift.py --routers knnrouter,elorouter --seeds 5 --run-name full_knn_elo
python benchmark_pipeline/run_drift.py --routers mlprouter --seeds 3 --alpha 1 --beta 0 --run-name full_mlp
```

**Interleaved.** Sources: `mix_knn_elo_interleaved_summary.csv`, `mix_mlp_interleaved_summary.csv`.

| Router | (alpha, beta) | Static | Incremental | Retrain-all |
| --- | --- | --- | --- | --- |
| knnrouter | (1.0, 0.0) | 0.4272 [0.4272, 0.4272] | 0.4383 [0.4357, 0.4408] | 0.4383 [0.4357, 0.4408] |
| elorouter | (1.0, 0.0) | 0.4357 [0.4357, 0.4357] | 0.4350 [0.4338, 0.4357] | 0.4357 [0.4357, 0.4357] |
| knnrouter | (0.8, 0.2) | 0.3363 [0.3363, 0.3363] | 0.3435 [0.3419, 0.3451] | 0.3435 [0.3419, 0.3451] |
| elorouter | (0.8, 0.2) | 0.3444 [0.3444, 0.3444] | 0.3439 [0.3429, 0.3444] | 0.3444 [0.3444, 0.3444] |
| mlprouter | (1.0, 0.0) | 0.3957 [0.3842, 0.4097] | 0.4304 [0.4271, 0.4355] | 0.4337 [0.4318, 0.4352] |

```bash
python benchmark_pipeline/run_drift.py --routers knnrouter,elorouter --seeds 5 --stream-mode interleaved --run-name mix_knn_elo
python benchmark_pipeline/run_drift.py --routers mlprouter --seeds 3 --alpha 1 --beta 0 --stream-mode interleaved --run-name mix_mlp
```

Incremental and retrain-all match exactly for kNN (unbounded memory, by
construction); knnreg has the same property. MLP and Elo are close but not
identical: MLP is 0.4314 vs 0.4294 on blocks, 0.4304 vs 0.4337 interleaved;
Elo incremental is 0.4350–0.4355 vs retrain-all 0.4357 at (1, 0).
Relative to global best fixed, adapting kNN/Elo trail by 0.040–0.043 at (1, 0)
and 0.017–0.019 at (0.8, 0.2). MLP incremental trails by 0.045–0.047 at
(1, 0), while MLP static trails by 0.083. These are descriptive comparisons
across the seed counts above.

Trackers and references (five seeds). Global best fixed and best fixed domain
are interleaved references; best fixed phase is the block reference. The global
fixed choice also equals tracker:static in both modes. Domain and phase
references differ because a block may contain multiple scenario labels.

**Blocks.** Source: `full_tracker_summary.csv`.

| Strategy | (1, 0) | (0.8, 0.2) |
| --- | --- | --- |
| ref:oracle | 0.7436 [0.7436, 0.7436] | 0.5822 [0.5822, 0.5822] |
| ref:best_fixed_phase | 0.5298 [0.5298, 0.5298] | 0.3812 [0.3812, 0.3812] |
| ref:largest_llm | 0.4368 [0.4368, 0.4368] | 0.2622 [0.2622, 0.2622] |
| ref:smallest_llm | 0.4064 [0.4064, 0.4064] | 0.3064 [0.3064, 0.3064] |
| tracker:static | 0.4783 [0.4783, 0.4783] | 0.3613 [0.3613, 0.3613] |
| tracker:retrain_all | 0.4783 [0.4783, 0.4783] | 0.3613 [0.3613, 0.3613] |
| tracker:g0.5 | 0.5212 [0.5195, 0.5233] | 0.3738 [0.3724, 0.3754] |
| tracker:g0.8 | 0.5169 [0.5154, 0.5182] | 0.3711 [0.3704, 0.3720] |
| tracker:g0.95 | 0.4949 [0.4935, 0.4964] | 0.3613 [0.3613, 0.3613] |

```bash
python benchmark_pipeline/run_drift.py --routers none --seeds 5 --run-name full_tracker
```

**Interleaved.** Source: `mix_knn_elo_interleaved_summary.csv`.

| Strategy | (1, 0) | (0.8, 0.2) |
| --- | --- | --- |
| ref:oracle | 0.7436 [0.7436, 0.7436] | 0.5822 [0.5822, 0.5822] |
| ref:largest_llm | 0.4368 [0.4368, 0.4368] | 0.2622 [0.2622, 0.2622] |
| ref:smallest_llm | 0.4064 [0.4064, 0.4064] | 0.3064 [0.3064, 0.3064] |
| ref:best_fixed | 0.4783 [0.4783, 0.4783] | 0.3613 [0.3613, 0.3613] |
| ref:best_fixed_domain | 0.5314 [0.5314, 0.5314] | 0.3815 [0.3815, 0.3815] |
| tracker:static | 0.4783 [0.4783, 0.4783] | 0.3613 [0.3613, 0.3613] |
| tracker:retrain_all | 0.4783 [0.4783, 0.4783] | 0.3613 [0.3613, 0.3613] |
| tracker:g0.5 | 0.4729 [0.4715, 0.4741] | 0.3580 [0.3566, 0.3591] |
| tracker:g0.8 | 0.4746 [0.4718, 0.4768] | 0.3611 [0.3608, 0.3613] |
| tracker:g0.95 | 0.4754 [0.4738, 0.4767] | 0.3613 [0.3613, 0.3613] |

```bash
python benchmark_pipeline/run_drift.py --routers knnrouter,elorouter --seeds 5 --stream-mode interleaved --run-name mix_knn_elo
```

On interleaved (1, 0), g0.8 and g0.95 are within 0.003–0.004 of best fixed;
tracker:static equals best fixed. On blocks, every tracker including static
beats every evaluated router, including knnreg, on mean stream reward at both
reward settings. Trackers therefore explain much of the apparent block
adaptation gain without query-dependent routing.

Reward-regression kNN (five seeds, cosine distance):

**Blocks.** Source: `full_knnreg_summary.csv`.

| (alpha, beta) | Static | Incremental | Retrain-all |
| --- | --- | --- | --- |
| (1.0, 0.0) | 0.4034 [0.4034, 0.4034] | 0.4612 [0.4586, 0.4636] | 0.4612 [0.4586, 0.4636] |
| (0.8, 0.2) | 0.3011 [0.3011, 0.3011] | 0.3424 [0.3410, 0.3438] | 0.3424 [0.3410, 0.3438] |

```bash
python benchmark_pipeline/run_drift.py --routers knnreg --seeds 5 --run-name full_knnreg
```

**Interleaved.** Source: `mix_knnreg_interleaved_summary.csv`.

| (alpha, beta) | Static | Incremental | Retrain-all |
| --- | --- | --- | --- |
| (1.0, 0.0) | 0.4034 [0.4034, 0.4034] | 0.4685 [0.4643, 0.4725] | 0.4685 [0.4643, 0.4725] |
| (0.8, 0.2) | 0.3011 [0.3011, 0.3011] | 0.3500 [0.3456, 0.3541] | 0.3500 [0.3456, 0.3541] |

```bash
python benchmark_pipeline/run_drift.py --routers knnreg --seeds 5 --stream-mode interleaved --run-name mix_knnreg
```

On interleaved, regression gains +0.0302 at (1, 0) and +0.0065 at (0.8, 0.2)
over winner-label kNN incremental, but still trails best fixed by 0.0098 and
0.0113. On blocks the gain is +0.0243 at (1, 0); at four decimals there is
no difference at (0.8, 0.2). Regression static (0.4034) is worse than kNN
static (0.4272) at (1, 0). This comparison changes both the retained feedback
and cosine versus Euclidean distance; it does not isolate a label effect.

Label-rule sensitivity, blocks, (1, 0), **one seed** (collapsed seed CIs).
Sources: `repo_labels_knn_summary.csv`, `smoke_real_summary.csv`.

| Label rule | Static | Incremental | Retrain-all |
| --- | --- | --- | --- |
| repo | 0.4058 [0.4058, 0.4058] | 0.4007 [0.4007, 0.4007] | 0.4007 [0.4007, 0.4007] |
| cheapest | 0.4272 [0.4272, 0.4272] | 0.4347 [0.4347, 0.4347] | 0.4347 [0.4347, 0.4347] |

```bash
python benchmark_pipeline/run_drift.py --routers knnrouter --seeds 1 --alpha 1 --beta 0 --label-rule repo --run-name repo_labels_knn
python benchmark_pipeline/run_drift.py --routers knnrouter,elorouter --seeds 1 --alpha 1 --beta 0 --run-name smoke_real
```

Under the repo rule, adapting hurts: 0.4058 static falls to 0.4007, whereas
cheapest-wins static is 0.4272. This single-seed comparison is not the
five-seed estimate above. Raw-score top ties affect 93.54% of warm-start
queries and 86.56% of the full stream; ties are common but not universally
above 90%. These rates describe input scores, rather than a seed CI.

Per-window update seconds [95% CI over seeds]; timings include windows with
an update (R1). Sources are the library-router CSVs above.

**Blocks.**

| Router | alpha | Incremental seconds | Retrain-all seconds | Ratio of means |
| --- | --- | --- | --- | --- |
| knnrouter | 1.0 | 0.0131 [0.0100, 0.0170] | 0.6749 [0.5467, 0.7975] | 51.4x |
| knnrouter | 0.8 | 0.0150 [0.0132, 0.0165] | 0.7309 [0.6928, 0.7713] | 48.6x |
| mlprouter | 1.0 | 0.0419 [0.0375, 0.0449] | 23.1825 [21.7833, 24.2905] | 553.5x |

```bash
python benchmark_pipeline/run_drift.py --routers knnrouter,elorouter --seeds 5 --run-name full_knn_elo
python benchmark_pipeline/run_drift.py --routers mlprouter --seeds 3 --alpha 1 --beta 0 --run-name full_mlp
```

**Interleaved.**

| Router | alpha | Incremental seconds | Retrain-all seconds | Ratio of means |
| --- | --- | --- | --- | --- |
| knnrouter | 1.0 | 0.0106 [0.0098, 0.0113] | 0.6189 [0.6058, 0.6354] | 58.6x |
| knnrouter | 0.8 | 0.0134 [0.0110, 0.0157] | 0.7445 [0.6957, 0.8031] | 55.7x |
| mlprouter | 1.0 | 0.0449 [0.0396, 0.0534] | 21.4532 [20.7044, 22.1254] | 477.7x |

```bash
python benchmark_pipeline/run_drift.py --routers knnrouter,elorouter --seeds 5 --stream-mode interleaved --run-name mix_knn_elo
python benchmark_pipeline/run_drift.py --routers mlprouter --seeds 3 --alpha 1 --beta 0 --stream-mode interleaved --run-name mix_mlp
```

kNN updates take about 0.011–0.015 seconds versus 0.62–0.74 seconds for
retrain-all (about 49–59x in these CSVs). MLP takes about 0.04 seconds versus
21–23 seconds (about 478–554x). The full default configuration is expensive:
interleaved MLP retrain_all_R1 alone implies about 2.7 hours for five seeds and two
reward settings, extrapolating its measured per-window mean over the default
windows; the (0.8, 0.2) MLP run has not been measured. MF and SVM have not been
run on real data. References and trackers alone measured about one minute
per seed; update seconds exclude prediction, evaluation and startup.

## Limitations

- **Small held-out sets.** P2 has 127 held-out queries and P3 has 161, so
  per-phase held-out differences of a few points are within noise. Read the
  intervals over queries before drawing conclusions.
- **Full-information feedback only.** After each window the outcomes of all 18
  models are revealed, which a deployed router never sees. Partial (bandit)
  feedback, where only the chosen model's outcome is observed, is not simulated.
- Data, embeddings and results are generated locally into the git-ignored
  `data/` and `results/` folders.
- **Ties dominate the labels.** Many queries have more than one
  maximum-reward model (93.54% of warm start and 86.56% of the full stream at beta = 0),
  so the tie-break rule decides most training labels. The Elo trainer's battles
  count tied models as losers, so Elo's global ranking mostly reflects the
  tie-break (cheapest model under `cheapest`, file order under `repo`) rather
  than mean reward. Compare `--label-rule repo` before reading Elo results.
  Because the cheapest tie-break already favours cheap models, the labels at
  (0.8, 0.2) differ from those at (1, 0) on only a small share of queries.
- The reward normalisers come from the warm start, so stream rewards can fall
  outside [-beta, alpha] when a new scenario has costs or scores outside the
  warm-start range.
- The adaptation delay is resolved to one window (100 queries) and depends on
  the in-domain router, which is trained on at most about 1300 queries.
- Block phase order is fixed (P0 to P3). Other block orders are not evaluated.

## Reward-regression kNN

`--routers knnreg` runs `knnreg:static`, `knnreg:incremental` and
`knnreg:retrain_all_R1`. This estimator operates on precomputed embeddings
inside the runner; it does not change the library routers. It finds cosine
neighbours using the existing kNN `n_neighbors` hyperparameter (default 5),
averages each model's normalised reward over those neighbours, and selects
the highest predicted reward, breaking ties by lower warm-start mean cost.
All per-model rewards are retained under full-information feedback, rather
than reduced to winner labels. Static uses only warm-start memory; incremental
appends each revealed window; retrain-all rebuilds memory from all seen ids.
The same windows, fixed reward normalisers and held-out checkpoints apply.

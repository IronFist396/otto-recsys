# OTTO Hybrid-Retrieval Recommender: Build Plan

> **Goal:** one version, built once, designed to score as high as practical on free Kaggle hardware.
> **Status:** design frozen. **Stage 1 done (2026-12-13)**: split and evaluator verified on Kaggle, B0 = 0.0113, B1 = 0.4841. **Stage 2 done (2026-12-14)**: all 10 matrices built on Kaggle CPU in 1.64 h, peak RSS 9 GB. **Stage 3 done (2026-12-14): GO.** R0 = 0.5662 local (clicks 0.5250 / carts 0.4082 / orders 0.6521). Candidate recall ceiling: @50 0.6061, @100 0.6242 (orders@100 0.6955). **Stage 4 done (2026-12-14)**: 61 features; training sets per fold: clicks 0.92M rows, carts 2.86M, orders 2.69M (38.6 min, peak 8.6 GB). **Stage 4 rerun + Stage 5 done (2026-12-14)**: all-negatives training sets (clicks 7.9M / carts 11.0M / orders 6.6M rows per fold). **Rankers OOF = 0.58203** (clicks 0.5441 / carts 0.4300 / orders 0.6644), +0.0158 over R0; folds 0.5819 / 0.5821. Stage 8 inference written and tested (`notebooks/07_test_inference.ipynb`); run pending. Then stage 6 transformer (and rerun 03→05→07).
> **Effort:** ~15 full-time days (3–4 weeks part-time) · **Compute:** Kaggle CPU notebooks + ~12–15 GPU-hours.

---

## 0. Rules for whoever builds this (human or Claude Code)

1. **One version.** Build exactly the design in Section 3, in the order in Section 5. No alternative designs, no tuning sweeps, no extras. An idea outside scope goes to Section 10 ("Not doing") in one line.
2. **Every number comes from the local validation split** and is appended to `experiments/log.csv` by code. No hand-typed numbers.
3. **Leakage is the main silent failure** (Section 7). **Memory is the main loud failure**: Polars only for big frames, int32/uint8/float32 dtypes, chunk anything that scales with sessions × candidates.
4. **Each stage has an acceptance check.** Don't start a stage until the previous one passes.
5. **Develop locally on the 1% dev sample** written by notebook 01 (`dev/`), and run at full scale only on Kaggle.

---

## 1. Problem

### 1.1 Data (verified against https://github.com/otto-de/recsys-dataset)
- **Train:** 12,899,779 sessions · 1,855,603 items · 216,716,096 events (4 weeks; 194.7M clicks, 16.9M carts, 5.1M orders).
- **Test:** 1,671,803 sessions (the following week), each truncated at a random point.
- Event = `session`, `aid`, `ts`, `type` ∈ {clicks, carts, orders}. Raw JSONL `ts` is **milliseconds**. We store **seconds** (int32).
- No item metadata, so this is pure behavioural modelling. Train and test sessions are disjoint.

### 1.2 Task and metric (verified against the official `src/evaluate.py`)
For each test session, predict up to 20 aids for each of clicks / carts / orders.

```
score = 0.10·R_clicks + 0.30·R_carts + 0.60·R_orders
R_t   = Σ_s |top20_s,t ∩ GT_s,t| / Σ_s min(20, |GT_s,t|)      (sessions with empty GT_s,t skipped)
```
- clicks GT = the *first click after* the cut (one aid); carts / orders GT = *all* aids carted / ordered after the cut.
- Edge cases copied from the official code: duplicate predictions count once; a missing or empty prediction scores 0; a clicks label of aid `0` is skipped (`if labels['clicks']` is falsy).

### 1.3 Internal calibration only (not for the resume)
| Reference | Score |
|---|---|
| Rule-based co-visitation rerank (Chris Deotte's public notebook) | LB 0.575 (≈0.56 local) |
| Strong single GBT ranker (3rd-place team member) | CV 0.5917 = clicks 0.5621 / carts 0.4438 / orders 0.6706 → LB 0.6028 |
| Best known (1st place, 9-model ensemble) | ≈0.605 |

Local CV runs ≈0.01 below LB. **Our expected result: ≈0.585–0.59 local (≈0.595–0.60 LB).** These are estimates.

---

## 2. Data sources on Kaggle

- **Preferred input:** Radek Osmulski's *"Otto Full Optimized Memory Footprint"* dataset (`radek1/otto-full-optimized-memory-footprint`): `train.parquet` and `test.parquet`.
- **Fallback:** the competition data (`otto-recommender-system`: `train.jsonl`, `test.jsonl`), which notebook 01 converts in chunks.
- **Attach exactly one of the two.** Do *not* attach Radek's "local validation" dataset: we build our own split with the official logic.
- `otto.io` detects the ts unit (ms → s) and normalises dtypes either way.
- **Chaining:** each notebook's `/kaggle/working` output is attached to the next notebook via *Add Input → Notebook Output*. The output cap is ~20 GB per notebook, so write Parquet with zstd.

---

## 3. The design (frozen)

```
history + 5 co-visitation matrices + Transformer retrieval + popular fill
      → ≤100 candidates per session per target  (rank fusion of sources)
      → ~55 features
      → 3 × LightGBM LambdaRank (clicks, carts, orders), 2-fold on the validation week
      → top-20 per target
```

### 3.1 Local validation split (the official `testset.py` logic, `--days 7`)
- `split_ts = max_ts − 7 days`.
- **Sessions whose first event > `split_ts`** → test sessions. **All other sessions** → `val_train`, trimmed to events `< split_ts` and kept only if they have ≥ 2 events.
- Test sessions: drop events whose aid is not in `val_train`, then keep sessions with ≥ 2 events.
- For each test session with n events, draw the cut `k ~ Uniform{1, …, n−1}` (seed 42). The prefix (events `0..k−1`) is `val_test`, and the events from `k` onward give the labels.
- **Folds:** `val_test` sessions are randomly split 50/50 into fold 0 and fold 1 (seed 42). A ranker trains on one fold and is evaluated on the other, and vice versa. **All reported ranker numbers are out-of-fold over the whole validation week.**

### 3.2 Co-visitation matrices (5)
Common rules: use each session's last 30 events, and deduplicate *pairs* within a session as Chris does: `(session, x, y, type_y)` for M1, `(session, x, y)` otherwise (M3 keeps the latest `ts_x`). Time windows are strict (`<`). Keep the **top-20 `aid_y` per `aid_x`**, breaking ties by the smaller `aid_y`. Implemented in `otto/covisit.py` and tested against a brute-force reference. Build each matrix twice: **val** (from `val_train ∪ val_test`) and **full** (from `train ∪ test`).

| ID | Name | Pairs | Window | Weight | Direction |
|---|---|---|---|---|---|
| M1 | carts-orders | all types | \|Δt\| ≤ 24 h | `{click:1, cart:6, order:3}[type_y]` | symmetric |
| M2 | buy2buy | carts + orders only | \|Δt\| ≤ 14 d | 1 | symmetric |
| M3 | clicks (time-weighted) | all types | \|Δt\| ≤ 24 h | `1 + 3·(ts − ts_min)/(ts_max − ts_min)` | symmetric |
| M4 | next-item | consecutive events (consecutive repeats removed), y at 1–3 steps after x | — | `1 / step` | x → y only |
| M5 | click→buy | x a click, y a cart/order, `ts_y ≥ ts_x` | ≤ 24 h | 1 | x → y only |

M1–M3 follow Chris Deotte's public notebook. M4 and M5 add sequence and intent, which symmetric counts miss.

**Implementation:** Polars with chunking by `aid_x % n_parts`. Use the GPU (cuDF) if it is available on the Kaggle GPU image; check at the start of notebook 02.

### 3.3 Transformer retrieval (SASRec-style)
- **Vocabulary:** items with ≥ 5 interactions in the build window. Other items map to an OOV token.
- **Input:** the last 50 events (aid embedding + event-type embedding + position embedding). 2 blocks, 2 heads, d = 128, causal attention.
- **Objective:** predict the next aid at every position, using sampled softmax with in-batch plus popularity-sampled negatives (with logQ correction).
- **Training:** 1–2 epochs, fp16, one T4. Train twice: **val** (on `val_train ∪ val_test` prefixes) and **full** (on `train ∪ test`).
- **Outputs:**
  1. The top-50 aids per session (batched GPU matmul over the vocabulary) become a candidate source.
  2. The dot-product score of the session vector with each candidate becomes a feature.
- **Keep rule:** keep it only if the OOF weighted score improves by ≥ 0.002. Either way it is reported in the results table.

### 3.4 Candidates (per target, N = 100)
| Target | Sources |
|---|---|
| clicks | history (recency-weighted), M4 and M3 from the last 3 aids, M1 from all session aids, transformer top-50, popular (target week) |
| carts | history (type × recency), M1 from all session aids, M5 from clicked aids, M2 from cart/order aids, M3 from the last 3 aids, transformer top-50, popular |
| orders | history (type × recency), M2 from cart/order aids, M1 from all session aids, M5 from clicked aids, transformer top-50, popular |

- **Fusion:** reciprocal-rank sum across sources (`Σ 1/(60 + rank_in_source)`) → keep the top 100.
- Per-source ranks and scores are kept as features.
- **Measure candidate recall at 20, 50 and 100 per target.**

### 3.5 Features (~55, float32, computed only from data visible before the cut)
- **Session (7):** length, unique aids, number of clicks / carts / orders, duration (seconds), hour of the last event.
- **Item (14):** per-week average counts by type over the history weeks (3); counts in the visible target week (3) and in the last history week (3); events in the last 24 h; cart rate; order rate; distinct sessions in the target week; trend = target-week events / weekly history average. "History" means `val_train` for validation and `train` for test, and the "target week" is the visible prefixes. Per-week averages keep the scale the same, since validation has 3 history weeks and test has 4.
- **Session × item, history (9):** in-session flag; clicks / carts / orders on this aid; events since last seen; seconds since last seen; recency-weighted interaction sum (log-spaced weights); type-weighted sum; "carted but not ordered" flag.
- **Session × item, co-visitation (5 matrices × 4 = 20):** for each matrix, the sum and max of the *normalised* weight (w / top weight of the source aid) from all session aids, the weight from the last aid, and a recency-weighted sum. Normalising keeps the scale equal between the validation and full matrices.
- **Candidate / retrieval (11):** fused-rank position, RRF score, number of sources, source bitmask, and the rank in each source (history, M1–M5 sources, R0). The transformer score and rank are added in stage 7.

Missing values are filled with sentinel values (−1, or a large number for "time since").

### 3.6 Rankers
- LightGBM `lambdarank`, one model per target × 2 folds = 6 models.
- **Parameters** (fixed, no sweeps): `learning_rate 0.05, num_leaves 127, min_data_in_leaf 100, feature_fraction 0.8, bagging_fraction 0.8, bagging_freq 1, lambdarank_truncation_level 20, eval_at 20, num_boost_round 2000, early_stopping 100` (on 10% of the *training* fold's sessions), `seed 42`.
- **Training rows:**
  - drop sessions with no positive among their candidates
  - keep **all** negatives (the full 100-candidate list). The 1st-place rates (5% / 25% / 40%) were built for about 1,200 candidates. With our 100 they left about 5 negatives per clicks session, and the clicks ranker fell below R0 on the dev sample: 0.343 vs 0.411, while all negatives gave 0.418.
  - clicks: sample 15% of sessions to bound size (≈8M rows per fold; carts ≈11M, orders ≈6.5M)
- Rows sorted by session; `group` = rows per session.
- **Test predictions:** average the two fold models' scores, then take the top 20.

---

## 4. Repo layout

```
RecSys/                          (GitHub repo; Kaggle installs it with pip install git+https://github.com/<user>/<repo>)
├── PLAN.md
├── pyproject.toml               # package "otto" (src layout): polars, numpy, pyarrow, psutil
├── src/otto/
│   ├── config.py                # all constants (days, seeds, weights, top-K, N, sampling rates)
│   ├── utils.py                 # timer, RAM logging, experiment logger
│   ├── io.py                    # find inputs, load/normalise events, JSONL→Parquet
│   ├── split.py                 # official-logic local split + folds + dev sample
│   ├── evaluate.py              # official-equivalent recall@20 (Polars)
│   ├── baselines.py             # popularity, session history
│   ├── covisit.py               # stage 2
│   ├── rules.py                 # stage 3 (R0)
│   ├── candidates.py            # stage 4
│   ├── features.py, labels.py   # stage 5
│   ├── ranker.py                # stage 6
│   ├── transformer.py           # stage 7
│   └── infer.py                 # stage 8
├── notebooks/                   # thin Kaggle notebooks; one per stage
├── scripts/report_metrics.py    # stage 9
├── experiments/log.csv          # copied back from Kaggle outputs
└── tests/                       # evaluator and split tested against ports of the official code
```

---

## 5. Build order, compute and acceptance checks

| # | Notebook | HW | What it does | Acceptance check |
|---|---|---|---|---|
| 1 | `01_data_split_baselines` | CPU | Normalise train/test → local split → folds → evaluator cross-check against the official code → B0 popularity, B1 history baselines → 1% dev sample | ≈1.7–1.8M `val_test` sessions; no session in both `val_train` and `val_test`; our evaluator = official to 1e-9; B1 ≫ B0 |
| 2 | `02_covisit` | GPU (or CPU) | M1–M5, val + full | Unit tests on toy sessions; ≤ 20 neighbours per aid; runtime logged |
| 3 | `03_rules_candidates` | CPU | R0 rules (Chris-style) → candidates (3 targets) → recall@{20,50,100} | **Go/no-go:** R0 ≈ 0.555–0.57 local. Candidate recall@100 > R0 recall for each target |
| 4 | `04_training_sets` | CPU | Item features (val + full); labels; sampled training sets with features per target × fold. Full-candidate features are NOT stored (>100 GB); stage 5 computes them in chunks | No NaNs; feature tests (brute force + leakage) pass |
| 5 | `05_rankers` | CPU | 6 models, OOF evaluation, feature importance | OOF weighted score > R0 by a clear margin (expected ≈ 0.578–0.583) |
| 6 | `06_transformer` | GPU | SASRec val + full → top-50 candidates + scores | Transformer recall@50 logged |
| 7 | rerun 03 → 05 with the transformer on | CPU | — | Keep the transformer only if OOF improves by ≥ +0.002 |
| 8 | `07_test_inference` | CPU | Full matrices, candidates, features in 100k-session chunks → 2-fold average → `submission.csv` | 3 × 1,671,803 rows, ≤ 20 aids each, fits in 12 h; late submission if the competition accepts it |
| 9 | README + `report_metrics.py` | local | Results table and resume numbers | Every number regenerates from saved outputs |

**Results table (5 rows):** B0/B1 baselines · R0 rules · candidate recall@100 · rankers without transformer · final.

**GPU budget:** matrices ~5–8 h + transformer ~6 h ≈ 12–15 h, which fits one week of Kaggle quota (check the quota in your account settings). **12-hour session limit:** split any stage that risks it, and cache intermediates as notebook outputs.

---

## 6. Memory rules
- `session`, `aid`, `ts` as int32 (seconds); `type` as uint8 (0 = click, 1 = cart, 2 = order); features as float32.
- Never load JSONL with pandas. Never materialise full-test candidates × features: process 100k-session chunks.
- `del` + `gc.collect()` between steps; log RAM at stage boundaries (`otto.utils.log_mem`).

---

## 7. Leakage rules
1. `val_labels` is used **only** for labels and evaluation. It is never used for matrices, popularity, features or transformer training.
2. Val matrices, item features and the val transformer use `val_train ∪ val_test` prefixes only. Full versions use `train ∪ test`.
3. A ranker never sees its evaluation fold, and early stopping uses a slice of the *training* fold.
4. All time windows are in seconds.
5. `tests/test_no_leakage.py`: for sampled sessions, every event feeding their features has `ts ≤` the session's cut ts.

---

## 8. Resume metrics (choose the framing at the end; all regenerate from `report_metrics.py`)
- **Orders recall@20** → "surfaces ~K in L future purchases in a top-20 list from 1.8M products".
- **Lift** of the final model over the rules baseline (R0) and over popularity (B0).
- **Retrieval coverage:** orders candidate recall@100 → "top-100 candidates keep Y% of purchases (99.99% of catalogue pruned)".
- **Scale:** 217M events / 12.9M sessions / 1.8M items on free Kaggle hardware.
- **Kaggle private LB** score of a late submission (if accepted).

---

## 9. Risks
| Risk | Mitigation |
|---|---|
| OOM in co-visitation | More `n_parts`, the last-30 cap, GPU cuDF |
| R0 outside 0.555–0.57 | Stop. Check the split, the ts units, the evaluator |
| Ranker doesn't beat R0 | Check label alignment, group sorting, fold leakage, the candidate recall ceiling |
| Transformer adds nothing | It stays out of the final model (≥ +0.002 rule); its row stays in the table |
| Kaggle 12 h / 20 GB limits | More notebooks, zstd Parquet, only the needed columns |

---

## 10. Not doing
word2vec / MF embeddings (the transformer covers it) · cart-score stacking into orders · classifier-vs-ranker comparison · Optuna / ensembles beyond the 2-fold average · more than 5 matrices · serving API / dashboards / MLflow / Docker.

---

## 11. References
- Dataset and official scripts: https://github.com/otto-de/recsys-dataset
- Competition: https://www.kaggle.com/competitions/otto-recommender-system
- Chris Deotte: https://github.com/cdeotte/Kaggle-OTTO-Comp (public notebook: "Candidate ReRank Model – [LB 0.575]")
- Theo Viel: https://github.com/TheoViel/kaggle_otto_rs
- Benny Schifferer: https://github.com/bschifferer/Kaggle-Otto-Comp
- Top-solution summary (Chinese): https://lukan217.github.io/2023/02/12/Kaggle%20Otto%E6%8E%A8%E8%8D%90%E7%B3%BB%E7%BB%9F%E6%AF%94%E8%B5%9BTOP%E6%96%B9%E6%A1%88%E6%80%BB%E7%BB%93/
- TRON (OTTO's session Transformer, RecSys 2023): https://arxiv.org/abs/2307.14906
- SASRec: Kang & McAuley, "Self-Attentive Sequential Recommendation" (ICDM 2018)

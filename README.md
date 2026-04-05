# Retention Architect — HackNU 2026

**Predictive churn classification system with explainability and intervention strategy.**

---

## Quick Start

```bash
cd /home/crazynodota/Documents/higsfiledML

# Install dependencies (once)
pip3 install --break-system-packages pandas scikit-learn xgboost lightgbm shap matplotlib seaborn pyarrow

# Best model (V3 — hierarchical + temporal decay) ~25 min
python3 src/v3_pipeline.py

# Full pipeline with EDA, explainability, and strategy
bash src/run_pipeline.sh        # V1 pipeline (~20 min)
python3 src/v2_pipeline.py      # V2 flat improved (~15 min)
python3 src/v3_pipeline.py      # V3 hierarchical (~25 min) ← BEST
```

**Python >= 3.10 required.**

---

## Problem Statement

Predict subscription status after 1 month based on first 14 days of activity:

| Label | Meaning |
|---|---|
| `not_churned` | User kept subscription |
| `vol_churn` | Voluntary churn — user chose to cancel |
| `invol_churn` | Involuntary churn — payment failure / insufficient funds |

**Train:** 90,000 users · 28.5M generation events · 96k purchases · 178k transaction attempts  
**Test:** 7,000 users (OOT — different time period)  
**Metric:** weighted_f1_score

---

## Model Evolution

| Version | Architecture | Weighted F1 | Macro F1 | Key Changes |
|---|---|---|---|---|
| V1 | LightGBM + XGBoost → LR stack | 0.530 | 0.527 | Baseline |
| V2 | LightGBM + XGBoost → LR stack | 0.550 | 0.532 | +NSFW rate, +purchase types, +card features |
| **V3** | **Hierarchical (churn/not → vol/invol) + flat → LR meta** | **0.635** | **0.605** | **+engagement decay, +target encoding, +hierarchical** |

### V3 Architecture (Best)

```
                              ┌──── LightGBM ─── p(churn) ────┐
  Model A (churn vs not)  ────┤                                 ├── Hierarchical
                              └──── XGBoost  ─── p(churn) ────┘   probabilities
                                                                      │
                              ┌──── LightGBM ─── p(vol|churn) ┐     │
  Model B (vol vs invol)  ────┤                                 ├─────┤
    (trained on churners)     └──── XGBoost  ─── p(vol|churn) ┘     │
                                                                      │
                              ┌──── LightGBM ─── p(3-class) ──┐     │
  Model C (flat 3-class)  ────┤                                 ├─────┤
                              └──── XGBoost  ─── p(3-class) ──┘     │
                                                                      ▼
                                                              LogisticRegression
                                                                meta-learner
                                                                      │
                                                              ┌───────┴───────┐
                                                              │  Final 3-class│
                                                              │  predictions  │
                                                              └───────────────┘
```

### V3 Per-Class Performance

| Class | Precision | Recall | F1 |
|---|---|---|---|
| invol_churn | 0.58 | 0.59 | 0.58 |
| not_churned | 0.73 | 0.72 | 0.72 |
| vol_churn | 0.50 | 0.52 | 0.51 |

Model B (vol vs invol among churners) achieves F1 = **0.71**, showing that these churn types ARE separable with the right features.

---

## Key Data Insights & Churn Drivers

### 1. Voluntary Churn — The "Binge & Quit" Pattern

**vol_churn users are paradoxically the MOST active:**

| Metric | not_churned | vol_churn | invol_churn |
|---|---|---|---|
| Avg generations (14d) | 274 | **453** | 332 |
| Avg week 1 gens | 153 | **323** | 215 |
| Avg week 2 gens | 110 | **97** (↓70%) | 105 |
| NSFW rate | 3.4% | **7.5%** | 4.7% |
| Credits consumed | 43k | **92k** | 69k |

**Root causes:**
- Users who generate heavily in week 1 then drop off sharply are "binge users" — they exhaust the novelty or hit creative limits, then cancel
- **NSFW generation rate is 2.2x higher** for vol_churn (7.5% vs 3.4%). Users generating NSFW content hit moderation walls (status=nsfw) and leave frustrated
- Users who ONLY used week 1 have 34% vol_churn rate vs 20% for users active both weeks
- Users who did subscription updates (changed plan) have 2x the vol_churn rate — these are users who tried a downgrade before fully cancelling

**Recommended interventions for voluntary churn:**
1. **"Binge Detector" alert** — if a user generates >200 items in week 1 but <50 in days 8-10, trigger a personalized "discover more" nudge with advanced features they haven't tried
2. **Content diversity nudge** — users stuck on one generation type are more likely to churn. Suggest new model types ("Try our new video model!")
3. **NSFW-to-moderation pipeline** — users hitting NSFW blocks are frustrated. Offer clear guidelines + adult content tiers if commercially viable
4. **"Creator showcase"** — weekly email showing what power users create. Addresses the "I've seen everything" fatigue
5. **Discount ladder** for subscription updaters — users who downgrade get a 30% retention discount at cancellation

### 2. Involuntary Churn — Payment Friction

**Key payment signals:**

| Signal | invol_churn | not_churned |
|---|---|---|
| Prepaid card users | **42.7%** churn rate | 24.5% |
| Card declined rate | Highest | Lowest |
| Geo mismatch (card ≠ billing) | Higher | Lower |

The 81,674 failed transactions in the dataset are unlinkable to specific users (they don't appear in the purchases table), but card characteristics from successful transactions still predict involuntary churn strongly.

**Recommended interventions for involuntary churn:**
1. **Pre-renewal card health check** — 3 days before billing, run a $0 authorization to detect stale/blocked cards. Prompt update if it fails
2. **Smart retry with exponential backoff** — retry at T+6h, T+24h, T+72h with different amounts (some banks decline above thresholds)
3. **Prepaid card users**: flag at signup and offer to add a backup payment method
4. **Geo-mismatch detection** — if card_country ≠ billing_country, proactively verify payment method and suggest local alternatives
5. **Dunning email sequence** — "Your subscription couldn't be renewed" → "Update your card" → "Last chance: 7-day grace period"
6. **Alternative payment methods** — users in high-churn countries should be offered PayPal, bank transfer, or local payment options

### 3. Country is the #1 Predictor

Country (target-encoded) is the single most important feature. This reflects:
- Payment infrastructure quality varies by country (affects invol_churn)
- Purchasing power / perceived value varies (affects vol_churn)
- Different user acquisition channels by geography

**Action:** Segment retention strategy by country tier. High-churn countries need localized payment options and pricing.

---

## Feature Engineering (90 features)

### Profile (3)
- `plan_tier` — subscription tier (ordinal 0-3)
- `country_code` — label-encoded
- `country_code_te` — target-encoded churn rate (OOF to prevent leakage)

### Engagement (45+ features from 28M rows)
| Feature | Signal |
|---|---|
| `n_gens`, `log_n_gens` | Overall activity volume |
| `completion_rate`, `failure_rate` | Product quality signal |
| `nsfw_rate`, `nsfw_w1_rate`, `nsfw_w2_rate` | Content policy friction |
| `video_ratio` | Product depth / exploration |
| `credit_sum`, `credit_mean` | Monetization depth |
| `active_span_days` | How long user stayed active |
| `dow_entropy` | Usage regularity (low = sporadic) |
| `n_week1`, `n_week2`, `week2_over_week1` | **Engagement decay** |
| `only_week1` | **Binge-and-quit flag** |
| `day1_3_ratio`, `day12_14_ratio` | **Early vs late activity** |
| `early_late_ratio` | **Activity front-loading** |
| `proc_sec_mean`, `proc_sec_max` | Generation processing time |
| `dur_mean`, `dur_max` | Video duration characteristics |

### Payment (20)
| Feature | Signal |
|---|---|
| `n_purchases`, `total_spend` | Purchase volume |
| `has_credits`, `has_upsell`, `has_sub_update` | Engagement depth flags |
| `card_prepaid_rate`, `is_prepaid_any` | **Strong invol_churn predictor** |
| `card_debit_rate`, `card_credit_rate` | Payment method type |
| `cvc_pass_rate`, `cvc_np_rate` | Card verification quality |
| `geo_mismatch_rate` | Card/billing country mismatch |
| `is_3ds_rate` | 3D Secure usage |
| `brand_visa`, `brand_mc`, `brand_amex` | Card brand mix |

### Onboarding Quiz (15)
| Feature | Signal |
|---|---|
| `quiz_fill_count` | Engagement with onboarding |
| `experience_num` | Beginner → Expert ordinal |
| `team_size_num`, `is_solo` | Solo users churn more |
| `frustration_grp` | Self-reported pain points |
| `source_grp` | Acquisition channel |
| `usage_plan_cat` | Intended use case |
| `has_*` flags | Which quiz fields were filled |

---

## Output Files

```
output/
├── predictions/
│   ├── submission_v3.csv          ← FINAL SUBMISSION (user_id + churn_status)
│   ├── v3_test_predictions.csv    — with probabilities per class
│   ├── v2_test_predictions.csv    — V2 predictions
│   ├── test_predictions.csv       — V1 predictions
│   └── test_explanations.csv      — V1 SHAP explanations per user
├── plots/
│   ├── 01..10_*.png               — EDA plots
│   ├── 11..15_*.png               — SHAP + strategy plots
│   ├── v3_confusion_matrix.png    — V3 model confusion matrix
│   ├── v3_feature_importance.png  — V3 feature importance chart
│   └── v2_*.png                   — V2 model plots
├── models_v3/
│   ├── models.pkl                 — all 6 base models + meta-learner
│   ├── le_target.pkl              — target label encoder
│   └── feat_cols.pkl              — feature column names
├── models/                        — V1 models
├── models_v2/                     — V2 models
├── reports/
│   ├── strategy_report.csv        — V1 user-level action plan
│   └── intervention_matrix.csv    — V1 intervention table
└── train/test_features.parquet    — V1 feature matrices
```

---

## How to Run Each Component

```bash
# EDA only (generates 10 plots)
python3 src/01_eda.py

# V1 pipeline (EDA → Features → Model → SHAP → Strategy)
bash src/run_pipeline.sh

# V2 pipeline (improved features, flat model)
python3 src/v2_pipeline.py

# V3 pipeline (hierarchical model — BEST)
python3 src/v3_pipeline.py

# V1 explainability (SHAP per-user reasons)
python3 src/04_explainability.py

# V1 strategy (intervention recommendations)
python3 src/05_strategy.py
```

---

## Technical Notes

- **28M generation rows** are streamed in 2M-row chunks. Peak memory: ~3-4 GB
- **Target encoding** for country uses 5-fold OOF split to prevent data leakage
- **Sample weights** are inversely proportional to class frequency (balanced)
- **Timestamps** are in year 1067 (anonymization). Only relative deltas are used
- **Hierarchical model** works better because vol/invol churn are driven by fundamentally different feature sets — engagement for voluntary, payment health for involuntary
- **OOT test set** may have different class distribution. Model is robust to this via balanced training

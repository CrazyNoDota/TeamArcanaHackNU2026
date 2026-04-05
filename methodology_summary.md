# Methodology Summary — Retention Architect (HackNU 2026)
**Team: Arcana**

---

## Problem

Predict subscription outcome for Higgsfield AI users after their first month, using only first-14-day behavioral signals. Three classes: `not_churned`, `vol_churn` (user chose to leave), `invol_churn` (payment failure). Metric: **weighted F1**.

---

## Data

| Table | Rows | Key Information |
|---|---|---|
| users | 90 000 (train) / 7 000 (test) | Target label |
| properties | 90 000 | Subscription plan, country, start date |
| quizzes | 90 000 | Onboarding survey (source, frustration, experience) |
| purchases | 96 424 | Successful payments, purchase types |
| transaction_attempts | 178 098 | All payment attempts including failed; card metadata |
| generations | 28.5 M | Every AI generation event in first 14 days |

**Key data note:** Failed transaction attempts (81 674 rows) have no `user_id` linkage — they only appear in `transaction_attempts`, not `purchases`. Card metadata is only recoverable for users with at least one successful transaction.

---

## Feature Engineering (90 features)

**Three main feature blocks:**

### 1. Engagement features (from 28.5M generation rows, streamed in 2M-row chunks)
- Total generations, completion/failure/NSFW rates
- **Temporal decay**: week-1 vs week-2 activity, `early_late_ratio`, `only_week1` flag
- Video ratio, generation type diversity, active span days
- Day-of-week entropy (usage regularity)
- Log-transformed counts for skewed distributions

### 2. Payment features
- Purchase counts and spend by type (subscription, credits, upsell)
- Card metadata: prepaid flag, funding type, geo-mismatch rate, CVC pass rate, 3DS rate

### 3. Onboarding / profile features
- Country (label-encoded + OOF target-encoded to capture churn rate by geography)
- Quiz responses: experience level, team size, frustration category, source channel
- Null-indicators for each quiz field (missingness is itself informative)

---

## Model Architecture — V3 (Best)

**Hierarchical stacking with 6 models + meta-learner:**

```
Model A  LightGBM + XGBoost  →  P(churn vs not_churn)
Model B  LightGBM + XGBoost  →  P(vol | churn)  [trained only on churners]
Model C  LightGBM + XGBoost  →  P(3-class) flat
Meta     LogisticRegression  →  Final 3-class probabilities
```

All base models use 5-fold stratified CV with inverse-frequency sample weights. The hierarchical decomposition separates what are fundamentally two different problems:
- **Model A** leverages engagement patterns (did they use the product enough?)
- **Model B** leverages payment signals (why did the churner leave — card or choice?)

**Key hyperparameters:** 1500 estimators, LR=0.025, max_depth=7, subsample=0.7, class_weight=balanced.

---

## Results

| Model | Weighted F1 | Macro F1 |
|---|---|---|
| V1 — flat LightGBM+XGBoost | 0.530 | 0.527 |
| V2 — improved features, flat | 0.550 | 0.532 |
| **V3 — hierarchical** | **0.635** | **0.605** |

Per-class (V3): invol_churn F1=0.58, not_churned F1=0.72, vol_churn F1=0.51.

---

## Key Churn Drivers Found

### Voluntary Churn — "Binge & Quit" Pattern
- vol_churn users generate **66% more content** in week 1 (323 vs 153 avg), then drop sharply (only 97 in week 2)
- **NSFW rate 2.2× higher** (7.5% vs 3.4%) — users hitting content moderation walls
- Users active only in week 1 have **34% vol_churn rate** (vs 20% baseline)
- Subscription updaters (plan downgraders) have 2× vol_churn rate

### Involuntary Churn — Payment Friction
- **Prepaid card users: 42.7% invol_churn** vs 24.5% for non-prepaid
- Card declined accounts for 97% of all failure codes
- Card-country / billing-country mismatch correlates with involuntary churn

### Country Geography
- Target-encoded country rate is the single strongest predictor — reflects both payment infrastructure quality and regional purchasing behavior

---

## Explainability

SHAP TreeExplainer (LightGBM) on test set produces per-user top-5 reasons. Example:
```
User X | Predicted: vol_churn | P(churn)=0.87
  1. Very high week-1 generation count, sharp drop-off in week 2
  2. NSFW generation rate 3× above average
  3. User active only in week 1 (binge pattern detected)
  4. No credits package purchased (not investing in platform)
  5. Solo user — lower switching cost
```

---

## Business Recommendations

| Churn Type | Risk Band | Intervention |
|---|---|---|
| vol_churn | Critical | 30% loyalty discount + Success Manager outreach within 24h |
| vol_churn | High | Feature discovery nudge + 15% discount within 48h |
| invol_churn | Critical | Payment retry (T+6h/24h/72h) + alternative payment prompt |
| invol_churn | High | Pre-renewal card health check 3 days before billing |

**Proactive signals (before month-end):**
- Binge detector: >200 gens week 1, <50 gens days 8-10 → "Discover more" nudge
- Prepaid card flag at signup → offer backup payment method
- NSFW block rate spike → content guidance + tier options

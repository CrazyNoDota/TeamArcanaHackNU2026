"""
03_train_model.py  —  Train, tune, evaluate, and save the churn classifier.

Strategy:
  • 3-class target: retained / voluntary_churn / invol_churn
  • Base models: LightGBM + XGBoost stacked via LogisticRegression meta-learner
  • Evaluation: Stratified 5-fold CV, Macro-F1, per-class Precision/Recall/AUC
  • Class imbalance: class_weight='balanced' + optional SMOTE on train fold
  • Final model fit on full train, predictions on test

Output:
  output/models/lgbm.pkl
  output/models/xgb.pkl
  output/models/meta.pkl
  output/models/feature_cols.pkl
  output/predictions/test_predictions.csv
  output/plots/cv_metrics.png
  output/plots/confusion_matrix.png
"""

import os, pickle, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model  import LogisticRegression
from sklearn.metrics        import (classification_report, confusion_matrix,
                                    roc_auc_score, f1_score, precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold

import lightgbm as lgb
import xgboost  as xgb

OUT_DIR   = "/home/crazynodota/Documents/higsfiledML/output"
MODEL_DIR = f"{OUT_DIR}/models"
PLOT_DIR  = f"{OUT_DIR}/plots"
PRED_DIR  = f"{OUT_DIR}/predictions"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRED_DIR,  exist_ok=True)

CLASS_NAMES = ["invol_churn", "not_churned", "vol_churn"]

# ── load features ──────────────────────────────────────────────────────────────
print("Loading features …")
train_df = pd.read_parquet(f"{OUT_DIR}/train_features.parquet")
test_df  = pd.read_parquet(f"{OUT_DIR}/test_features.parquet")

LABEL_COL = "churn_status"
ID_COL    = "user_id"

# encode target
le_target = LabelEncoder()
le_target.fit(CLASS_NAMES)
y_train = le_target.transform(train_df[LABEL_COL])

# feature columns
drop_cols = [ID_COL, LABEL_COL] + [c for c in train_df.columns if "churn" in c and c != LABEL_COL]
feat_cols = [c for c in train_df.columns if c not in drop_cols]
X_train   = train_df[feat_cols].values.astype(np.float32)
X_test    = test_df[feat_cols].values.astype(np.float32)
user_ids_test = test_df[ID_COL].values

print(f"  X_train: {X_train.shape}  |  X_test: {X_test.shape}")
print(f"  Classes: {le_target.classes_}  counts: {np.bincount(y_train)}")

# ── model definitions ─────────────────────────────────────────────────────────
n_classes   = len(CLASS_NAMES)
class_count = np.bincount(y_train)
class_weight_dict = {i: len(y_train) / (n_classes * class_count[i]) for i in range(n_classes)}

lgbm_params = dict(
    n_estimators      = 800,
    learning_rate     = 0.05,
    max_depth         = 7,
    num_leaves        = 63,
    subsample         = 0.8,
    colsample_bytree  = 0.8,
    min_child_samples = 20,
    reg_alpha         = 0.1,
    reg_lambda        = 1.0,
    class_weight      = "balanced",
    random_state      = 42,
    n_jobs            = -1,
    verbose           = -1,
)
xgb_params = dict(
    n_estimators     = 800,
    learning_rate    = 0.05,
    max_depth        = 6,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    reg_alpha        = 0.1,
    reg_lambda       = 1.0,
    use_label_encoder= False,
    eval_metric      = "mlogloss",
    random_state     = 42,
    n_jobs           = -1,
    verbosity        = 0,
    scale_pos_weight = 1,   # handled by sample_weight below
)

def make_sample_weight(y):
    cw = len(y) / (n_classes * np.bincount(y))
    return cw[y]

# ── cross-validation ──────────────────────────────────────────────────────────
print("\nRunning 5-fold stratified CV …")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_records = []
oof_proba_lgbm = np.zeros((len(y_train), n_classes))
oof_proba_xgb  = np.zeros((len(y_train), n_classes))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), 1):
    Xtr, Xva = X_train[tr_idx], X_train[va_idx]
    ytr, yva = y_train[tr_idx], y_train[va_idx]
    sw_tr    = make_sample_weight(ytr)

    lgbm_clf = lgb.LGBMClassifier(**lgbm_params)
    lgbm_clf.fit(Xtr, ytr, sample_weight=sw_tr)
    p_lgbm = lgbm_clf.predict_proba(Xva)
    oof_proba_lgbm[va_idx] = p_lgbm

    xgb_clf = xgb.XGBClassifier(**xgb_params)
    xgb_clf.fit(Xtr, ytr, sample_weight=sw_tr)
    p_xgb = xgb_clf.predict_proba(Xva)
    oof_proba_xgb[va_idx] = p_xgb

    # ensemble average for fold metric
    p_avg   = (p_lgbm + p_xgb) / 2
    y_pred  = np.argmax(p_avg, axis=1)
    f1_mac  = f1_score(yva, y_pred, average="macro")
    try:
        auc_ovr = roc_auc_score(yva, p_avg, multi_class="ovr", average="macro")
    except Exception:
        auc_ovr = np.nan
    pr, rc, f1, _ = precision_recall_fscore_support(yva, y_pred, average=None, labels=list(range(n_classes)))
    cv_records.append({"fold": fold, "macro_f1": f1_mac, "macro_auc_ovr": auc_ovr,
                        **{f"f1_{le_target.classes_[i]}": f1[i] for i in range(n_classes)}})
    print(f"  Fold {fold}: macro_F1={f1_mac:.4f}  AUC-OVR={auc_ovr:.4f}")

cv_df = pd.DataFrame(cv_records)
print("\nCV Summary:")
print(cv_df.drop(columns="fold").mean().round(4).to_string())
cv_df.to_csv(f"{OUT_DIR}/cv_results.csv", index=False)

# ── CV metric plot ─────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 4))
metric_cols = [c for c in cv_df.columns if c != "fold"]
cv_mean = cv_df[metric_cols].mean()
cv_std  = cv_df[metric_cols].std()
x = np.arange(len(metric_cols))
ax.bar(x, cv_mean, yerr=cv_std, capsize=4, color="#3B5BDB", alpha=0.8, edgecolor="white")
ax.set_xticks(x); ax.set_xticklabels(metric_cols, rotation=45, ha="right")
ax.set_ylim(0, 1); ax.set_title("5-Fold CV Metrics (mean ± std)", fontsize=12, fontweight="bold")
ax.set_ylabel("Score"); plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/cv_metrics.png", dpi=150)
plt.close()

# ── stacking meta-learner ──────────────────────────────────────────────────────
print("\nTraining meta-learner on OOF predictions …")
oof_stack = np.hstack([oof_proba_lgbm, oof_proba_xgb])
meta = LogisticRegression(C=1.0, max_iter=1000, random_state=42, class_weight="balanced")
meta.fit(oof_stack, y_train)

oof_pred_meta = meta.predict(oof_stack)
f1_final = f1_score(y_train, oof_pred_meta, average="macro")
print(f"  Meta OOF macro-F1: {f1_final:.4f}")
print("\n" + classification_report(y_train, oof_pred_meta, target_names=le_target.classes_))

# ── confusion matrix ──────────────────────────────────────────────────────────
cm = confusion_matrix(y_train, oof_pred_meta)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=le_target.classes_, yticklabels=le_target.classes_, ax=ax)
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title("OOF Confusion Matrix (% of row)", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/confusion_matrix.png", dpi=150)
plt.close()

# ── final model: fit on full train ────────────────────────────────────────────
print("\nFitting final models on full training set …")
sw_full = make_sample_weight(y_train)

final_lgbm = lgb.LGBMClassifier(**lgbm_params)
final_lgbm.fit(X_train, y_train, sample_weight=sw_full)

final_xgb = xgb.XGBClassifier(**xgb_params)
final_xgb.fit(X_train, y_train, sample_weight=sw_full)

# ── test predictions ──────────────────────────────────────────────────────────
print("Generating test predictions …")
p_lgbm_test = final_lgbm.predict_proba(X_test)
p_xgb_test  = final_xgb.predict_proba(X_test)
stack_test   = np.hstack([p_lgbm_test, p_xgb_test])
p_meta_test  = meta.predict_proba(stack_test)
y_pred_test  = meta.predict(stack_test)
y_pred_labels = le_target.inverse_transform(y_pred_test)

pred_df = pd.DataFrame({"user_id": user_ids_test,
                         "predicted_churn_status": y_pred_labels})
for i, cls in enumerate(le_target.classes_):
    pred_df[f"prob_{cls}"] = p_meta_test[:, i]
pred_df["churn_probability"] = 1 - pred_df["prob_not_churned"]
pred_df.to_csv(f"{PRED_DIR}/test_predictions.csv", index=False)

print(f"\nPrediction distribution:")
print(pred_df["predicted_churn_status"].value_counts())

# ── save models ───────────────────────────────────────────────────────────────
with open(f"{MODEL_DIR}/lgbm.pkl",        "wb") as f: pickle.dump(final_lgbm, f)
with open(f"{MODEL_DIR}/xgb.pkl",         "wb") as f: pickle.dump(final_xgb,  f)
with open(f"{MODEL_DIR}/meta.pkl",        "wb") as f: pickle.dump(meta,        f)
with open(f"{MODEL_DIR}/le_target.pkl",   "wb") as f: pickle.dump(le_target,   f)
with open(f"{MODEL_DIR}/feature_cols.pkl","wb") as f: pickle.dump(feat_cols,   f)

print("\nModels saved to output/models/")
print("Predictions saved to output/predictions/test_predictions.csv")

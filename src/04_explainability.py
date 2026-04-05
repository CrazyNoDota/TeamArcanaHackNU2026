"""
04_explainability.py  —  Explainability engine using SHAP

For each model (LightGBM, XGBoost) computes SHAP values on the test set.
Outputs:
  • Global feature importance plot (summary)
  • Per-class SHAP beeswarm plots
  • Per-user explanation JSON (top-5 reasons why flagged as churn risk)
  • output/predictions/test_explanations.csv

Usage examples generated for voluntary vs involuntary churn profiles.
"""

import os, pickle, warnings, json
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

OUT_DIR   = "/home/crazynodota/Documents/higsfiledML/output"
MODEL_DIR = f"{OUT_DIR}/models"
PLOT_DIR  = f"{OUT_DIR}/plots"
PRED_DIR  = f"{OUT_DIR}/predictions"

# ── load ───────────────────────────────────────────────────────────────────────
print("Loading models and data …")
with open(f"{MODEL_DIR}/lgbm.pkl",        "rb") as f: lgbm_model = pickle.load(f)
with open(f"{MODEL_DIR}/le_target.pkl",   "rb") as f: le_target  = pickle.load(f)
with open(f"{MODEL_DIR}/feature_cols.pkl","rb") as f: feat_cols  = pickle.load(f)

test_df  = pd.read_parquet(f"{OUT_DIR}/test_features.parquet")
pred_df  = pd.read_csv(f"{PRED_DIR}/test_predictions.csv")

X_test = test_df[feat_cols].values.astype(np.float32)
X_test_df = pd.DataFrame(X_test, columns=feat_cols)

CLASS_NAMES = le_target.classes_.tolist()   # sorted: invol_churn, not_churned, vol_churn
CLASS_IDX   = {c: i for i, c in enumerate(CLASS_NAMES)}

# ── SHAP values (lgbm) ────────────────────────────────────────────────────────
print("Computing SHAP values (this may take a minute) …")
explainer   = shap.TreeExplainer(lgbm_model)
shap_values = explainer.shap_values(X_test_df)   # list of arrays, one per class

# shap_values is [n_samples x n_features] per class
# ensure it's a list of arrays
if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    shap_values = [shap_values[:, :, i] for i in range(shap_values.shape[2])]

print(f"  SHAP output type: {type(shap_values)}, n_classes: {len(shap_values)}")

# ── Global summary plot ────────────────────────────────────────────────────────
print("Plotting global feature importance …")
# combine absolute shap across all classes
abs_shap = np.mean([np.abs(sv) for sv in shap_values], axis=0)  # n_samples x n_feat
mean_abs  = abs_shap.mean(axis=0)
feat_imp  = pd.Series(mean_abs, index=feat_cols).sort_values(ascending=False).head(25)

fig, ax = plt.subplots(figsize=(10, 7))
feat_imp.sort_values().plot(kind="barh", ax=ax, color="#3B5BDB", edgecolor="white")
ax.set_title("Top-25 Features by Mean |SHAP| (all classes)", fontsize=13, fontweight="bold")
ax.set_xlabel("Mean |SHAP value|"); plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/11_shap_global_importance.png", dpi=150)
plt.close()

# ── Per-class beeswarm ────────────────────────────────────────────────────────
top_feat_idx = feat_imp.index.tolist()  # top-25 feature names
top_feat_pos = [feat_cols.index(f) for f in top_feat_idx]

for cls_name, cls_i in CLASS_IDX.items():
    sv = shap_values[cls_i][:, top_feat_pos]
    xd = X_test_df[top_feat_idx]
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(sv, xd, plot_type="dot", show=False, max_display=20,
                      color_bar=True)
    plt.title(f"SHAP Beeswarm — class: {cls_name}", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/12_shap_beeswarm_{cls_name}.png", dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Saved beeswarm for {cls_name}")

# ── Voluntary vs Involuntary churn: top drivers comparison ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
for ax, cls_name in zip(axes, ["vol_churn", "invol_churn"]):
    cls_i    = CLASS_IDX[cls_name]
    sv       = shap_values[cls_i]
    mean_sv  = pd.Series(sv.mean(axis=0), index=feat_cols).sort_values(ascending=False)
    top_pos  = mean_sv.head(10)
    top_neg  = mean_sv.tail(10).sort_values(ascending=True)
    combined = pd.concat([top_pos, top_neg]).sort_values()
    colors   = ["#e74c3c" if v > 0 else "#2ecc71" for v in combined.values]
    combined.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"Mean SHAP — {cls_name}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Mean SHAP value (positive = pushes toward class)")
plt.suptitle("Top Drivers: Voluntary (vol_churn) vs Involuntary (invol_churn)", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/13_shap_vol_vs_invol_drivers.png", dpi=150)
plt.close()

# ── Per-user explanation (top reasons) ────────────────────────────────────────
print("Generating per-user explanations …")

CHURN_CLASSES = ["vol_churn", "invol_churn"]
REASON_TEMPLATES = {
    # engagement
    "gen_total":           ("low" , "Very low generation activity — user barely used the product"),
    "gen_completion_rate": ("low" , "High generation failure rate — product quality concerns"),
    "gen_failure_rate":    ("high", "Elevated generation failures — user may be frustrated"),
    "gen_dow_entropy":     ("low" , "Irregular usage pattern — user did not establish a habit"),
    "active_span_days":    ("low" , "Very short active window — user lost interest quickly"),
    "credit_total":        ("low" , "Minimal credit consumption — low product depth"),
    # payment
    "txn_failure_rate":    ("high", "Payment failure rate is high — likely involuntary churn risk"),
    "n_purchases":         ("low" , "No additional purchases — low monetisation engagement"),
    "total_spend":         ("low" , "Low total spend — user not investing in the platform"),
    "geo_mismatch_rate":   ("high", "Card / billing country mismatch — potential payment friction"),
    # quiz / onboarding
    "frustration":         ("high", "User flagged high frustration on onboarding survey"),
    "team_size":           ("low" , "Solo user — lower switching cost, higher churn risk"),
    # failure codes
    "fc_card_declined":    ("high", "Card declined transactions detected"),
    "fc_insufficient_funds":("high","Insufficient funds failure detected"),
    "fc_do_not_honor":     ("high", "Do-not-honor bank decline detected"),
}

def get_user_reasons(user_idx, predicted_class):
    cls_i = CLASS_IDX.get(predicted_class)
    if cls_i is None:
        return []
    sv = shap_values[cls_i][user_idx]  # SHAP values for this user, this class
    feat_shap = pd.Series(sv, index=feat_cols).sort_values(ascending=False)
    reasons = []
    # top 5 features pushing toward predicted class
    for feat, shap_val in feat_shap.head(15).items():
        if shap_val <= 0:
            continue
        feat_val = X_test_df.iloc[user_idx][feat]
        template = REASON_TEMPLATES.get(feat)
        if template:
            direction, text = template
            reasons.append({"feature": feat, "shap": round(float(shap_val), 4),
                             "value": round(float(feat_val), 4), "reason": text})
        else:
            reasons.append({"feature": feat, "shap": round(float(shap_val), 4),
                             "value": round(float(feat_val), 4),
                             "reason": f"Feature '{feat}' elevated (value={feat_val:.3g})"})
        if len(reasons) >= 5:
            break
    return reasons

# Build explanation dataframe
records = []
for i, row in pred_df.iterrows():
    pred_cls = row["predicted_churn_status"]
    reasons  = get_user_reasons(i, pred_cls) if pred_cls != "not_churned" else []
    records.append({
        "user_id":                   row["user_id"],
        "predicted_churn_status":    pred_cls,
        "churn_probability":         round(row["churn_probability"], 4),
        "prob_vol_churn":             round(row["prob_vol_churn"], 4),
        "prob_invol_churn":          round(row["prob_invol_churn"], 4),
        "prob_not_churned":          round(row["prob_not_churned"], 4),
        "top_reasons":               json.dumps(reasons),
        "reason_1": reasons[0]["reason"] if len(reasons) > 0 else "",
        "reason_2": reasons[1]["reason"] if len(reasons) > 1 else "",
        "reason_3": reasons[2]["reason"] if len(reasons) > 2 else "",
        "reason_4": reasons[3]["reason"] if len(reasons) > 3 else "",
        "reason_5": reasons[4]["reason"] if len(reasons) > 4 else "",
    })

expl_df = pd.DataFrame(records)
expl_df.to_csv(f"{PRED_DIR}/test_explanations.csv", index=False)
print(f"  Explanations saved for {len(expl_df):,} users")

# ── Print sample explanations ─────────────────────────────────────────────────
print("\n── Sample explanations ──")
for cls in ["voluntary_churn", "invol_churn"]:
    sample = expl_df[expl_df["predicted_churn_status"] == cls].head(2)
    for _, r in sample.iterrows():
        print(f"\n  USER: {r['user_id']}")
        print(f"  Predicted: {r['predicted_churn_status']}  (p={r['churn_probability']:.3f})")
        for reason_col in ["reason_1","reason_2","reason_3"]:
            if r[reason_col]:
                print(f"    • {r[reason_col]}")

print("\nExplainability complete.")

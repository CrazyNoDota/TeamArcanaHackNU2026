"""
05_strategy.py  —  Generate intervention strategy report

Reads the explanation CSV and produces:
  • Risk-segmented user lists
  • Intervention recommendations per churn type and risk band
  • output/reports/strategy_report.csv  (user-level action table)
  • output/plots/14_risk_distribution.png
  • output/plots/15_intervention_matrix.png
  • Console summary for PM presentation
"""

import os, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

PRED_DIR  = "/home/crazynodota/Documents/higsfiledML/output/predictions"
PLOT_DIR  = "/home/crazynodota/Documents/higsfiledML/output/plots"
REP_DIR   = "/home/crazynodota/Documents/higsfiledML/output/reports"
os.makedirs(REP_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")

# ── load explanations ──────────────────────────────────────────────────────────
df = pd.read_csv(f"{PRED_DIR}/test_explanations.csv")
print(f"Loaded {len(df):,} users with predictions")

# ── risk bands ────────────────────────────────────────────────────────────────
def assign_risk(row):
    p = row["churn_probability"]
    if p >= 0.75:
        return "critical"
    elif p >= 0.50:
        return "high"
    elif p >= 0.30:
        return "medium"
    else:
        return "low"

df["risk_band"] = df.apply(assign_risk, axis=1)

# ── intervention mapping ───────────────────────────────────────────────────────
INTERVENTIONS = {
    ("vol_churn", "critical"): {
        "channel":  "In-app + Email + SMS",
        "action":   "Immediate 30% loyalty discount + personal success manager outreach",
        "timing":   "Within 24 hours",
        "message":  "We notice you haven't been creating much lately. Here's a special offer.",
        "kpi":      "Conversion to discount acceptance",
    },
    ("vol_churn", "high"): {
        "channel":  "In-app + Email",
        "action":   "Feature discovery nudge + 15% discount + usage tips based on their role",
        "timing":   "Within 48 hours",
        "message":  "Unlock advanced features — tailored to your workflow.",
        "kpi":      "7-day re-engagement rate",
    },
    ("vol_churn", "medium"): {
        "channel":  "In-app notification",
        "action":   "Weekly digest of new features + success story relevant to user persona",
        "timing":   "Next scheduled touchpoint",
        "message":  "Here's what creators like you made this week.",
        "kpi":      "Click-through rate on digest",
    },
    ("invol_churn", "critical"): {
        "channel":  "Email + SMS",
        "action":   "Payment retry with exponential backoff + offer alternative payment method",
        "timing":   "Retry at T+6h, T+24h, T+72h",
        "message":  "Your subscription couldn't be renewed. Update payment to keep access.",
        "kpi":      "Payment recovery rate",
    },
    ("invol_churn", "high"): {
        "channel":  "Email",
        "action":   "Proactive payment method update prompt before renewal date",
        "timing":   "3 days before renewal",
        "message":  "Your card on file may have expired — update it to avoid interruption.",
        "kpi":      "Pre-renewal card update rate",
    },
    ("invol_churn", "medium"): {
        "channel":  "In-app banner",
        "action":   "Soft reminder to verify payment method + one-click update flow",
        "timing":   "7 days before renewal",
        "message":  "Keep your creative flow uninterrupted — verify your payment.",
        "kpi":      "Banner click-through rate",
    },
    ("not_churned", "low"): {
        "channel":  "None / Organic",
        "action":   "No intervention required — continue standard engagement nurture",
        "timing":   "N/A",
        "message":  "N/A",
        "kpi":      "Retention rate",
    },
}

def get_intervention(row):
    key = (row["predicted_churn_status"], row["risk_band"])
    return INTERVENTIONS.get(key, INTERVENTIONS.get(("retained","low"), {}))

interv_rows = df.apply(lambda r: get_intervention(r), axis=1)
interv_df   = pd.DataFrame(interv_rows.tolist())

strategy_df = pd.concat([
    df[["user_id","predicted_churn_status","risk_band","churn_probability",
        "prob_vol_churn","prob_invol_churn","prob_not_churned",
        "reason_1","reason_2","reason_3"]],
    interv_df
], axis=1)

strategy_df = strategy_df.sort_values(["risk_band","churn_probability"],
                                       ascending=[True, False])
strategy_df.to_csv(f"{REP_DIR}/strategy_report.csv", index=False)
print(f"Strategy report saved: {len(strategy_df):,} rows")

# ── risk distribution plot ────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

risk_order   = ["critical","high","medium","low"]
risk_palette = {"critical":"#c0392b","high":"#e67e22","medium":"#f1c40f","low":"#2ecc71"}

# overall risk bands
risk_counts = df["risk_band"].value_counts().reindex(risk_order, fill_value=0)
axes[0].bar(risk_counts.index, risk_counts.values,
            color=[risk_palette[r] for r in risk_counts.index], edgecolor="white")
axes[0].set_title("Risk Band Distribution (all users)")
axes[0].set_ylabel("# Users")
for i, (idx, val) in enumerate(risk_counts.items()):
    axes[0].text(i, val + 30, f"{val:,}", ha="center", fontsize=9)

# risk × churn type heatmap
pivot = (df.groupby(["predicted_churn_status","risk_band"])
           .size().unstack(fill_value=0)
           .reindex(columns=risk_order, fill_value=0))
sns.heatmap(pivot, annot=True, fmt="d", cmap="YlOrRd", ax=axes[1], linewidths=0.5)
axes[1].set_title("Users per Churn Type × Risk Band")
axes[1].set_xlabel("Risk Band"); axes[1].set_ylabel("Predicted Churn Type")

plt.suptitle("Risk Segmentation Overview", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/14_risk_distribution.png", dpi=150)
plt.close()

# ── churn probability density ─────────────────────────────────────────────────
COLORS = {"not_churned": "#2ecc71", "vol_churn": "#e74c3c", "invol_churn": "#e67e22"}
fig, ax = plt.subplots(figsize=(10, 4))
for cls, color in COLORS.items():
    sub = df[df["predicted_churn_status"] == cls]["churn_probability"]
    ax.hist(sub, bins=50, alpha=0.55, color=color, label=cls, density=True)
ax.set_title("Churn Probability Distribution by Predicted Class", fontsize=12, fontweight="bold")
ax.set_xlabel("Churn Probability"); ax.set_ylabel("Density"); ax.legend()
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/15_churn_prob_density.png", dpi=150)
plt.close()

# ── action matrix table ────────────────────────────────────────────────────────
print("\n")
print("=" * 80)
print("  INTERVENTION MATRIX  —  Retention Architect Strategy")
print("=" * 80)
matrix_rows = []
for (churn_type, risk), details in INTERVENTIONS.items():
    if churn_type == "not_churned":
        continue
    n_users = len(df[(df["predicted_churn_status"]==churn_type) & (df["risk_band"]==risk)])
    matrix_rows.append({
        "Churn Type": churn_type,
        "Risk Band":  risk,
        "# Users":    n_users,
        "Channel":    details["channel"],
        "Action":     details["action"],
        "Timing":     details["timing"],
        "KPI":        details["kpi"],
    })
matrix_df = pd.DataFrame(matrix_rows)
matrix_df.to_csv(f"{REP_DIR}/intervention_matrix.csv", index=False)
print(matrix_df[["Churn Type","Risk Band","# Users","Channel","Timing"]].to_string(index=False))
print()
for _, r in matrix_df.iterrows():
    print(f"  [{r['Churn Type'].upper()} / {r['Risk Band'].upper()}]  ({r['# Users']:,} users)")
    print(f"    → {r['Action']}")
    print(f"    KPI: {r['KPI']}")
    print()

# ── summary stats ─────────────────────────────────────────────────────────────
print("=" * 80)
print("  SUMMARY")
print("=" * 80)
total = len(df)
for cls in ["vol_churn","invol_churn","not_churned"]:
    n = len(df[df["predicted_churn_status"]==cls])
    print(f"  {cls:22s}: {n:6,}  ({n/total*100:.1f}%)")

urgent = len(df[(df["predicted_churn_status"] != "retained") & (df["risk_band"] == "critical")])
print(f"\n  URGENT (critical risk churn): {urgent:,} users need immediate action")
print("=" * 80)

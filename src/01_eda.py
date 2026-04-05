"""
01_eda.py  —  Exploratory Data Analysis
Saves summary stats and plots to output/plots/
"""

import os, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

TRAIN_DIR = "/home/crazynodota/Documents/higsfiledML/Train Data"
GEN_FILE  = "/home/crazynodota/Documents/higsfiledML/train_users_generations.csv"
OUT_DIR   = "/home/crazynodota/Documents/higsfiledML/output/plots"
os.makedirs(OUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted")
COLORS = {"not_churned": "#2ecc71", "vol_churn": "#e74c3c", "invol_churn": "#e67e22"}

# ── Load tables ────────────────────────────────────────────────────────────────
print("Loading tables …")
users  = pd.read_csv(f"{TRAIN_DIR}/train_users.csv",              index_col=0)
props  = pd.read_csv(f"{TRAIN_DIR}/train_users_properties.csv",   index_col=0)
quiz   = pd.read_csv(f"{TRAIN_DIR}/train_users_quizzes.csv",      index_col=0)
purch  = pd.read_csv(f"{TRAIN_DIR}/train_users_purchases.csv",    index_col=0)
txat   = pd.read_csv(f"{TRAIN_DIR}/train_users_transaction_attempts.csv", index_col=0)

# generations is large — sample for EDA
print("Loading generations (chunked sample) …")
gen_chunks = []
for chunk in pd.read_csv(GEN_FILE, index_col=0, chunksize=500_000):
    gen_chunks.append(chunk.sample(frac=0.05, random_state=42))
gens = pd.concat(gen_chunks, ignore_index=True)
print(f"  generations sample size: {len(gens):,}")

# ── Basic shapes ───────────────────────────────────────────────────────────────
print("\n── Table shapes ──")
for name, df in [("users", users), ("properties", props), ("quizzes", quiz),
                 ("purchases", purch), ("transaction_attempts", txat), ("generations_sample", gens)]:
    print(f"  {name:30s}  {df.shape[0]:>10,} rows  x  {df.shape[1]:>3} cols")

# ── Target distribution ────────────────────────────────────────────────────────
print("\n── Target distribution ──")
vc = users["churn_status"].value_counts()
print(vc)
fig, ax = plt.subplots(figsize=(7, 4))
colors_list = [COLORS.get(s, "#95a5a6") for s in vc.index]
bars = ax.bar(vc.index, vc.values, color=colors_list, edgecolor="white", linewidth=0.8)
for bar, val in zip(bars, vc.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 400,
            f"{val:,}\n({val/len(users)*100:.1f}%)", ha="center", va="bottom", fontsize=9)
ax.set_title("Target Class Distribution (train set)", fontsize=13, fontweight="bold")
ax.set_xlabel("Churn Status"); ax.set_ylabel("Number of Users")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_target_distribution.png", dpi=150)
plt.close()

# ── Properties: subscription plan vs churn ─────────────────────────────────────
merged = users.merge(props, on="user_id", how="left")
plan_churn = (merged.groupby(["subscription_plan", "churn_status"])
              .size().reset_index(name="count"))
pivot = plan_churn.pivot(index="subscription_plan", columns="churn_status", values="count").fillna(0)
pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
pivot.plot(kind="bar", ax=axes[0], color=[COLORS.get(c, "#999") for c in pivot.columns],
           edgecolor="white")
axes[0].set_title("Subscription Plan × Churn (counts)")
axes[0].tick_params(axis="x", rotation=30)
pivot_pct.plot(kind="bar", stacked=True, ax=axes[1],
               color=[COLORS.get(c, "#999") for c in pivot_pct.columns], edgecolor="white")
axes[1].set_title("Subscription Plan × Churn (% stacked)")
axes[1].set_ylabel("% of users")
axes[1].tick_params(axis="x", rotation=30)
plt.suptitle("Churn by Subscription Plan", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_plan_vs_churn.png", dpi=150)
plt.close()

# ── Country top-20 churn rate ──────────────────────────────────────────────────
country_churn = (merged.groupby(["country_code", "churn_status"])
                 .size().unstack(fill_value=0))
country_churn["total"] = country_churn.sum(axis=1)
for col in ["invol_churn", "voluntary_churn", "retained"]:
    if col in country_churn.columns:
        country_churn[f"{col}_rate"] = country_churn[col] / country_churn["total"]
top20 = country_churn[country_churn["total"] >= 200].nlargest(20, "total")

fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(top20))
w = 0.35
if "invol_churn_rate" in top20.columns:
    ax.bar(x - w/2, top20["invol_churn_rate"]*100, w, label="Involuntary", color=COLORS["invol_churn"])
if "voluntary_churn_rate" in top20.columns:
    ax.bar(x + w/2, top20["voluntary_churn_rate"]*100, w, label="Voluntary", color=COLORS["voluntary_churn"])
ax.set_xticks(x); ax.set_xticklabels(top20.index, rotation=45, ha="right")
ax.set_ylabel("Churn Rate (%)"); ax.set_title("Top-20 Countries: Voluntary vs Involuntary Churn Rate")
ax.legend(); plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_country_churn_rates.png", dpi=150)
plt.close()

# ── Quiz: source / frustration / experience ────────────────────────────────────
merged_q = users.merge(quiz, on="user_id", how="left")

for col, fname in [("source","04_source"), ("frustration","05_frustration"), ("experience","06_experience")]:
    if col not in merged_q.columns:
        continue
    data = (merged_q.groupby([col, "churn_status"])
            .size().unstack(fill_value=0))
    data_pct = data.div(data.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(12, 4))
    data_pct.plot(kind="bar", stacked=True, ax=ax,
                  color=[COLORS.get(c, "#999") for c in data_pct.columns], edgecolor="white")
    ax.set_title(f"Churn by '{col}'"); ax.set_ylabel("% of users")
    ax.tick_params(axis="x", rotation=40); plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{fname}_vs_churn.png", dpi=150)
    plt.close()

# ── Purchases: amount & count ──────────────────────────────────────────────────
user_spend = purch.groupby("user_id").agg(
    n_purchases=("transaction_id", "count"),
    total_spend=("purchase_amount_dollars", "sum")
).reset_index()
merged_sp = users.merge(user_spend, on="user_id", how="left").fillna(0)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, col, title in zip(axes,
                           ["n_purchases", "total_spend"],
                           ["# Purchases per User", "Total Spend ($) per User"]):
    for status, color in COLORS.items():
        sub = merged_sp[merged_sp["churn_status"] == status][col]
        sub_clip = sub.clip(upper=sub.quantile(0.95))
        ax.hist(sub_clip, bins=40, alpha=0.6, color=color, label=status, density=True)
    ax.set_title(title); ax.legend(fontsize=8)
plt.suptitle("Purchase Behaviour by Churn Status", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/07_purchase_behaviour.png", dpi=150)
plt.close()

# ── Transaction attempts: failure rate ────────────────────────────────────────
purch_with_user = purch[["user_id","transaction_id"]].copy()
txat_with_user  = txat.merge(purch_with_user, on="transaction_id", how="left")
txat_merged     = txat_with_user.merge(users[["user_id","churn_status"]], on="user_id", how="left")
txat_merged["failed"] = txat_merged["failure_code"].notna() & (txat_merged["failure_code"] != "")

fail_rate = txat_merged.groupby("churn_status")["failed"].mean() * 100
fig, ax = plt.subplots(figsize=(6, 4))
colors_list = [COLORS.get(s, "#95a5a6") for s in fail_rate.index]
ax.bar(fail_rate.index, fail_rate.values, color=colors_list, edgecolor="white")
ax.set_title("Transaction Failure Rate by Churn Status")
ax.set_ylabel("% failed transactions"); ax.set_ylim(0, 100)
for i, (idx, val) in enumerate(fail_rate.items()):
    ax.text(i, val + 1, f"{val:.1f}%", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/08_txn_failure_rate.png", dpi=150)
plt.close()

# ── Transaction attempts: failure codes ───────────────────────────────────────
top_fail_codes = (txat_merged[txat_merged["failed"]]
                  .groupby(["failure_code","churn_status"])
                  .size().unstack(fill_value=0))
top_fail_codes["total"] = top_fail_codes.sum(axis=1)
top_fail_codes = top_fail_codes.nlargest(15, "total")

fig, ax = plt.subplots(figsize=(12, 5))
x = np.arange(len(top_fail_codes))
for i, (status, color) in enumerate(COLORS.items()):
    if status in top_fail_codes.columns:
        ax.bar(x + i*0.28, top_fail_codes[status], 0.28, label=status, color=color)
ax.set_xticks(x + 0.28); ax.set_xticklabels(top_fail_codes.index, rotation=45, ha="right")
ax.set_title("Top-15 Failure Codes by Churn Type"); ax.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/09_failure_codes.png", dpi=150)
plt.close()

# ── Generations: activity summary ─────────────────────────────────────────────
gens_merged = gens.merge(users[["user_id","churn_status"]], on="user_id", how="left")
gen_status = gens_merged.groupby(["churn_status","status"]).size().unstack(fill_value=0)
gen_status_pct = gen_status.div(gen_status.sum(axis=1), axis=0) * 100

fig, ax = plt.subplots(figsize=(9, 4))
gen_status_pct.plot(kind="bar", ax=ax, edgecolor="white")
ax.set_title("Generation Status Distribution by Churn Class")
ax.set_ylabel("% of generations"); ax.tick_params(axis="x", rotation=15)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/10_generation_status.png", dpi=150)
plt.close()

print("\nEDA complete — plots saved to output/plots/")

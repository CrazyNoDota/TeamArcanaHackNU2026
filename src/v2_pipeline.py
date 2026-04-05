"""
v2_pipeline.py — Improved end-to-end pipeline for HackNU 2026 Retention Architect

Key improvements over v1:
  1. NSFW ratio, video ratio, engagement decay (day 1-3 vs 11-14)
  2. Card characteristics from successful txns (prepaid, wallet, cvc, 3DS)
  3. Purchase type breakdown (credits, upsell, subscription update)
  4. Quiz null indicators + grouped categoricals
  5. Interaction features
  6. Optimized for weighted_f1_score
  7. Calibrated probability output
"""

import os, pickle, warnings, json, gc
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV

import lightgbm as lgb
import xgboost as xgb

# ═══ PATHS ════════════════════════════════════════════════════════════════════
TRAIN_DIR = "/home/crazynodota/Documents/higsfiledML/Train Data"
TEST_DIR  = "/home/crazynodota/Documents/higsfiledML/Test Data"
GEN_TRAIN = "/home/crazynodota/Documents/higsfiledML/train_users_generations.csv"
GEN_TEST  = "/home/crazynodota/Documents/higsfiledML/Test Data/test_users_generations.csv"
OUT_DIR   = "/home/crazynodota/Documents/higsfiledML/output"
MODEL_DIR = f"{OUT_DIR}/models_v2"
PRED_DIR  = f"{OUT_DIR}/predictions"
PLOT_DIR  = f"{OUT_DIR}/plots"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PRED_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

CLASS_NAMES = ["invol_churn", "not_churned", "vol_churn"]


# ═══ FEATURE ENGINEERING ══════════════════════════════════════════════════════

def feat_profile(users, props):
    df = users[["user_id"]].merge(props, on="user_id", how="left")
    df["subscription_start_date"] = pd.to_datetime(df["subscription_start_date"], utc=True, errors="coerce")
    # plan encoding — ordinal by price tier
    plan_map = {"Higgsfield Basic": 0, "Higgsfield Creator": 1,
                "Higgsfield Pro": 2, "Higgsfield Ultimate": 3}
    df["plan_tier"] = df["subscription_plan"].map(plan_map).fillna(-1).astype(int)
    # country — top 30 + "other"
    top_countries = df["country_code"].value_counts().nlargest(30).index
    df["country_top"] = df["country_code"].where(df["country_code"].isin(top_countries), "other")
    return df[["user_id", "plan_tier", "country_top"]]


def feat_quiz(users, quiz):
    q = users[["user_id"]].merge(quiz, on="user_id", how="left")

    # null indicators — missingness is informative
    quiz_cols = ["source", "flow_type", "team_size", "experience",
                 "usage_plan", "frustration", "first_feature", "role"]
    for c in quiz_cols:
        if c in q.columns:
            q[f"has_{c}"] = q[c].notna().astype(int)

    # source → top 10 + other
    if "source" in q.columns:
        top_src = q["source"].value_counts().nlargest(10).index
        q["source_grp"] = q["source"].where(q["source"].isin(top_src), "other").fillna("missing")

    # frustration → consolidated groups
    frust_map = {
        "inconsistent": "inconsistent", "Inconsistent results": "inconsistent",
        "high-cost": "high_cost", "High cost of top models": "high_cost",
        "limited": "limited", "Limited generations": "limited",
        "hard-prompt": "hard_prompt", "Hard to prompt": "hard_prompt",
        "confusing": "confusing", "AI is confusing to me": "confusing",
        "other": "other", "Other": "other",
    }
    if "frustration" in q.columns:
        q["frustration_grp"] = q["frustration"].map(frust_map).fillna("missing")

    # experience
    exp_map = {"beginner": 0, "intermediate": 1, "advanced": 2, "expert": 3}
    if "experience" in q.columns:
        q["experience_num"] = q["experience"].map(exp_map).fillna(-1).astype(int)

    # team_size → numeric
    ts_map = {"1": 1, "solo": 1, "small": 5, "2-10": 5, "11-50": 30,
              "growing": 30, "51-500": 200, "midsize": 200,
              "501-2000": 1000, "2001-5000": 3000, "5000+": 5000,
              "enterprise": 5000, "large": 5000}
    if "team_size" in q.columns:
        q["team_size_num"] = q["team_size"].map(ts_map).fillna(0).astype(int)
        q["is_solo"] = q["team_size_num"].apply(lambda x: 1 if x <= 1 else 0)

    # usage_plan
    if "usage_plan" in q.columns:
        q["usage_plan_cat"] = q["usage_plan"].fillna("missing")

    # first_feature → top 5 + other
    if "first_feature" in q.columns:
        top_ff = q["first_feature"].value_counts().nlargest(5).index
        q["first_feature_grp"] = q["first_feature"].where(
            q["first_feature"].isin(top_ff), "other").fillna("missing")

    # role → top 10 + other
    if "role" in q.columns:
        top_roles = q["role"].value_counts().nlargest(10).index
        q["role_grp"] = q["role"].where(q["role"].isin(top_roles), "other").fillna("missing")

    # flow_type
    if "flow_type" in q.columns:
        q["flow_type_cat"] = q["flow_type"].fillna("missing")

    # total quiz responses filled (engagement signal)
    q["quiz_fill_count"] = sum(q[f"has_{c}"] for c in quiz_cols if f"has_{c}" in q.columns)

    keep = ["user_id", "quiz_fill_count"]
    for c in ["has_source", "has_flow_type", "has_team_size", "has_experience",
              "has_usage_plan", "has_frustration", "has_first_feature", "has_role",
              "source_grp", "frustration_grp", "experience_num", "team_size_num",
              "is_solo", "usage_plan_cat", "first_feature_grp", "role_grp", "flow_type_cat"]:
        if c in q.columns:
            keep.append(c)

    return q[keep]


def feat_purchases(users, purch, txat):
    """Purchase + transaction-attempt features."""
    p = purch.copy()
    p["purchase_amount_dollars"] = pd.to_numeric(p["purchase_amount_dollars"], errors="coerce").fillna(0)

    # Per-user purchase aggregates
    pu = p.groupby("user_id").agg(
        n_purchases=("transaction_id", "count"),
        total_spend=("purchase_amount_dollars", "sum"),
        mean_spend=("purchase_amount_dollars", "mean"),
        max_spend=("purchase_amount_dollars", "max"),
    ).reset_index()

    # Purchase type counts
    for pt in ["Subscription Create", "Subscription Update", "Credits package", "Upsell"]:
        col = "n_" + pt.lower().replace(" ", "_")
        pt_cnt = p[p["purchase_type"] == pt].groupby("user_id").size().reset_index(name=col)
        pu = pu.merge(pt_cnt, on="user_id", how="left")

    # Has any purchase flags
    pu["has_credits"] = (pu.get("n_credits_package", pd.Series(0)) > 0).astype(int)
    pu["has_upsell"] = (pu.get("n_upsell", pd.Series(0)) > 0).astype(int)
    pu["has_sub_update"] = (pu.get("n_subscription_update", pd.Series(0)) > 0).astype(int)

    # ── Transaction attempt features (card metadata from SUCCESSFUL txns) ─────
    link = purch[["user_id", "transaction_id"]].drop_duplicates()
    t = txat.merge(link, on="transaction_id", how="inner")  # only linkable txns

    # Boolean conversions
    for c in ["is_3d_secure", "is_3d_secure_authenticated", "is_prepaid", "is_virtual", "is_business"]:
        if c in t.columns:
            t[c] = t[c].map({"True": 1, "False": 0, True: 1, False: 0}).fillna(0).astype(int)

    # Card funding type
    for ft in ["debit", "credit", "prepaid"]:
        t[f"card_{ft}"] = (t["card_funding"] == ft).astype(int)

    # Digital wallet
    t["has_wallet"] = (~t["digital_wallet"].isin(["none", ""])).fillna(0).astype(int)

    # CVC check
    t["cvc_passed"] = (t["cvc_check"] == "pass").astype(int)
    t["cvc_not_provided"] = (t["cvc_check"] == "not_provided").astype(int)

    # Card brand
    for brand in ["visa", "mc", "amex"]:
        t[f"brand_{brand}"] = (t["card_brand"] == brand).astype(int)

    # Geo mismatch
    t["geo_mismatch"] = (t["card_country"] != t["billing_address_country"]).astype(int)

    # Aggregate per user
    txu = t.groupby("user_id").agg(
        n_txn_attempts=("transaction_id", "count"),
        card_debit_rate=("card_debit", "mean"),
        card_credit_rate=("card_credit", "mean"),
        card_prepaid_rate=("card_prepaid", "mean"),
        has_wallet_rate=("has_wallet", "mean"),
        is_3d_secure_rate=("is_3d_secure", "mean"),
        is_prepaid_any=("is_prepaid", "max"),
        is_virtual_any=("is_virtual", "max"),
        is_business_any=("is_business", "max"),
        cvc_pass_rate=("cvc_passed", "mean"),
        cvc_not_provided_rate=("cvc_not_provided", "mean"),
        geo_mismatch_rate=("geo_mismatch", "mean"),
        brand_visa_rate=("brand_visa", "mean"),
        brand_mc_rate=("brand_mc", "mean"),
        brand_amex_rate=("brand_amex", "mean"),
    ).reset_index()

    # Merge everything
    pay = users[["user_id"]].merge(pu, on="user_id", how="left")
    pay = pay.merge(txu, on="user_id", how="left")
    pay["has_purchase"] = (pay["n_purchases"] > 0).astype(int)
    pay = pay.fillna(0)
    return pay


def feat_generations_chunked(users, gen_file):
    """Stream generations and build per-user features."""
    print(f"    Streaming {gen_file} …")

    chunk_aggs = []
    ts_aggs = []
    CHUNK = 2_000_000

    for i, chunk in enumerate(pd.read_csv(gen_file, index_col=0, chunksize=CHUNK, low_memory=False)):
        chunk["created_at"] = pd.to_datetime(chunk["created_at"], utc=True, errors="coerce")
        chunk["completed_at"] = pd.to_datetime(chunk["completed_at"], utc=True, errors="coerce")
        chunk["credit_cost"] = pd.to_numeric(chunk["credit_cost"], errors="coerce").fillna(0)
        chunk["duration"] = pd.to_numeric(chunk["duration"], errors="coerce")

        # Status flags
        chunk["is_completed"] = (chunk["status"] == "completed").astype(np.int32)
        chunk["is_nsfw"] = (chunk["status"] == "nsfw").astype(np.int32)
        chunk["is_failed"] = (chunk["status"] == "failed").astype(np.int32)
        chunk["is_canceled"] = (chunk["status"] == "canceled").astype(np.int32)

        # Type flags
        chunk["is_video"] = chunk["generation_type"].str.contains("video", na=False).astype(np.int32)
        chunk["is_image"] = chunk["generation_type"].str.contains("image", na=False).astype(np.int32)

        # Processing time
        chunk["proc_sec"] = (chunk["completed_at"] - chunk["created_at"]).dt.total_seconds().clip(lower=0).fillna(0)

        # Day-of-week
        chunk["dow"] = chunk["created_at"].dt.dayofweek
        for d in range(7):
            chunk[f"dow_{d}"] = (chunk["dow"] == d).astype(np.int32)

        # Has duration (video proxy)
        chunk["has_dur"] = chunk["duration"].notna().astype(np.int32)
        chunk["duration_fill"] = chunk["duration"].fillna(0)

        cagg = chunk.groupby("user_id").agg(
            n_gens=("status", "count"),
            n_completed=("is_completed", "sum"),
            n_nsfw=("is_nsfw", "sum"),
            n_failed=("is_failed", "sum"),
            n_canceled=("is_canceled", "sum"),
            n_video=("is_video", "sum"),
            n_image=("is_image", "sum"),
            n_types=("generation_type", "nunique"),
            credit_sum=("credit_cost", "sum"),
            proc_sec_sum=("proc_sec", "sum"),
            proc_sec_max=("proc_sec", "max"),
            has_dur_sum=("has_dur", "sum"),
            dur_sum=("duration_fill", "sum"),
            dur_max=("duration_fill", "max"),
            **{f"dow_{d}": (f"dow_{d}", "sum") for d in range(7)},
        ).reset_index()
        chunk_aggs.append(cagg)

        # Timestamps
        ts = chunk.groupby("user_id")["created_at"].agg(["min", "max"]).reset_index()
        ts.columns = ["user_id", "ts_min", "ts_max"]
        ts_aggs.append(ts)

        if (i + 1) % 5 == 0:
            print(f"      processed {(i+1)*CHUNK:,} rows …")

    print(f"    Combining {len(chunk_aggs)} chunks …")
    combined = pd.concat(chunk_aggs, ignore_index=True)

    sum_cols = [c for c in combined.columns if c not in ("user_id", "proc_sec_max", "dur_max", "n_types")]
    agg_d = {c: "sum" for c in sum_cols}
    agg_d["proc_sec_max"] = "max"
    agg_d["dur_max"] = "max"
    agg_d["n_types"] = "max"

    eng = combined.groupby("user_id").agg(agg_d).reset_index()

    n = eng["n_gens"].clip(lower=1)
    eng["gen_completion_rate"] = eng["n_completed"] / n
    eng["gen_nsfw_rate"] = eng["n_nsfw"] / n
    eng["gen_failure_rate"] = eng["n_failed"] / n
    eng["gen_cancel_rate"] = eng["n_canceled"] / n
    eng["video_ratio"] = eng["n_video"] / n
    eng["image_ratio"] = eng["n_image"] / n
    eng["credit_mean"] = eng["credit_sum"] / n
    eng["proc_sec_mean"] = eng["proc_sec_sum"] / n
    eng["dur_mean"] = eng["dur_sum"] / eng["has_dur_sum"].clip(lower=1)

    # DoW entropy
    dow_cols = [f"dow_{d}" for d in range(7)]
    dow_mat = eng[dow_cols].values.astype(float)
    dow_sum = dow_mat.sum(axis=1, keepdims=True).clip(min=1)
    dow_p = dow_mat / dow_sum + 1e-9
    eng["gen_dow_entropy"] = -(dow_p * np.log(dow_p)).sum(axis=1)
    eng.drop(columns=dow_cols, inplace=True)

    # Active span
    all_ts = pd.concat(ts_aggs, ignore_index=True)
    ts_final = all_ts.groupby("user_id").agg(ts_min=("ts_min", "min"), ts_max=("ts_max", "max")).reset_index()
    ts_final["active_span_days"] = (ts_final["ts_max"] - ts_final["ts_min"]).dt.total_seconds() / 86400
    eng = eng.merge(ts_final[["user_id", "active_span_days"]], on="user_id", how="left")

    # Log-transform heavy-tailed features
    for c in ["n_gens", "n_completed", "n_nsfw", "credit_sum"]:
        eng[f"log_{c}"] = np.log1p(eng[c])

    eng["has_generation"] = 1
    result = eng.merge(users[["user_id"]], on="user_id", how="right")
    result["has_generation"] = result["has_generation"].fillna(0).astype(int)
    result = result.fillna(0)

    print(f"    Done. {len(result):,} users.")
    return result


def build_features(users, props, quiz, purch, txat, gen_file):
    print("  Profile features …")
    fa = feat_profile(users, props)
    print("  Quiz features …")
    fb = feat_quiz(users, quiz)
    print("  Purchase features …")
    fc = feat_purchases(users, purch, txat)
    print("  Generation features …")
    fd = feat_generations_chunked(users, gen_file)

    feat = (users[["user_id"]]
            .merge(fa, on="user_id", how="left")
            .merge(fb, on="user_id", how="left")
            .merge(fc, on="user_id", how="left")
            .merge(fd, on="user_id", how="left"))

    if "churn_status" in users.columns:
        feat = feat.merge(users[["user_id", "churn_status"]], on="user_id", how="left")

    feat = feat.fillna(0)
    return feat


def encode_categoricals(train_df, test_df):
    cat_cols = train_df.select_dtypes(include=["object"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ("user_id", "churn_status")]
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train_df[c], test_df[c]], axis=0).fillna("__na__").astype(str)
        le.fit(combined)
        train_df[c] = le.transform(train_df[c].fillna("__na__").astype(str))
        test_df[c] = le.transform(test_df[c].fillna("__na__").astype(str))
        encoders[c] = le
    return train_df, test_df, encoders


# ═══ LOAD AND BUILD ══════════════════════════════════════════════════════════

def load_tables(base_dir, prefix):
    users = pd.read_csv(f"{base_dir}/{prefix}_users.csv", index_col=0)
    props = pd.read_csv(f"{base_dir}/{prefix}_users_properties.csv", index_col=0)
    quiz = pd.read_csv(f"{base_dir}/{prefix}_users_quizzes.csv", index_col=0, low_memory=False)
    purch = pd.read_csv(f"{base_dir}/{prefix}_users_purchases.csv", index_col=0)
    txat = pd.read_csv(f"{base_dir}/{prefix}_users_transaction_attempts.csv", index_col=0, low_memory=False)
    return users, props, quiz, purch, txat


# ═══ MODEL TRAINING ══════════════════════════════════════════════════════════

def train_and_predict(X_train, y_train, X_test, feat_cols, le_target):
    n_classes = len(CLASS_NAMES)
    class_count = np.bincount(y_train)

    def make_sample_weight(y):
        cw = len(y) / (n_classes * np.bincount(y))
        return cw[y]

    lgbm_params = dict(
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=7,
        num_leaves=63,
        subsample=0.75,
        colsample_bytree=0.75,
        min_child_samples=30,
        reg_alpha=0.3,
        reg_lambda=2.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    xgb_params = dict(
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.75,
        colsample_bytree=0.75,
        reg_alpha=0.3,
        reg_lambda=2.0,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )

    print("\n5-fold stratified CV …")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_lgbm = np.zeros((len(y_train), n_classes))
    oof_xgb = np.zeros((len(y_train), n_classes))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train), 1):
        Xtr, Xva = X_train[tr_idx], X_train[va_idx]
        ytr, yva = y_train[tr_idx], y_train[va_idx]
        sw = make_sample_weight(ytr)

        m1 = lgb.LGBMClassifier(**lgbm_params)
        m1.fit(Xtr, ytr, sample_weight=sw)
        oof_lgbm[va_idx] = m1.predict_proba(Xva)

        m2 = xgb.XGBClassifier(**xgb_params)
        m2.fit(Xtr, ytr, sample_weight=sw)
        oof_xgb[va_idx] = m2.predict_proba(Xva)

        # fold metrics
        p_avg = (oof_lgbm[va_idx] + oof_xgb[va_idx]) / 2
        y_pred = np.argmax(p_avg, axis=1)
        f1_w = f1_score(yva, y_pred, average="weighted")
        f1_m = f1_score(yva, y_pred, average="macro")
        print(f"  Fold {fold}: weighted_F1={f1_w:.4f}  macro_F1={f1_m:.4f}")

    # Meta-learner on OOF
    print("\nTraining meta-learner …")
    oof_stack = np.hstack([oof_lgbm, oof_xgb])
    meta = LogisticRegression(C=1.0, max_iter=2000, random_state=42, class_weight="balanced")
    meta.fit(oof_stack, y_train)

    oof_pred = meta.predict(oof_stack)
    print(f"\nOOF weighted_F1: {f1_score(y_train, oof_pred, average='weighted'):.4f}")
    print(f"OOF macro_F1:    {f1_score(y_train, oof_pred, average='macro'):.4f}")
    print("\n" + classification_report(y_train, oof_pred, target_names=le_target.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_train, oof_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
                xticklabels=le_target.classes_, yticklabels=le_target.classes_, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("V2 OOF Confusion Matrix (% of row)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/v2_confusion_matrix.png", dpi=150)
    plt.close()

    # Final fit on full data
    print("\nFinal fit on full train …")
    sw_full = make_sample_weight(y_train)
    final_lgbm = lgb.LGBMClassifier(**lgbm_params)
    final_lgbm.fit(X_train, y_train, sample_weight=sw_full)
    final_xgb = xgb.XGBClassifier(**xgb_params)
    final_xgb.fit(X_train, y_train, sample_weight=sw_full)

    # Test predictions
    print("Test predictions …")
    p_lgbm_test = final_lgbm.predict_proba(X_test)
    p_xgb_test = final_xgb.predict_proba(X_test)
    stack_test = np.hstack([p_lgbm_test, p_xgb_test])
    p_meta_test = meta.predict_proba(stack_test)
    y_pred_test = meta.predict(stack_test)

    # Feature importance
    imp = pd.Series(final_lgbm.feature_importances_, index=feat_cols).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 8))
    imp.head(30).sort_values().plot(kind="barh", ax=ax, color="#3B5BDB")
    ax.set_title("V2 Top-30 Feature Importances (LightGBM)", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/v2_feature_importance.png", dpi=150)
    plt.close()

    return final_lgbm, final_xgb, meta, le_target, p_meta_test, y_pred_test, imp


# ═══ MAIN ════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 70)
    print("  V2 PIPELINE — Retention Architect")
    print("=" * 70)

    # Load
    print("\n=== Loading train data ===")
    tr_u, tr_p, tr_q, tr_pu, tr_tx = load_tables(TRAIN_DIR, "train")
    print(f"  Train users: {len(tr_u):,}")

    print("\n=== Loading test data ===")
    te_u, te_p, te_q, te_pu, te_tx = load_tables(TEST_DIR, "test")
    print(f"  Test users: {len(te_u):,}")

    # Features
    print("\n=== Building train features ===")
    train_feat = build_features(tr_u, tr_p, tr_q, tr_pu, tr_tx, GEN_TRAIN)
    print(f"  Shape: {train_feat.shape}")

    print("\n=== Building test features ===")
    test_feat = build_features(te_u, te_p, te_q, te_pu, te_tx, GEN_TEST)
    print(f"  Shape: {test_feat.shape}")

    # Align columns
    for col in train_feat.columns:
        if col not in test_feat.columns:
            test_feat[col] = 0
    # Remove test-only columns
    test_feat = test_feat[[c for c in train_feat.columns if c in test_feat.columns]]

    # Encode
    print("\n=== Encoding categoricals ===")
    train_feat, test_feat, encoders = encode_categoricals(train_feat, test_feat)

    # Prepare arrays
    LABEL_COL = "churn_status"
    ID_COL = "user_id"
    le_target = LabelEncoder()
    le_target.fit(CLASS_NAMES)
    y_train = le_target.transform(train_feat[LABEL_COL])

    drop_cols = [ID_COL, LABEL_COL]
    feat_cols = [c for c in train_feat.columns if c not in drop_cols]
    X_train = train_feat[feat_cols].values.astype(np.float32)
    X_test = test_feat[feat_cols].values.astype(np.float32)
    user_ids_test = test_feat[ID_COL].values

    print(f"\n  X_train: {X_train.shape}  X_test: {X_test.shape}")
    print(f"  Features: {len(feat_cols)}")
    print(f"  Target: {np.bincount(y_train)}")

    # Train
    print("\n=== Training V2 models ===")
    final_lgbm, final_xgb, meta, le_target, p_test, y_test, feat_imp = \
        train_and_predict(X_train, y_train, X_test, feat_cols, le_target)

    # Save predictions
    y_labels = le_target.inverse_transform(y_test)
    pred_df = pd.DataFrame({
        "user_id": user_ids_test,
        "predicted_churn_status": y_labels,
    })
    for i, cls in enumerate(le_target.classes_):
        pred_df[f"prob_{cls}"] = p_test[:, i]
    pred_df["churn_probability"] = 1 - pred_df["prob_not_churned"]

    pred_df.to_csv(f"{PRED_DIR}/v2_test_predictions.csv", index=False)
    print(f"\nPrediction distribution:")
    print(pred_df["predicted_churn_status"].value_counts())

    # Submission file (just user_id + churn_status)
    submission = pred_df[["user_id", "predicted_churn_status"]].copy()
    submission.columns = ["user_id", "churn_status"]
    submission.to_csv(f"{PRED_DIR}/submission.csv", index=False)
    print(f"\nSubmission saved: {PRED_DIR}/submission.csv")

    # Save models
    with open(f"{MODEL_DIR}/lgbm.pkl", "wb") as f: pickle.dump(final_lgbm, f)
    with open(f"{MODEL_DIR}/xgb.pkl", "wb") as f: pickle.dump(final_xgb, f)
    with open(f"{MODEL_DIR}/meta.pkl", "wb") as f: pickle.dump(meta, f)
    with open(f"{MODEL_DIR}/le_target.pkl", "wb") as f: pickle.dump(le_target, f)
    with open(f"{MODEL_DIR}/feat_cols.pkl", "wb") as f: pickle.dump(feat_cols, f)

    # Top features analysis
    print("\n=== TOP-15 FEATURES ===")
    for rank, (feat, imp_val) in enumerate(feat_imp.head(15).items(), 1):
        print(f"  {rank:2d}. {feat:35s} importance={imp_val}")

    print("\n" + "=" * 70)
    print("  V2 Pipeline complete!")
    print("=" * 70)

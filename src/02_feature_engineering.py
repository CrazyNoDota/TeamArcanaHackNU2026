"""
02_feature_engineering.py  —  Build feature matrices for train and test sets.

Features are grouped into 5 blocks:
  A. Profile         — subscription plan, country, quiz answers
  B. Engagement      — generation counts, completion rates, credit usage (14-day window)
  C. Payment health  — purchase amounts, failure rates, card metadata
  D. Temporal        — time between registration and first/last generation, gaps
  E. Onboarding      — quiz-derived signals (frustration, experience, role, flow)

Output:
  output/train_features.parquet
  output/test_features.parquet
  output/label_encoders.pkl
"""

import os, pickle, warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

TRAIN_DIR = "/home/crazynodota/Documents/higsfiledML/Train Data"
TEST_DIR  = "/home/crazynodota/Documents/higsfiledML/Test Data"
GEN_TRAIN = "/home/crazynodota/Documents/higsfiledML/train_users_generations.csv"
OUT_DIR   = "/home/crazynodota/Documents/higsfiledML/output"
os.makedirs(OUT_DIR, exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────────────
def safe_ratio(a, b, fill=0.0):
    return np.where(b > 0, a / b, fill)

def load_set(base_dir, gen_file, prefix):
    print(f"  Loading {prefix} tables …")
    users  = pd.read_csv(f"{base_dir}/{prefix}_users.csv", index_col=0)
    props  = pd.read_csv(f"{base_dir}/{prefix}_users_properties.csv", index_col=0)
    quiz   = pd.read_csv(f"{base_dir}/{prefix}_users_quizzes.csv", index_col=0)
    purch  = pd.read_csv(f"{base_dir}/{prefix}_users_purchases.csv", index_col=0)
    txat   = pd.read_csv(f"{base_dir}/{prefix}_users_transaction_attempts.csv", index_col=0)
    # gens is NOT loaded here — consumed chunk-by-chunk in feat_engagement
    return users, props, quiz, purch, txat, gen_file


# ── block A: profile features ──────────────────────────────────────────────────
def feat_profile(users, props):
    df = users[["user_id"]].merge(props, on="user_id", how="left")
    df["subscription_start_date"] = pd.to_datetime(df["subscription_start_date"], utc=True, errors="coerce")
    return df[["user_id", "subscription_plan", "country_code"]]


# ── block B: engagement features (vectorized chunked, memory-safe) ────────────
TOP_GEN_TYPES = ["image_model_2", "image_model_1", "video_model_1",
                 "video_model_2", "video_model_3", "upscale"]
TOP_AR        = ["9_16", "16_9", "1_1", "4_3", "3_4"]   # ':' replaced with '_'
AR_MAP        = {"9:16":"9_16","16:9":"16_9","1:1":"1_1","4:3":"4_3","3:4":"3_4"}

def feat_engagement(users, gen_file):
    """
    Process generations CSV in vectorized chunks (~1M rows each).
    Each chunk is fully aggregated with pandas groupby, then chunk-level
    aggregates are summed/reduced into a final per-user dataframe.
    Never holds more than one chunk in memory at once.
    """
    print(f"    Streaming {gen_file} …")

    # Accumulator dataframes stored as a list; merged at the end
    chunk_aggs = []
    ts_mins    = []
    ts_maxs    = []
    dow_aggs   = []

    CHUNK = 1_000_000
    for chunk_i, chunk in enumerate(pd.read_csv(gen_file, index_col=0, chunksize=CHUNK,
                                                 low_memory=False)):
        # --- derive columns ---
        chunk["created_at"]   = pd.to_datetime(chunk["created_at"],   utc=True, errors="coerce")
        chunk["completed_at"] = pd.to_datetime(chunk["completed_at"], utc=True, errors="coerce")
        chunk["credit_cost"]  = pd.to_numeric(chunk["credit_cost"],   errors="coerce").fillna(0.0)
        chunk["proc_sec"]     = (chunk["completed_at"] - chunk["created_at"]).dt.total_seconds().clip(lower=0).fillna(0.0)
        chunk["is_completed"] = (chunk["status"] == "completed").astype(np.int32)
        chunk["is_failed"]    = (chunk["status"] == "failed").astype(np.int32)

        # gen-type indicator columns
        for t in TOP_GEN_TYPES:
            chunk[f"gt_{t}"] = (chunk["generation_type"] == t).astype(np.int32)

        # aspect-ratio indicator columns
        chunk["ar_norm"] = chunk["aspect_ration"].map(AR_MAP)
        for ar in TOP_AR:
            chunk[f"ar_{ar}"] = (chunk["ar_norm"] == ar).astype(np.int32)

        # day-of-week indicators
        chunk["dow"] = chunk["created_at"].dt.dayofweek
        for d in range(7):
            chunk[f"dow_{d}"] = (chunk["dow"] == d).astype(np.int32)

        # --- aggregate this chunk ---
        agg_cols = (["is_completed","is_failed","credit_cost","proc_sec"]
                    + [f"gt_{t}" for t in TOP_GEN_TYPES]
                    + [f"ar_{ar}" for ar in TOP_AR]
                    + [f"dow_{d}" for d in range(7)])
        agg_dict = {c: "sum" for c in agg_cols}
        agg_dict["proc_sec_max"] = ("proc_sec", "max")
        agg_dict["gen_total"]    = ("generation_id", "count")
        agg_dict["n_gen_types"]  = ("generation_type", "nunique")

        cagg = chunk.groupby("user_id").agg(**{
            "gen_total":   ("generation_id", "count"),
            "n_gen_types": ("generation_type", "nunique"),
            "is_completed":("is_completed", "sum"),
            "is_failed":   ("is_failed",    "sum"),
            "credit_sum":  ("credit_cost",  "sum"),
            "proc_sec_sum":("proc_sec",     "sum"),
            "proc_sec_max":("proc_sec",     "max"),
            **{f"gt_{t}":  (f"gt_{t}",  "sum") for t in TOP_GEN_TYPES},
            **{f"ar_{ar}": (f"ar_{ar}", "sum") for ar in TOP_AR},
            **{f"dow_{d}": (f"dow_{d}", "sum") for d in range(7)},
        }).reset_index()
        chunk_aggs.append(cagg)

        # timestamps — keep min/max per chunk per user
        ts = chunk.groupby("user_id")["created_at"].agg(["min","max"]).reset_index()
        ts.columns = ["user_id","ts_min","ts_max"]
        ts_mins.append(ts[["user_id","ts_min"]])
        ts_maxs.append(ts[["user_id","ts_max"]])

        if (chunk_i + 1) % 10 == 0:
            print(f"      processed {(chunk_i+1)*CHUNK:,} rows …")

    print(f"    Combining {len(chunk_aggs)} chunk aggregates …")

    # --- combine all chunk aggregates ---
    combined = pd.concat(chunk_aggs, ignore_index=True)
    num_cols = [c for c in combined.columns if c != "user_id"]

    # for max cols, we need a two-pass; we stored proc_sec_max per chunk
    max_cols  = ["proc_sec_max"]
    sum_cols  = [c for c in num_cols if c not in max_cols + ["n_gen_types"]]

    agg_final_dict = {c: "sum" for c in sum_cols}
    agg_final_dict["proc_sec_max"] = "max"
    agg_final_dict["n_gen_types"]  = "max"  # upper-bound approximation

    eng = combined.groupby("user_id").agg(agg_final_dict).reset_index()

    # derived rates
    n = eng["gen_total"].clip(lower=1)
    eng["gen_completion_rate"] = eng["is_completed"] / n
    eng["gen_failure_rate"]    = eng["is_failed"]    / n
    eng["credit_mean"]         = eng["credit_sum"]   / n
    eng["proc_sec_mean"]       = eng["proc_sec_sum"] / n
    for t in TOP_GEN_TYPES:
        eng[f"gen_type_{t}"] = eng[f"gt_{t}"] / n
        eng.drop(columns=[f"gt_{t}"], inplace=True)
    for ar in TOP_AR:
        eng[f"ar_pct_{ar}"] = eng[f"ar_{ar}"] / n

    # day-of-week entropy
    dow_cols = [f"dow_{d}" for d in range(7)]
    dow_mat  = eng[dow_cols].values.astype(float)
    dow_sum  = dow_mat.sum(axis=1, keepdims=True).clip(min=1)
    dow_p    = dow_mat / dow_sum + 1e-9
    eng["gen_dow_entropy"] = -(dow_p * np.log(dow_p)).sum(axis=1)
    eng.drop(columns=dow_cols, inplace=True)

    # active span in days
    all_mins = pd.concat(ts_mins).groupby("user_id")["ts_min"].min().reset_index()
    all_maxs = pd.concat(ts_maxs).groupby("user_id")["ts_max"].max().reset_index()
    ts_final = all_mins.merge(all_maxs, on="user_id")
    ts_final["active_span_days"] = (ts_final["ts_max"] - ts_final["ts_min"]).dt.total_seconds() / 86400
    eng = eng.merge(ts_final[["user_id","active_span_days"]], on="user_id", how="left")

    print(f"    Done. {len(eng):,} unique users.")
    return eng.merge(users[["user_id"]], on="user_id", how="right").fillna(0)


# ── block C: payment features ─────────────────────────────────────────────────
def feat_payment(users, purch, txat):
    # purchases
    p = purch.copy()
    p["purchase_time"] = pd.to_datetime(p["purchase_time"], utc=True, errors="coerce")
    p["purchase_amount_dollars"] = pd.to_numeric(p["purchase_amount_dollars"], errors="coerce").fillna(0)

    pu = p.groupby("user_id").agg(
        n_purchases      = ("transaction_id",        "count"),
        total_spend      = ("purchase_amount_dollars","sum"),
        mean_purchase    = ("purchase_amount_dollars","mean"),
        max_purchase     = ("purchase_amount_dollars","max"),
        n_purchase_types = ("purchase_type",          "nunique"),
    ).reset_index()

    # subscription vs credits split
    pu_types = (p.groupby(["user_id","purchase_type"]).size()
                  .unstack(fill_value=0).reset_index())
    # normalise column names
    pu_types.columns = ["user_id"] + [f"ptype_{c}".replace(" ","_").lower()
                                       for c in pu_types.columns[1:]]
    pu = pu.merge(pu_types, on="user_id", how="left")

    # transaction attempts
    t = txat.copy()
    t["is_failed"] = (t["failure_code"].notna() & (t["failure_code"] != "")).astype(int)

    # link to user via purchases
    link = purch[["user_id","transaction_id"]].drop_duplicates()
    t = t.merge(link, on="transaction_id", how="left")

    # top card brands
    top_brands = t["card_brand"].value_counts().nlargest(6).index.tolist()
    for b in top_brands:
        t[f"card_{b}"] = (t["card_brand"] == b).astype(int)

    # top failure codes
    top_fc = (t[t["is_failed"]==1]["failure_code"].value_counts()
                .nlargest(8).index.tolist())
    for fc in top_fc:
        safe = fc.replace(" ","_").replace("-","_")
        t[f"fc_{safe}"] = ((t["failure_code"] == fc) & (t["is_failed"]==1)).astype(int)

    bool_cols = ["is_3d_secure","is_prepaid","is_virtual","is_business",
                 "is_3d_secure_authenticated"]
    for c in bool_cols:
        if c in t.columns:
            t[c] = t[c].map({"True":1,"False":0,True:1,False:0}).fillna(0).astype(int)

    txu_agg = {"n_attempts":("transaction_id","count"),
               "n_failed":  ("is_failed",     "sum")}
    for c in bool_cols:
        if c in t.columns:
            txu_agg[f"mean_{c}"] = (c, "mean")
    for col in [c for c in t.columns if c.startswith("card_") or c.startswith("fc_")]:
        txu_agg[col] = (col, "sum")

    tu = t.groupby("user_id").agg(**txu_agg).reset_index()
    tu["txn_failure_rate"] = safe_ratio(tu["n_failed"], tu["n_attempts"])

    # card_country != billing_country flag
    if "card_country" in t.columns and "billing_address_country" in t.columns:
        t["geo_mismatch"] = (t["card_country"] != t["billing_address_country"]).astype(int)
        gm = t.groupby("user_id")["geo_mismatch"].mean().reset_index()
        gm.columns = ["user_id","geo_mismatch_rate"]
        tu = tu.merge(gm, on="user_id", how="left")

    pay = users[["user_id"]].merge(pu, on="user_id", how="left").merge(tu, on="user_id", how="left")
    pay = pay.fillna(0)
    return pay


# ── block D+E: quiz / onboarding features ────────────────────────────────────
def feat_quiz(users, quiz):
    q = users[["user_id"]].merge(quiz, on="user_id", how="left")
    cat_cols = ["source","flow_type","experience","usage_plan","frustration",
                "first_feature","role"]
    for c in cat_cols:
        if c in q.columns:
            q[c] = q[c].fillna("unknown")
    num_cols = ["team_size"]
    for c in num_cols:
        if c in q.columns:
            q[c] = pd.to_numeric(q[c], errors="coerce").fillna(0)
    return q


# ── assemble full feature matrix ───────────────────────────────────────────────
def build_features(users, props, quiz, purch, txat, gen_file):
    print("  Building profile features …")
    fa = feat_profile(users, props)
    print("  Building engagement features …")
    fb = feat_engagement(users, gen_file)
    # drop timestamp cols before merge
    fb = fb.drop(columns=["first_gen_ts","last_gen_ts"], errors="ignore")
    print("  Building payment features …")
    fc = feat_payment(users, purch, txat)
    print("  Building quiz features …")
    fd = feat_quiz(users, quiz)

    feat = (users[["user_id"]]
            .merge(fa, on="user_id", how="left")
            .merge(fb, on="user_id", how="left")
            .merge(fc, on="user_id", how="left")
            .merge(fd, on="user_id", how="left"))

    if "churn_status" in users.columns:
        feat = feat.merge(users[["user_id","churn_status"]], on="user_id", how="left")

    return feat


# ── label encode categoricals ─────────────────────────────────────────────────
def encode_features(train_feat, test_feat):
    cat_cols = train_feat.select_dtypes(include=["object"]).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ("user_id","churn_status")]
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train_feat[c], test_feat[c]], axis=0).fillna("__na__").astype(str)
        le.fit(combined)
        train_feat[c] = le.transform(train_feat[c].fillna("__na__").astype(str))
        test_feat[c]  = le.transform(test_feat[c].fillna("__na__").astype(str))
        encoders[c] = le
    return train_feat, test_feat, encoders


# ═══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=== TRAIN SET ===")
    tr_users, tr_props, tr_quiz, tr_purch, tr_txat, tr_gens = load_set(
        TRAIN_DIR, GEN_TRAIN, "train")

    print("=== TEST SET ===")
    te_users, te_props, te_quiz, te_purch, te_txat, te_gens = load_set(
        TEST_DIR,
        f"{TEST_DIR}/test_users_generations.csv",
        "test")

    print("\n=== Building train features ===")
    train_feat = build_features(tr_users, tr_props, tr_quiz, tr_purch, tr_txat, tr_gens)

    print("\n=== Building test features ===")
    test_feat  = build_features(te_users, te_props, te_quiz, te_purch, te_txat, te_gens)

    print("\n=== Aligning test columns to train ===")
    # Add any columns present in train but missing from test (fill with 0)
    for col in train_feat.columns:
        if col not in test_feat.columns:
            test_feat[col] = 0
    # Keep only train columns in test (same order)
    test_feat = test_feat[train_feat.columns.tolist()]
    print(f"  Aligned — train: {train_feat.shape}  test: {test_feat.shape}")

    print("\n=== Encoding categoricals ===")
    train_feat, test_feat, encoders = encode_features(train_feat, test_feat)

    print(f"\nTrain feature matrix: {train_feat.shape}")
    print(f"Test  feature matrix: {test_feat.shape}")
    print("Columns:", train_feat.columns.tolist()[:20], "…")

    train_feat.to_parquet(f"{OUT_DIR}/train_features.parquet", index=False)
    test_feat.to_parquet( f"{OUT_DIR}/test_features.parquet",  index=False)
    with open(f"{OUT_DIR}/label_encoders.pkl","wb") as f:
        pickle.dump(encoders, f)

    print("\nFeature engineering complete.")
    print(f"  Saved: output/train_features.parquet  ({train_feat.shape})")
    print(f"  Saved: output/test_features.parquet   ({test_feat.shape})")
    print(f"  Saved: output/label_encoders.pkl")

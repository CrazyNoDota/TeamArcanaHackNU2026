"""
v3_pipeline.py — Hierarchical model with engagement decay features

Key changes from v2:
  1. Engagement decay (week1 vs week2 activity)
  2. Hierarchical: Model A (churn/not_churn) → Model B (vol/invol among churners)
  3. Target encoding for country (5-fold to prevent leakage)
  4. NSFW features, only-week1 flag, binge detector
  5. Optimized for weighted_f1_score
"""

import os, pickle, warnings, gc
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression

import lightgbm as lgb
import xgboost as xgb

TRAIN_DIR = "/home/crazynodota/Documents/higsfiledML/Train Data"
TEST_DIR  = "/home/crazynodota/Documents/higsfiledML/Test Data"
GEN_TRAIN = "/home/crazynodota/Documents/higsfiledML/train_users_generations.csv"
GEN_TEST  = "/home/crazynodota/Documents/higsfiledML/Test Data/test_users_generations.csv"
OUT_DIR   = "/home/crazynodota/Documents/higsfiledML/output"
MODEL_DIR = f"{OUT_DIR}/models_v3"
PRED_DIR  = f"{OUT_DIR}/predictions"
PLOT_DIR  = f"{OUT_DIR}/plots"
os.makedirs(MODEL_DIR, exist_ok=True)

CLASS_NAMES = ["invol_churn", "not_churned", "vol_churn"]


# ═══════════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════════

def load_tables(base_dir, prefix):
    users = pd.read_csv(f"{base_dir}/{prefix}_users.csv", index_col=0)
    props = pd.read_csv(f"{base_dir}/{prefix}_users_properties.csv", index_col=0)
    quiz  = pd.read_csv(f"{base_dir}/{prefix}_users_quizzes.csv", index_col=0, low_memory=False)
    purch = pd.read_csv(f"{base_dir}/{prefix}_users_purchases.csv", index_col=0)
    txat  = pd.read_csv(f"{base_dir}/{prefix}_users_transaction_attempts.csv", index_col=0, low_memory=False)
    return users, props, quiz, purch, txat


def build_generation_features(users, props, gen_file):
    """Stream generations and compute per-user features including temporal decay."""
    print(f"    Streaming {gen_file} …")

    props_dt = props.copy()
    props_dt['subscription_start_date'] = pd.to_datetime(
        props_dt['subscription_start_date'], utc=True, errors='coerce')
    sub_start = dict(zip(props_dt['user_id'], props_dt['subscription_start_date']))

    chunk_aggs = []
    ts_aggs = []
    CHUNK = 2_000_000

    for ci, chunk in enumerate(pd.read_csv(gen_file, index_col=0, chunksize=CHUNK, low_memory=False)):
        chunk['created_at'] = pd.to_datetime(chunk['created_at'], utc=True, errors='coerce')
        chunk['completed_at'] = pd.to_datetime(chunk['completed_at'], utc=True, errors='coerce')
        chunk['credit_cost'] = pd.to_numeric(chunk['credit_cost'], errors='coerce').fillna(0)
        chunk['duration'] = pd.to_numeric(chunk['duration'], errors='coerce')

        # Day offset from subscription start
        chunk['sub_start'] = chunk['user_id'].map(sub_start)
        chunk['day_offset'] = (chunk['created_at'] - chunk['sub_start']).dt.total_seconds() / 86400

        # Status flags
        chunk['is_completed'] = (chunk['status'] == 'completed').astype(np.int32)
        chunk['is_nsfw']      = (chunk['status'] == 'nsfw').astype(np.int32)
        chunk['is_failed']    = (chunk['status'] == 'failed').astype(np.int32)
        chunk['is_canceled']  = (chunk['status'] == 'canceled').astype(np.int32)
        chunk['is_video']     = chunk['generation_type'].str.contains('video', na=False).astype(np.int32)

        # Temporal splits
        chunk['is_week1']  = (chunk['day_offset'] < 7).astype(np.int32)
        chunk['is_week2']  = (chunk['day_offset'] >= 7).astype(np.int32)
        chunk['is_day1_3'] = (chunk['day_offset'] < 3).astype(np.int32)
        chunk['is_day12_14'] = (chunk['day_offset'] >= 11).astype(np.int32)

        # Processing time
        chunk['proc_sec'] = (chunk['completed_at'] - chunk['created_at']).dt.total_seconds().clip(lower=0).fillna(0)
        chunk['has_dur'] = chunk['duration'].notna().astype(np.int32)
        chunk['dur_fill'] = chunk['duration'].fillna(0)

        # Pre-compute NSFW × week interactions
        chunk['nsfw_w1'] = (chunk['is_nsfw'] & chunk['is_week1']).astype(np.int32)
        chunk['nsfw_w2'] = (chunk['is_nsfw'] & chunk['is_week2']).astype(np.int32)

        # DoW
        chunk['dow'] = chunk['created_at'].dt.dayofweek
        for d in range(7):
            chunk[f'dow_{d}'] = (chunk['dow'] == d).astype(np.int32)

        cagg = chunk.groupby('user_id').agg(
            n_gens=('status', 'count'),
            n_completed=('is_completed', 'sum'),
            n_nsfw=('is_nsfw', 'sum'),
            n_failed=('is_failed', 'sum'),
            n_canceled=('is_canceled', 'sum'),
            n_video=('is_video', 'sum'),
            n_types=('generation_type', 'nunique'),
            credit_sum=('credit_cost', 'sum'),
            proc_sec_sum=('proc_sec', 'sum'),
            proc_sec_max=('proc_sec', 'max'),
            has_dur_sum=('has_dur', 'sum'),
            dur_sum=('dur_fill', 'sum'),
            dur_max=('dur_fill', 'max'),
            # Temporal splits
            n_week1=('is_week1', 'sum'),
            n_week2=('is_week2', 'sum'),
            n_day1_3=('is_day1_3', 'sum'),
            n_day12_14=('is_day12_14', 'sum'),
            # NSFW in each half (pre-computed columns)
            n_nsfw_w1=('nsfw_w1', 'sum'),
            n_nsfw_w2=('nsfw_w2', 'sum'),
            # DoW
            **{f'dow_{d}': (f'dow_{d}', 'sum') for d in range(7)},
        ).reset_index()
        chunk_aggs.append(cagg)

        ts = chunk.groupby('user_id')['created_at'].agg(['min', 'max']).reset_index()
        ts.columns = ['user_id', 'ts_min', 'ts_max']
        ts_aggs.append(ts)

        if (ci + 1) % 5 == 0:
            print(f"      processed {(ci+1)*CHUNK:,} rows …")

    print(f"    Combining {len(chunk_aggs)} chunks …")
    combined = pd.concat(chunk_aggs, ignore_index=True)

    # Sum everything except max columns
    max_cols = ['proc_sec_max', 'dur_max', 'n_types']
    sum_cols = [c for c in combined.columns if c not in ['user_id'] + max_cols]
    agg_d = {c: 'sum' for c in sum_cols}
    agg_d['proc_sec_max'] = 'max'
    agg_d['dur_max'] = 'max'
    agg_d['n_types'] = 'max'

    eng = combined.groupby('user_id').agg(agg_d).reset_index()

    n = eng['n_gens'].clip(lower=1)

    # Rates
    eng['completion_rate'] = eng['n_completed'] / n
    eng['nsfw_rate']       = eng['n_nsfw'] / n
    eng['failure_rate']    = eng['n_failed'] / n
    eng['cancel_rate']     = eng['n_canceled'] / n
    eng['video_ratio']     = eng['n_video'] / n
    eng['credit_mean']     = eng['credit_sum'] / n
    eng['proc_sec_mean']   = eng['proc_sec_sum'] / n
    eng['dur_mean']        = eng['dur_sum'] / eng['has_dur_sum'].clip(lower=1)

    # Temporal features
    w1 = eng['n_week1'].clip(lower=1)
    w2 = eng['n_week2']
    eng['week2_over_week1'] = w2 / w1
    eng['week2_over_week1'] = eng['week2_over_week1'].clip(upper=10)
    eng['only_week1']       = ((eng['n_week1'] > 0) & (eng['n_week2'] == 0)).astype(int)
    eng['only_week2']       = ((eng['n_week1'] == 0) & (eng['n_week2'] > 0)).astype(int)
    eng['day1_3_ratio']     = eng['n_day1_3'] / n
    eng['day12_14_ratio']   = eng['n_day12_14'] / n
    eng['early_late_ratio'] = eng['n_day1_3'] / eng['n_day12_14'].clip(lower=1)
    eng['early_late_ratio'] = eng['early_late_ratio'].clip(upper=100)

    # NSFW split
    eng['nsfw_w1_rate'] = eng['n_nsfw_w1'] / w1
    eng['nsfw_w2_rate'] = eng['n_nsfw_w2'] / eng['n_week2'].clip(lower=1)

    # Log transforms
    for c in ['n_gens', 'n_completed', 'n_nsfw', 'credit_sum', 'n_video']:
        eng[f'log_{c}'] = np.log1p(eng[c])

    # DoW entropy
    dow_cols = [f'dow_{d}' for d in range(7)]
    dow_mat = eng[dow_cols].values.astype(float)
    dow_sum = dow_mat.sum(axis=1, keepdims=True).clip(min=1)
    dow_p = dow_mat / dow_sum + 1e-9
    eng['dow_entropy'] = -(dow_p * np.log(dow_p)).sum(axis=1)
    eng.drop(columns=dow_cols, inplace=True)

    # Active span
    all_ts = pd.concat(ts_aggs, ignore_index=True)
    ts_f = all_ts.groupby('user_id').agg(ts_min=('ts_min', 'min'), ts_max=('ts_max', 'max')).reset_index()
    ts_f['active_span_days'] = (ts_f['ts_max'] - ts_f['ts_min']).dt.total_seconds() / 86400
    eng = eng.merge(ts_f[['user_id', 'active_span_days']], on='user_id', how='left')

    eng['has_generation'] = 1
    result = eng.merge(users[['user_id']], on='user_id', how='right')
    result['has_generation'] = result['has_generation'].fillna(0).astype(int)
    result = result.fillna(0)
    print(f"    Done. {len(result):,} users.")
    return result


def build_purchase_features(users, purch, txat):
    p = purch.copy()
    p['purchase_amount_dollars'] = pd.to_numeric(p['purchase_amount_dollars'], errors='coerce').fillna(0)

    pu = p.groupby('user_id').agg(
        n_purchases=('transaction_id', 'count'),
        total_spend=('purchase_amount_dollars', 'sum'),
        mean_spend=('purchase_amount_dollars', 'mean'),
        max_spend=('purchase_amount_dollars', 'max'),
    ).reset_index()

    for pt in ['Subscription Create', 'Subscription Update', 'Credits package', 'Upsell']:
        col = 'n_' + pt.lower().replace(' ', '_')
        cnt = p[p['purchase_type'] == pt].groupby('user_id').size().reset_index(name=col)
        pu = pu.merge(cnt, on='user_id', how='left')

    pu['has_credits'] = (pu.get('n_credits_package', pd.Series(0)) > 0).astype(int)
    pu['has_upsell'] = (pu.get('n_upsell', pd.Series(0)) > 0).astype(int)
    pu['has_sub_update'] = (pu.get('n_subscription_update', pd.Series(0)) > 0).astype(int)

    # Card features from successful transactions
    link = purch[['user_id', 'transaction_id']].drop_duplicates()
    t = txat.merge(link, on='transaction_id', how='inner')

    for c in ['is_3d_secure', 'is_3d_secure_authenticated', 'is_prepaid', 'is_virtual', 'is_business']:
        if c in t.columns:
            t[c] = t[c].map({'True': 1, 'False': 0, True: 1, False: 0}).fillna(0).astype(int)

    for ft in ['debit', 'credit', 'prepaid']:
        t[f'card_{ft}'] = (t['card_funding'] == ft).astype(int)

    t['has_wallet'] = (~t['digital_wallet'].isin(['none', ''])).fillna(0).astype(int)
    t['cvc_passed'] = (t['cvc_check'] == 'pass').astype(int)
    t['cvc_not_provided'] = (t['cvc_check'] == 'not_provided').astype(int)
    t['geo_mismatch'] = (t['card_country'] != t['billing_address_country']).astype(int)

    for brand in ['visa', 'mc', 'amex']:
        t[f'brand_{brand}'] = (t['card_brand'] == brand).astype(int)

    txu = t.groupby('user_id').agg(
        n_txn=('transaction_id', 'count'),
        card_debit_rate=('card_debit', 'mean'),
        card_credit_rate=('card_credit', 'mean'),
        card_prepaid_rate=('card_prepaid', 'mean'),
        has_wallet_rate=('has_wallet', 'mean'),
        is_3ds_rate=('is_3d_secure', 'mean'),
        is_prepaid_any=('is_prepaid', 'max'),
        is_virtual_any=('is_virtual', 'max'),
        is_business_any=('is_business', 'max'),
        cvc_pass_rate=('cvc_passed', 'mean'),
        cvc_np_rate=('cvc_not_provided', 'mean'),
        geo_mismatch_rate=('geo_mismatch', 'mean'),
        brand_visa=('brand_visa', 'mean'),
        brand_mc=('brand_mc', 'mean'),
        brand_amex=('brand_amex', 'mean'),
    ).reset_index()

    pay = users[['user_id']].merge(pu, on='user_id', how='left').merge(txu, on='user_id', how='left')
    pay['has_purchase'] = (pay['n_purchases'] > 0).astype(int)
    pay = pay.fillna(0)
    return pay


def build_quiz_features(users, quiz):
    q = users[['user_id']].merge(quiz, on='user_id', how='left')

    quiz_cols = ['source', 'flow_type', 'team_size', 'experience',
                 'usage_plan', 'frustration', 'first_feature', 'role']
    for c in quiz_cols:
        if c in q.columns:
            q[f'has_{c}'] = q[c].notna().astype(int)

    q['quiz_fill_count'] = sum(q.get(f'has_{c}', 0) for c in quiz_cols)

    # Experience numeric
    q['experience_num'] = q['experience'].map(
        {'beginner': 0, 'intermediate': 1, 'advanced': 2, 'expert': 3}).fillna(-1)

    # Team size numeric
    ts_map = {'1': 1, 'solo': 1, 'small': 5, '2-10': 5, '11-50': 30,
              'growing': 30, '51-500': 200, 'midsize': 200,
              '501-2000': 1000, '2001-5000': 3000, '5000+': 5000,
              'enterprise': 5000, 'large': 5000}
    q['team_size_num'] = q['team_size'].map(ts_map).fillna(0)
    q['is_solo'] = (q['team_size_num'] <= 1).astype(int)

    # Frustration groups
    frust_map = {
        'inconsistent': 'inconsistent', 'Inconsistent results': 'inconsistent',
        'high-cost': 'high_cost', 'High cost of top models': 'high_cost',
        'limited': 'limited', 'Limited generations': 'limited',
        'hard-prompt': 'hard_prompt', 'Hard to prompt': 'hard_prompt',
        'confusing': 'confusing', 'AI is confusing to me': 'confusing',
        'other': 'other_frust', 'Other': 'other_frust',
    }
    q['frustration_grp'] = q['frustration'].map(frust_map).fillna('missing')

    # Source groups
    top_src = q['source'].value_counts().nlargest(10).index
    q['source_grp'] = q['source'].where(q['source'].isin(top_src), 'other_src').fillna('missing')

    # Usage plan
    q['usage_plan_cat'] = q['usage_plan'].fillna('missing')

    # First feature
    top_ff = q['first_feature'].value_counts().nlargest(5).index
    q['first_feature_grp'] = q['first_feature'].where(
        q['first_feature'].isin(top_ff), 'other_ff').fillna('missing')

    # Role groups
    top_roles = q['role'].value_counts().nlargest(10).index
    q['role_grp'] = q['role'].where(q['role'].isin(top_roles), 'other_role').fillna('missing')

    keep = ['user_id', 'quiz_fill_count', 'experience_num', 'team_size_num', 'is_solo',
            'frustration_grp', 'source_grp', 'usage_plan_cat', 'first_feature_grp', 'role_grp']
    keep += [f'has_{c}' for c in quiz_cols if f'has_{c}' in q.columns]
    return q[[c for c in keep if c in q.columns]]


def build_profile_features(users, props):
    df = users[['user_id']].merge(props, on='user_id', how='left')
    plan_map = {'Higgsfield Basic': 0, 'Higgsfield Creator': 1,
                'Higgsfield Pro': 2, 'Higgsfield Ultimate': 3}
    df['plan_tier'] = df['subscription_plan'].map(plan_map).fillna(-1).astype(int)
    # Country — keep as-is for target encoding later
    df['country_code'] = df['country_code'].fillna('unknown')
    return df[['user_id', 'plan_tier', 'country_code']]


def target_encode_oof(train_df, test_df, col, target, n_splits=5, smoothing=10):
    """Target encode a column using OOF to prevent leakage."""
    global_mean = train_df[target].mean()
    train_df[f'{col}_te'] = global_mean
    test_df[f'{col}_te'] = global_mean

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for tr_idx, va_idx in skf.split(train_df, train_df[target]):
        tr = train_df.iloc[tr_idx]
        stats = tr.groupby(col)[target].agg(['mean', 'count'])
        smooth_mean = (stats['mean'] * stats['count'] + global_mean * smoothing) / (stats['count'] + smoothing)
        train_df.loc[train_df.index[va_idx], f'{col}_te'] = \
            train_df.iloc[va_idx][col].map(smooth_mean).fillna(global_mean)

    # Test: use full train stats
    stats = train_df.groupby(col)[target].agg(['mean', 'count'])
    smooth_mean = (stats['mean'] * stats['count'] + global_mean * smoothing) / (stats['count'] + smoothing)
    test_df[f'{col}_te'] = test_df[col].map(smooth_mean).fillna(global_mean)
    return train_df, test_df


def build_all_features(users, props, quiz, purch, txat, gen_file):
    print("  Profile …")
    fa = build_profile_features(users, props)
    print("  Quiz …")
    fb = build_quiz_features(users, quiz)
    print("  Purchases …")
    fc = build_purchase_features(users, purch, txat)
    print("  Generations …")
    fd = build_generation_features(users, props, gen_file)

    feat = (users[['user_id']]
            .merge(fa, on='user_id', how='left')
            .merge(fb, on='user_id', how='left')
            .merge(fc, on='user_id', how='left')
            .merge(fd, on='user_id', how='left'))

    if 'churn_status' in users.columns:
        feat = feat.merge(users[['user_id', 'churn_status']], on='user_id', how='left')

    return feat.fillna(0)


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL
# ═══════════════════════════════════════════════════════════════════════════════

def train_hierarchical(X_train, y_train_3class, X_test, feat_cols):
    """
    Hierarchical approach:
      Model A: churn (1) vs not_churn (0)
      Model B: vol_churn (1) vs invol_churn (0) — only on churned users
    Also trains a flat 3-class model.
    Final prediction = ensemble of hierarchical + flat.
    """
    # Binary targets
    y_binary = (y_train_3class != 1).astype(int)  # 1=churn, 0=not_churn (class 1 = not_churned)
    y_churn_type = y_train_3class.copy()  # 0=invol, 2=vol among churners
    churn_mask = y_binary == 1

    def sw(y):
        n_cls = len(np.unique(y))
        cc = np.bincount(y)
        return np.array([len(y) / (n_cls * cc[c]) for c in y])

    lgbm_base = dict(
        n_estimators=1500, learning_rate=0.025, max_depth=7, num_leaves=63,
        subsample=0.7, colsample_bytree=0.7, min_child_samples=30,
        reg_alpha=0.5, reg_lambda=3.0, class_weight='balanced',
        random_state=42, n_jobs=-1, verbose=-1,
    )
    xgb_base = dict(
        n_estimators=1500, learning_rate=0.025, max_depth=6,
        subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.5, reg_lambda=3.0,
        use_label_encoder=False, eval_metric='logloss',
        random_state=42, n_jobs=-1, verbosity=0,
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # ── Model A: churn vs not_churn ──────────────────────────────────────────
    print("\n  Model A: churn vs not_churn")
    oof_A_lgbm = np.zeros(len(y_binary))
    oof_A_xgb  = np.zeros(len(y_binary))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_binary), 1):
        m1 = lgb.LGBMClassifier(**lgbm_base)
        m1.fit(X_train[tr_idx], y_binary[tr_idx], sample_weight=sw(y_binary[tr_idx]))
        oof_A_lgbm[va_idx] = m1.predict_proba(X_train[va_idx])[:, 1]

        m2 = xgb.XGBClassifier(**xgb_base)
        m2.fit(X_train[tr_idx], y_binary[tr_idx], sample_weight=sw(y_binary[tr_idx]))
        oof_A_xgb[va_idx] = m2.predict_proba(X_train[va_idx])[:, 1]

        p_avg = (oof_A_lgbm[va_idx] + oof_A_xgb[va_idx]) / 2
        f1 = f1_score(y_binary[va_idx], (p_avg > 0.5).astype(int), average='binary')
        print(f"    Fold {fold}: F1(churn)={f1:.4f}")

    oof_A = (oof_A_lgbm + oof_A_xgb) / 2

    # ── Model B: vol vs invol (only churners) ───────────────────────────────
    print("\n  Model B: vol_churn vs invol_churn (churners only)")
    X_churn = X_train[churn_mask]
    y_vol = (y_churn_type[churn_mask] == 2).astype(int)  # 1=vol, 0=invol
    oof_B_lgbm = np.zeros(len(y_vol))
    oof_B_xgb  = np.zeros(len(y_vol))

    skf2 = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr_idx, va_idx) in enumerate(skf2.split(X_churn, y_vol), 1):
        m1 = lgb.LGBMClassifier(**lgbm_base)
        m1.fit(X_churn[tr_idx], y_vol[tr_idx], sample_weight=sw(y_vol[tr_idx]))
        oof_B_lgbm[va_idx] = m1.predict_proba(X_churn[va_idx])[:, 1]

        m2 = xgb.XGBClassifier(**xgb_base)
        m2.fit(X_churn[tr_idx], y_vol[tr_idx], sample_weight=sw(y_vol[tr_idx]))
        oof_B_xgb[va_idx] = m2.predict_proba(X_churn[va_idx])[:, 1]

        p_avg = (oof_B_lgbm[va_idx] + oof_B_xgb[va_idx]) / 2
        f1 = f1_score(y_vol[va_idx], (p_avg > 0.5).astype(int), average='binary')
        print(f"    Fold {fold}: F1(vol)={f1:.4f}")

    oof_B = (oof_B_lgbm + oof_B_xgb) / 2

    # ── Flat 3-class model ───────────────────────────────────────────────────
    print("\n  Model C: Flat 3-class")
    lgbm_3c = dict(**lgbm_base)
    xgb_3c  = dict(**xgb_base); xgb_3c['eval_metric'] = 'mlogloss'
    oof_C_lgbm = np.zeros((len(y_train_3class), 3))
    oof_C_xgb  = np.zeros((len(y_train_3class), 3))

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_train_3class), 1):
        m1 = lgb.LGBMClassifier(**lgbm_3c)
        m1.fit(X_train[tr_idx], y_train_3class[tr_idx], sample_weight=sw(y_train_3class[tr_idx]))
        oof_C_lgbm[va_idx] = m1.predict_proba(X_train[va_idx])

        m2 = xgb.XGBClassifier(**xgb_3c)
        m2.fit(X_train[tr_idx], y_train_3class[tr_idx], sample_weight=sw(y_train_3class[tr_idx]))
        oof_C_xgb[va_idx] = m2.predict_proba(X_train[va_idx])

        p_avg = (oof_C_lgbm[va_idx] + oof_C_xgb[va_idx]) / 2
        f1_w = f1_score(y_train_3class[va_idx], np.argmax(p_avg, axis=1), average='weighted')
        f1_m = f1_score(y_train_3class[va_idx], np.argmax(p_avg, axis=1), average='macro')
        print(f"    Fold {fold}: wF1={f1_w:.4f}  mF1={f1_m:.4f}")

    oof_C = (oof_C_lgbm + oof_C_xgb) / 2

    # ── Combine hierarchical into 3-class probas ────────────────────────────
    # P(invol) = P(churn) * P(invol|churn)
    # P(vol)   = P(churn) * P(vol|churn)
    # P(not)   = 1 - P(churn)
    oof_hier = np.zeros((len(y_train_3class), 3))
    oof_hier[:, 1] = 1 - oof_A  # not_churned

    # For churners, fill in vol/invol; for non-churners, use priors
    oof_B_full = np.full(len(y_train_3class), 0.5)
    oof_B_full[churn_mask] = oof_B
    oof_hier[:, 2] = oof_A * oof_B_full      # vol_churn
    oof_hier[:, 0] = oof_A * (1 - oof_B_full) # invol_churn

    # ── Ensemble: hierarchical + flat via meta-learner ───────────────────────
    print("\n  Meta-learner (hierarchical + flat) …")
    meta_X = np.hstack([oof_hier, oof_C])  # 6 features
    meta = LogisticRegression(C=1.0, max_iter=2000, random_state=42, class_weight='balanced')
    meta.fit(meta_X, y_train_3class)

    oof_final = meta.predict(meta_X)
    wf1 = f1_score(y_train_3class, oof_final, average='weighted')
    mf1 = f1_score(y_train_3class, oof_final, average='macro')
    print(f"\n  OOF weighted_F1: {wf1:.4f}")
    print(f"  OOF macro_F1:    {mf1:.4f}")
    print("\n" + classification_report(y_train_3class, oof_final,
                                       target_names=CLASS_NAMES))

    # Confusion matrix
    cm = confusion_matrix(y_train_3class, oof_final)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    ax.set_title(f'V3 OOF Confusion (wF1={wf1:.3f})', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/v3_confusion_matrix.png', dpi=150)
    plt.close()

    # ── Final fit on full data ───────────────────────────────────────────────
    print("  Final fit …")
    fA1 = lgb.LGBMClassifier(**lgbm_base); fA1.fit(X_train, y_binary, sample_weight=sw(y_binary))
    fA2 = xgb.XGBClassifier(**xgb_base);  fA2.fit(X_train, y_binary, sample_weight=sw(y_binary))

    fB1 = lgb.LGBMClassifier(**lgbm_base); fB1.fit(X_churn, y_vol, sample_weight=sw(y_vol))
    fB2 = xgb.XGBClassifier(**xgb_base);  fB2.fit(X_churn, y_vol, sample_weight=sw(y_vol))

    fC1 = lgb.LGBMClassifier(**lgbm_3c); fC1.fit(X_train, y_train_3class, sample_weight=sw(y_train_3class))
    fC2 = xgb.XGBClassifier(**xgb_3c);  fC2.fit(X_train, y_train_3class, sample_weight=sw(y_train_3class))

    # Test predictions
    pA = (fA1.predict_proba(X_test)[:, 1] + fA2.predict_proba(X_test)[:, 1]) / 2
    pB = (fB1.predict_proba(X_test)[:, 1] + fB2.predict_proba(X_test)[:, 1]) / 2
    pC = (fC1.predict_proba(X_test) + fC2.predict_proba(X_test)) / 2

    p_hier_test = np.zeros((len(X_test), 3))
    p_hier_test[:, 1] = 1 - pA
    p_hier_test[:, 2] = pA * pB
    p_hier_test[:, 0] = pA * (1 - pB)

    meta_X_test = np.hstack([p_hier_test, pC])
    p_final = meta.predict_proba(meta_X_test)
    y_final = meta.predict(meta_X_test)

    # Feature importance from flat model
    imp = pd.Series(fC1.feature_importances_, index=feat_cols).sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(10, 8))
    imp.head(30).sort_values().plot(kind='barh', ax=ax, color='#3B5BDB')
    ax.set_title('V3 Top-30 Features (LightGBM flat)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/v3_feature_importance.png', dpi=150)
    plt.close()

    models = {'A_lgbm': fA1, 'A_xgb': fA2, 'B_lgbm': fB1, 'B_xgb': fB2,
              'C_lgbm': fC1, 'C_xgb': fC2, 'meta': meta}

    return p_final, y_final, models, imp


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print('=' * 70)
    print('  V3 PIPELINE — Hierarchical + Temporal Decay')
    print('=' * 70)

    print('\n=== Loading data ===')
    tr_u, tr_p, tr_q, tr_pu, tr_tx = load_tables(TRAIN_DIR, 'train')
    te_u, te_p, te_q, te_pu, te_tx = load_tables(TEST_DIR, 'test')

    print('\n=== Building train features ===')
    train_feat = build_all_features(tr_u, tr_p, tr_q, tr_pu, tr_tx, GEN_TRAIN)
    print(f'  Shape: {train_feat.shape}')

    print('\n=== Building test features ===')
    test_feat = build_all_features(te_u, te_p, te_q, te_pu, te_tx, GEN_TEST)
    print(f'  Shape: {test_feat.shape}')

    # Align columns
    for col in train_feat.columns:
        if col not in test_feat.columns:
            test_feat[col] = 0
    test_feat = test_feat[[c for c in train_feat.columns if c in test_feat.columns]]

    # Target encode country (using binary churn target to avoid leakage complexity)
    train_feat['is_churn'] = (train_feat['churn_status'] != 'not_churned').astype(int)
    train_feat, test_feat = target_encode_oof(train_feat, test_feat,
                                               'country_code', 'is_churn')
    train_feat.drop(columns=['is_churn'], inplace=True)

    # Encode remaining categoricals
    cat_cols = train_feat.select_dtypes(include=['object']).columns.tolist()
    cat_cols = [c for c in cat_cols if c not in ('user_id', 'churn_status')]
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        combined = pd.concat([train_feat[c], test_feat[c]]).fillna('__na__').astype(str)
        le.fit(combined)
        train_feat[c] = le.transform(train_feat[c].fillna('__na__').astype(str))
        test_feat[c] = le.transform(test_feat[c].fillna('__na__').astype(str))
        encoders[c] = le

    # Prepare arrays
    le_target = LabelEncoder()
    le_target.fit(CLASS_NAMES)
    y_train = le_target.transform(train_feat['churn_status'])

    drop = ['user_id', 'churn_status']
    feat_cols = [c for c in train_feat.columns if c not in drop]
    X_train = train_feat[feat_cols].values.astype(np.float32)
    X_test = test_feat[feat_cols].values.astype(np.float32)
    user_ids = test_feat['user_id'].values

    print(f'\n  X_train: {X_train.shape}, X_test: {X_test.shape}')
    print(f'  Features: {len(feat_cols)}')
    print(f'  Target: {np.bincount(y_train)}')

    # Train
    print('\n=== Training V3 ===')
    p_test, y_test, models, feat_imp = train_hierarchical(
        X_train, y_train, X_test, feat_cols)

    # Save predictions
    y_labels = le_target.inverse_transform(y_test)
    pred_df = pd.DataFrame({'user_id': user_ids, 'predicted_churn_status': y_labels})
    for i, cls in enumerate(le_target.classes_):
        pred_df[f'prob_{cls}'] = p_test[:, i]

    pred_df.to_csv(f'{PRED_DIR}/v3_test_predictions.csv', index=False)

    submission = pred_df[['user_id', 'predicted_churn_status']].copy()
    submission.columns = ['user_id', 'churn_status']
    submission.to_csv(f'{PRED_DIR}/submission_v3.csv', index=False)

    print(f'\nPrediction distribution:')
    print(pred_df['predicted_churn_status'].value_counts())

    # Save models
    with open(f'{MODEL_DIR}/models.pkl', 'wb') as f: pickle.dump(models, f)
    with open(f'{MODEL_DIR}/le_target.pkl', 'wb') as f: pickle.dump(le_target, f)
    with open(f'{MODEL_DIR}/feat_cols.pkl', 'wb') as f: pickle.dump(feat_cols, f)

    print(f'\nSubmission: {PRED_DIR}/submission_v3.csv')
    print('\nTop-15 features:')
    for rank, (feat, val) in enumerate(feat_imp.head(15).items(), 1):
        print(f'  {rank:2d}. {feat:35s} {val}')

    print('\n' + '=' * 70)
    print('  V3 Pipeline complete!')
    print('=' * 70)

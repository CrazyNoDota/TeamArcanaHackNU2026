#!/usr/bin/env bash
# run_pipeline.sh — Execute the full Retention Architect pipeline
set -e

BASE="/home/crazynodota/Documents/higsfiledML"
SRC="$BASE/src"

echo "================================================================"
echo "  RETENTION ARCHITECT — HackNU 2026  |  Full Pipeline"
echo "================================================================"

echo ""
echo "[1/5] Exploratory Data Analysis …"
python3 "$SRC/01_eda.py"

echo ""
echo "[2/5] Feature Engineering …"
python3 "$SRC/02_feature_engineering.py"

echo ""
echo "[3/5] Model Training & Evaluation …"
python3 "$SRC/03_train_model.py"

echo ""
echo "[4/5] Explainability (SHAP) …"
python3 "$SRC/04_explainability.py"

echo ""
echo "[5/5] Strategy & Interventions …"
python3 "$SRC/05_strategy.py"

echo ""
echo "================================================================"
echo "  Pipeline complete. Outputs in: $BASE/output/"
echo "================================================================"

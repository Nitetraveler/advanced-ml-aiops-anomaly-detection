#!/usr/bin/env bash
source ~/aiops-lab/env.sh >/dev/null 2>&1
pass(){ echo "PASS  $1"; }; fail(){ echo "FAIL  $1"; FAILED=1; }
FAILED=0
[ "$(curl -s localhost:5000/health)" = "OK" ] && pass "MLflow server healthy" || fail "MLflow server"
python -c "import json;s=json.load(open('artifacts/eda_summary.json'));assert s['rows']==22695" 2>/dev/null && pass "Task1 EDA" || fail "Task1 EDA"
python -c "
import json;r=json.load(open('artifacts/metrics_baseline.json'))
assert all(r[m]['pr_auc']>r['test_positive_rate'] for m in ('xgboost','lightgbm'))" 2>/dev/null && pass "Task2 baselines" || fail "Task2 baselines"
python -c "import json;t=json.load(open('artifacts/metrics_tuned.json'));assert t['n_trials']==30" 2>/dev/null && pass "Task3 tuning" || fail "Task3 tuning"
curl -s "localhost:5000/api/2.0/mlflow/registered-models/alias?name=machine-temp-anomaly&alias=champion" | jq -e '.model_version.status=="READY"' >/dev/null && pass "Task3 registry alias" || fail "Task3 registry alias"
python -c "import json;assert json.load(open('artifacts/shap_summary.json'))['additivity_error']<1e-3" 2>/dev/null && ! grep -q TODO artifacts/shap_answers.md && pass "Task4 SHAP" || fail "Task4 SHAP"
python -c "import json;r=json.load(open('artifacts/metrics_unsupervised.json'));assert r['autoencoder']['roc_auc']>0.5" 2>/dev/null && pass "Task5 autoencoder" || fail "Task5 autoencoder"
python -c "import json;r=json.load(open('artifacts/metrics_logs.json'));assert r['content_only']['pr_auc']>0.5" 2>/dev/null && pass "Task6 logs" || fail "Task6 logs"
curl -s -X POST localhost:5001/invocations -H 'Content-Type: application/json' -d @payload.json | jq -e '.predictions|length==5' >/dev/null && pass "Task7 serving" || fail "Task7 serving"
EXP=$(curl -s "localhost:5000/api/2.0/mlflow/experiments/get-by-name?experiment_name=aiops-machine-temp" | jq -r .experiment.experiment_id)
N=$(curl -s -X POST localhost:5000/api/2.0/mlflow/runs/search -H 'Content-Type: application/json' -d "{\"experiment_ids\":[\"$EXP\"],\"max_results\":500}" | jq '.runs|length')
[ "${N:-0}" -ge 35 ] && pass "MLflow has $N runs" || fail "MLflow run count ($N)"
[ "$(git log --oneline | wc -l)" -ge 6 ] && pass "git history" || fail "git history"
[ $FAILED -eq 0 ] && echo "ALL CHECKS PASSED" || echo "SOME CHECKS FAILED"

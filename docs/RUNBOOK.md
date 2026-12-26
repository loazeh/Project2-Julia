# Operational Runbook (`RUNBOOK.md`)

## 1. Service Level Objectives (SLOs)

| Indicator (SLI) | Target (SLO) | Measurement |
| --- | --- | --- |
| API Availability | >= 99.9% | `/health` and `/ready` probe success rate |
| Prediction Latency (p95) | < 100 ms | `mobile_price_request_latency_seconds` at `/metrics` |
| Validation Accuracy | >= 90.0% (current: 97.5%) | `artifacts/metrics.json` & `artifacts/promotion_gate.json` |
| Macro F1 Score | >= 90.0% (current: 97.5%) | `artifacts/promotion_gate.json` |

---

## 2. Local Operations

### Train, Track in MLflow, and Run Promotion Gate
```bash
pip install -r requirements.txt -r requirements-dev.txt
python main.py train
python main.py gate
pytest -v tests
```

### Inspect MLflow UI
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

### Run FastAPI Locally
```bash
python main.py serve --host 0.0.0.0 --port 8000
# Verify:
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl http://localhost:8000/model-info
```

---

## 3. Docker Build & Local Verification

```bash
docker build -t ghcr.io/shatnawio/mobile-price-ml:latest .
docker run -d --name mobile-price-api -p 8000:8000 ghcr.io/shatnawio/mobile-price-ml:latest
curl http://localhost:8000/ready
docker stop mobile-price-api && docker rm mobile-price-api
```

---

## 4. Minikube & GitOps Deployment

### Option A: Direct Kustomize Deploy to Minikube
```bash
minikube start
minikube image load ghcr.io/shatnawio/mobile-price-ml:latest
kubectl apply -k k8s/
kubectl -n mobile-price rollout status deployment/mobile-price-api
minikube service mobile-price-api -n mobile-price --url
```

### Option B: GitOps via Argo CD on Minikube
```bash
kubectl create namespace argocd
kubectl apply -n argocd -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
kubectl apply -f gitops/argocd-application.yaml
kubectl -n argocd get application mobile-price-api
```

---

## 5. Incident Response & Troubleshooting

### Symptom: `/ready` returns `503 Model artifact unavailable`
- **Cause:** `artifacts/best_model.joblib` was missing from the container or mounted path.
- **Fix:**
  1. Run `python main.py train` locally or verify CI `ml-artifacts` upload.
  2. Rebuild the Docker image ensuring `.dockerignore` does not exclude `artifacts/best_model.joblib`.
  3. Redeploy pods: `kubectl -n mobile-price rollout restart deployment/mobile-price-api`.

### Symptom: Promotion Gate (`python main.py gate`) fails with exit code `1`
- **Cause:** Candidate model `val_accuracy`, `val_macro_f1`, per-class F1, or non-regression check failed thresholds in `src/mobile_price/config.py`.
- **Fix:**
  1. Inspect `artifacts/promotion_gate.json` to see which check failed.
  2. Existing `artifacts/best_model.joblib` is preserved (not overwritten on failure).
  3. Fix feature/hyperparameter changes and re-run `python main.py train`.

### Symptom: Pod stuck in `CrashLoopBackOff` or `ImagePullBackOff`
- **Diagnostics:**
  ```bash
  kubectl -n mobile-price get pods
  kubectl -n mobile-price describe pod -l app=mobile-price-api
  kubectl -n mobile-price logs -l app=mobile-price-api --tail=100
  ```
- **Common Causes:**
  - `ImagePullBackOff`: Make sure the GHCR package is public or `imagePullSecret` is configured, OR load the local image into Minikube (`minikube image load ghcr.io/shatnawio/mobile-price-ml:latest`).
  - Permission denied on `/tmp`: Verify `tmp-dir` `emptyDir` volume is mounted at `/tmp` because `readOnlyRootFilesystem: true` is enabled.

### Rollback Procedure
```bash
# Kubernetes deployment rollback
kubectl -n mobile-price rollout undo deployment/mobile-price-api
kubectl -n mobile-price rollout status deployment/mobile-price-api

# GitOps rollback
git revert <bad-commit-sha>
git push origin main
```

---

## 6. Part 2: Agent Operations

### Service Level Objectives

| Indicator (SLI) | Target (SLO, 30 days) | Alert |
| --- | --- | --- |
| Questions with a complete answer (not `error`, not `degraded`) | >= 99% | `AgentErrorBudgetBurn`: burn rate above 14.4 over 5 minutes and 1 hour |
| Questions answered within 30 s | >= 95% | `AgentSlow`: below target for 5 minutes |
| Agent reachable by Prometheus | always | `AgentDown`: 2 minutes |
| Input drift per feature (PSI) | <= 0.25 | `PriceModelInputDrift`: above for 5 minutes |

Refused questions are not counted. The rules are in `monitoring/slo-rules.yaml`, with tests in `slo-rules.test.yaml`.

### Run everything on minikube
```bash
bash scripts/minikube-up.sh       # Prometheus, Grafana, Argo CD, then the application through GitOps
bash scripts/port-forward.sh      # agent :8080, price API :8000, MLflow :5000, Grafana :3000, Argo CD :8443
```
**The first release needs three manual steps:**
1. Merge to `main` and wait for a green pipeline: it builds both images and commits their tag.
2. In GitHub, open Packages, then `mobile-price-ml-agent`, then Package settings, and make it public. New packages are
   private, and minikube would report `ImagePullBackOff`.
3. If `main` is a protected branch, allow GitHub Actions to push to it. Otherwise the job `gitops-bump` fails.

### Run without Kubernetes
```bash
pip install -r requirements.txt -r requirements-agent.txt -r requirements-dev.txt
export PYTHONPATH=src LLM_MODEL=qwen3-4b-cpu4       # PowerShell: $env:PYTHONPATH="src"; $env:LLM_MODEL="qwen3-4b-cpu4"
ollama create qwen3-4b-cpu4 -f k8s/llm/Modelfile    # needs Ollama from ollama.com
python main.py serve                                  # terminal 1: price API on :8000
uvicorn price_agent.api:app --port 8080               # terminal 2: the agent
python -m price_agent.evaluate                        # terminal 3: the same gate as in CI
```
For traces, start `mlflow server --port 5000` and set `MLFLOW_TRACKING_URI=http://localhost:5000` before the agent.

### Change the LLM
1. Change `FROM` in `k8s/llm/Modelfile`, and `LLM_MODEL` in both `k8s/llm/kustomization.yaml` and
   `.github/workflows/ci.yml` (a test checks that they are equal).
2. Open a pull request. The evaluation gate decides whether the new model is good enough.

---

## 7. Part 2: Incidents

Start with the dashboard, then open a bad trace in MLflow. **The red or longest span is the component to fix.**

| Symptom | Likely cause | Check | Fix |
| --- | --- | --- | --- |
| Outcome `degraded`, tool status `error`, span `predict_price_tier` red | The price API is down | `kubectl -n mobile-price get pods -l app=mobile-price-api` | Scale it up, or roll back its last release |
| `/ask` returns 503, span `llm` red | The LLM server is down or still loading | `kubectl -n mobile-price logs deploy/ollama -c model` and `-c ollama` | Wait for the download; if the pod was `OOMKilled`, raise its memory limit |
| `AgentSlow`, more than 1 question in progress | Questions queue, because Ollama answers one at a time | Panels "questions in progress" and "LLM CPU" | Give Ollama more CPU, or slow the clients down |
| `AgentSlow`, but nothing is queuing | Threads and CPU limit do not match | `num_thread` in the Modelfile against `limits.cpu` in `ollama.yaml` | Make them equal |
| `PriceModelInputDrift` | Users ask about other phones than the training data | Panel "Input drift per feature" | Check the callers; collect labelled data and retrain |
| Refusals rise suddenly | An attack, or a pattern that is too strict | Panel "Guardrail refusals" by reason | Add the refused question to `tests/agent/test_guardrails.py`, then adjust the pattern |
| No new traces, but answers work | MLflow is down, or rejects the host name | Agent log: "MLflow is not reachable" | Restart MLflow; check `--allowed-hosts` in `mlflow.yaml` |
| The evaluation gate fails in CI | A prompt, document or model change lowered the quality | Artifact `agent-eval`, field `results` | Fix the change. Lower a threshold only with a written reason |

### Roll back a release
```bash
git revert <sha of the "deploy: sha-..." commit> && git push   # Argo CD goes back to the previous images
```

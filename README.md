# Mobile Price Classification — Production ML Service

A production-grade MLOps service that classifies mobile phones into 4 price tiers (`0 = low cost`, `1 = medium cost`, `2 = high cost`, `3 = very high cost`) from 20 hardware specifications, complete with a **FastAPI** inference API, **MLflow** experiment tracking & **promotion gate**, multi-stage non-root **Docker** packaging, **GitHub Actions CI/CD** (tests, Bandit, `pip-audit`, Trivy, GHCR image push), and **Minikube GitOps** deployment manifests.

**Part 2** adds an **LLM agent** that answers shop questions in English and Arabic and uses this model as its tool. See [Part 2: LLM Agent](#part-2-llm-agent).

**AI381 · Project Part 2 · Julia's group**

[Agent architecture](docs/ARCHITECTURE.md#part-2-llm-agent) · [Cost comparison](COST.md#part-2-llm-agent) · [Model selection](docs/MODEL_MEMO.md) · [Live demo](docs/DEMO.md) · [CI runs](https://github.com/loazeh/Project2-Julia/actions)

This repository continues the [original group project](https://github.com/shatnawiO/mobile-price-ml/tree/586c0366a07dbb098cfa8782ea9e87971bcd3712) with its commit history intact. Both Argo CD applications track this repository's main branch.

## Architecture

```mermaid
flowchart LR
    Data["data/train.csv"] --> Train["python main.py train"]
    Train --> Gate["Promotion Gate\n(val_acc >= 0.90, macro_f1 >= 0.90)"]
    Train --> MLflow["MLflow Registry (@champion)"]
    Gate -->|PASS| Artifacts["artifacts/best_model.joblib\nmetrics.json + promotion_gate.json"]
    Artifacts --> API["FastAPI Service (src/mobile_price/api.py)"]
    API --> Docker["Multi-Stage Non-Root Docker Image"]
    Docker --> GHCR["GitHub Container Registry (ghcr.io)"]
    GHCR --> Minikube["Minikube Kubernetes + Argo CD GitOps (k8s/)"]
```

For the detailed system architecture, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Project Structure

```text
mobile_price_ml/
├── main.py                         CLI (train | predict | gate | serve | all)
├── pyproject.toml                  Pytest & Ruff configuration
├── requirements.txt                Full training, MLflow & API dependencies
├── requirements-serve.txt          Slim runtime dependencies for Docker
├── requirements-dev.txt            Test, lint, and security scan tools
├── Dockerfile                      Multi-stage, non-root (UID 10001) container
├── COST.md                         Resource sizing & monthly cost analysis
├── .github/workflows/ci.yml        CI/CD: lint, train+gate, tests, agent evaluation gate, security scans, GHCR push, GitOps tag commit
├── docs/
│   ├── ARCHITECTURE.md             Architecture & component responsibilities
│   ├── PROPOSAL.md                 Problem statement, data source, and SLOs
│   └── RUNBOOK.md                  Operations, Minikube/Argo CD deploy & rollback
├── k8s/                            Kustomize manifests (Namespace, ConfigMap, Deployment, Service, HPA)
├── gitops/argocd-application.yaml  Argo CD GitOps Application manifest
├── data/
│   ├── train.csv                   2,000 labeled rows (balanced across 4 classes)
│   └── test.csv                    1,000 unlabeled rows
├── src/mobile_price/
│   ├── config.py                   Single source of truth for paths, seed, thresholds & MLflow URI
│   ├── data.py                     Data loading & stratified train/val split
│   ├── models.py                   5 candidate classifiers & GridSearchCV grids
│   ├── train.py                    Model comparison, tuning, refit & MLflow + gate integration
│   ├── gate.py                     Automated promotion gate & non-regression checks
│   ├── tracking.py                 MLflow run logging & @champion model registration
│   ├── reporting.py                Comparison, confusion matrix & feature importance plots
│   ├── predict.py                  Inference helpers (predict_one, predict_dataframe, predict_file)
│   └── api.py                      FastAPI service (/health, /ready, /model-info, /predict, /predict/batch, /metrics)
├── tests/
│   ├── test_pipeline.py            10 pipeline, data, prediction & promotion gate tests
│   └── test_api.py                 10 FastAPI endpoint, validation & telemetry tests
└── artifacts/
    ├── best_model.joblib           Promoted model bundle
    ├── metrics.json                Validation metrics & classification report
    ├── promotion_gate.json         Promotion gate verification report
    ├── model_comparison.csv        5-model CV & validation comparison
    ├── predictions.csv             Batch predictions on test.csv
    └── plots/                      Generated evaluation plots
```

## Quick Start (Local)

```bash
pip install -r requirements.txt -r requirements-dev.txt
python main.py train      # trains, logs to MLflow, evaluates promotion gate, saves artifacts
python main.py gate       # verifies promotion gate status
pytest -v tests           # needs requirements-agent.txt too (Part 2 tests)
python main.py serve      # starts FastAPI on http://localhost:8000
```

## FastAPI Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Service metadata & endpoint links |
| `GET` | `/health` | Liveness probe (`{"status": "ok"}`) |
| `GET` | `/ready` | Readiness probe (verifies model artifact is loaded) |
| `GET` | `/model-info` | Active model, features, label names, validation metrics & gate status |
| `POST` | `/predict` | Single-phone price tier prediction + class probabilities + latency |
| `POST` | `/predict/batch` | Batch prediction (1–1,000 phones) |
| `GET` | `/metrics` | Prometheus-formatted request, prediction & latency counters |

Example prediction request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"battery_power":1043,"blue":1,"clock_speed":1.8,"dual_sim":1,"fc":14,"four_g":0,"int_memory":5,"m_dep":0.1,"mobile_wt":193,"n_cores":3,"pc":16,"px_height":226,"px_width":1412,"ram":3476,"sc_h":12,"sc_w":7,"talk_time":2,"three_g":0,"touch_screen":1,"wifi":0}'
```

## Docker & Minikube (GitOps)

```bash
# Build & run locally
docker build -t ghcr.io/loazeh/project2-julia:latest .
docker run -p 8000:8000 ghcr.io/loazeh/project2-julia:latest

# Deploy to Minikube
minikube start
minikube image load ghcr.io/loazeh/project2-julia:latest
kubectl apply -k k8s/
minikube service mobile-price-api -n mobile-price --url

# Or sync declaratively with Argo CD
kubectl apply -f gitops/argocd-application.yaml
```

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for troubleshooting and rollback instructions, and [COST.md](COST.md) for resource sizing and cost analysis.

## Model Results

- **Best Model:** Logistic Regression (`C = 10`)
- **Validation Accuracy:** `97.5%` | **Macro F1:** `97.5%` | **5-Fold CV:** `96.31%`
- **Promotion Gate:** `PROMOTED` (`val_accuracy >= 0.90`, `val_macro_f1 >= 0.90`, per-class `F1 >= 0.85`)

---

# Part 2: LLM Agent

```bash
curl -X POST http://localhost:8080/ask -H "Content-Type: application/json" \
  -d '{"question": "Which price tier is a phone with 3900 MB of RAM and a 1900 mAh battery?"}'
```

The agent finds the relevant shop document, lets a small LLM call the Part 1 model when the question gives a RAM size, and answers with its source. The LLM runs in our own cluster.

| Requirement | Where |
| --- | --- |
| LLM served in minikube | `k8s/llm/ollama.yaml`: Qwen3 4B on Ollama, CPU only ([why not vLLM](docs/MODEL_MEMO.md#why-ollama-and-not-vllm)) |
| Agent that uses the Part 1 model | `src/price_agent/agent.py`, `tool.py` |
| GitOps with Argo CD | `gitops/`; CI commits each new image tag to `k8s/kustomization.yaml` |
| Tracing | `src/price_agent/tracing.py`: MLflow spans for retrieval, LLM and tool, with token counts |
| Golden-set evaluation in CI | `evals/golden.jsonl` (30 questions, 10 in Arabic), `src/price_agent/evaluate.py`, job `agent-eval` |
| Guardrails | `src/price_agent/guardrails.py`: input limit, PII, prompt injection in English and Arabic |
| Dashboard, SLO, alerts, drift | `monitoring/`, `src/mobile_price/drift.py` |
| Cost report | [COST.md](COST.md#part-2-llm-agent) |
| Model memo | [docs/MODEL_MEMO.md](docs/MODEL_MEMO.md) |
| Demo | [docs/DEMO.md](docs/DEMO.md) |
| Screenshots of a local run | Price API stopped: [dashboard](docs/evidence/dashboard-fault.png), [trace](docs/evidence/trace-fault.png). Shifted traffic: [drift](docs/evidence/dashboard-drift.png) |

**Start it:** `bash scripts/minikube-up.sh` for the whole platform, or [without Kubernetes](docs/RUNBOOK.md#run-without-kubernetes).

**More:** [architecture and decisions](docs/ARCHITECTURE.md#part-2-llm-agent), [operations and incidents](docs/RUNBOOK.md#6-part-2-agent-operations).

The structure of the agent, the evaluation and the monitoring follows the course's Lab 6 starter.

### Checking the selected model

The agent's `GET /ready` reads Ollama's model list. A running server with an empty
catalogue cannot serve the configured model. The check returns HTTP 503 for a missing
model, an invalid catalogue or an unreachable server. An untagged name also matches
Ollama's default `:latest` tag. CI runs this check before the golden questions.
The golden set then tests actual generation, tool use and refusal quality.

The response shows the configured name in `model` and the matching catalogue ID
in `resolved_model`. For example, `qwen3-4b-cpu4` can resolve to
`qwen3-4b-cpu4:latest`. An exact ID takes precedence. This check inspects the
catalogue without generating any tokens.

Run `python -m pytest -v tests/agent/test_readiness.py` to exercise those catalogue
cases without changing the running model. With the agent running, compare
`curl http://localhost:8080/health` with `curl http://localhost:8080/ready`.
Kubernetes keeps probing `/health` so a dependency outage remains observable in
request metrics and traces.

For a laptop with less than the 14 GB free RAM assumed by the full cluster script,
the group can rehearse with Ollama in Docker Compose alongside the cluster.
Use the same Modelfile and model name. Keep the model on local storage and set
`LLM_BASE_URL` to the Ollama service reachable from the agent. This frees the
cluster's 4 GiB Ollama memory request. The checked-in default is the in-cluster deployment.

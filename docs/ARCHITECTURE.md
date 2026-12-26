# Architecture & Design

## System Overview

The Mobile Price Classification platform separates **offline experimentation & promotion gating** from **stateless real-time inference** using GitOps delivery to Kubernetes (Minikube).

```mermaid
flowchart LR
    subgraph Training["Offline Training & Governance"]
        D["data/train.csv"] --> T["src/mobile_price/train.py"]
        T --> G["Promotion Gate\nsrc/mobile_price/gate.py"]
        T --> MLF["MLflow Tracking & Registry\nsqlite:///mlflow.db (@champion)"]
        G -->|Pass: val_acc >= 0.90| ART["artifacts/best_model.joblib\nmetrics.json + promotion_gate.json"]
        G -->|Fail| REJ["Reject & Block Promotion"]
    end

    subgraph CICD["GitHub Actions CI/CD"]
        GH["Git Push / PR (main)"] --> TEST["Lint (Ruff) + Train + Gate + Pytest (20 tests)"]
        TEST --> SEC["Security Scan\nBandit + pip-audit + Trivy"]
        SEC --> IMG["Build & Push Multi-Stage Image\nghcr.io/shatnawio/mobile-price-ml"]
    end

    subgraph Runtime["Minikube Kubernetes (GitOps via Argo CD)"]
        ARGO["Argo CD Application\ngitops/argocd-application.yaml"] -->|Syncs k8s/| K8S["Namespace: mobile-price\nDeployment (2-5 pods) + HPA"]
        IMG -->|Pulls image| K8S
        K8S --> SVC["Service (NodePort :30080)"]
        SVC --> CLIENT["Client / /predict / /predict/batch / /metrics"]
    end
```

## Key Components

| Component | Location | Responsibility |
| --- | --- | --- |
| Configuration | `src/mobile_price/config.py` | Single source of truth for file paths, seed, CV folds, thresholds, and MLflow URI |
| Data & Training | `src/mobile_price/data.py`, `models.py`, `train.py` | Stratified split, 5-model CV comparison, GridSearchCV tuning, refit |
| MLflow & Gate | `src/mobile_price/tracking.py`, `gate.py` | Logs params/metrics/plots, enforces accuracy/F1/non-regression gates, registers `@champion` |
| Inference API | `src/mobile_price/api.py`, `predict.py` | FastAPI service with Pydantic validation, `/health`, `/ready`, `/predict`, `/predict/batch`, `/metrics` |
| Container | `Dockerfile`, `.dockerignore` | Multi-stage slim Python image running as non-root UID `10001` with `HEALTHCHECK` |
| GitOps | `k8s/`, `gitops/argocd-application.yaml` | Kustomize manifests with securityContext, probes, HPA, and Argo CD auto-sync |

---

# Part 2: LLM Agent

The agent answers questions about a (fictional) phone shop in English and Arabic, and uses the Part 1 model as a tool.

```mermaid
flowchart LR
    U["User"] -->|POST /ask| G
    subgraph Agent["price-agent (src/price_agent)"]
        G["Guardrails\nlength, PII, injection"] --> R["Retrieval\nTF-IDF, 11 documents"]
        R --> L["LLM loop\nat most 3 calls"]
        L <-->|only if RAM is given| T["Tool\npredict_price_tier"]
    end
    G -->|refused| U
    L -->|answer + sources| U
    L <-->|OpenAI API| O["Ollama\n4 CPU, 5 GiB"]
    T -->|POST /predict| P["mobile-price-api\n(Part 1 model)"]
    Agent -.->|spans| M["MLflow"]
    Agent -.->|/metrics| PR["Prometheus + Grafana"]
    P -.->|/metrics, drift PSI| PR
```

## Components

| Component | Location | Responsibility |
| --- | --- | --- |
| Agent loop | `src/price_agent/agent.py` | Guardrails, retrieval, LLM calls, tool calls, outcome |
| Guardrails | `src/price_agent/guardrails.py` | Input limit, PII, prompt injection (English and Arabic) |
| Retrieval | `src/price_agent/retrieval.py`, `knowledge/` | Finds the most similar of 11 documents |
| Tool | `src/price_agent/tool.py` | Checks the LLM's arguments, fills missing specs, calls `/predict` |
| Tracing | `src/price_agent/tracing.py` | MLflow spans with token counts; off when MLflow is down |
| Service | `src/price_agent/api.py`, `metrics.py` | `/ask`, `/health`, `/ready`, `/metrics` |
| Evaluation gate | `src/price_agent/evaluate.py`, `evals/` | 30 golden questions, thresholds, LLM judge |
| Drift | `src/mobile_price/drift.py` | PSI of the last 500 `/predict` inputs against the training data |
| Cluster | `k8s/llm/`, `monitoring/`, `gitops/` | Ollama, agent, MLflow; dashboard, SLO alerts; Argo CD |

## Decisions

- **The LLM never decides a price tier.** It turns text into arguments and explains the result. The tier always comes from
  the gated Part 1 model.
- **LLM arguments are not trusted.** A small LLM likes to fill in every optional field. Only numbers that appear in the
  question are used. Without a RAM size the call is rejected and the user is asked for it.
- **Missing specs become training medians, and the drift monitor is told** (`X-Imputed-Features` header). Without this,
  the agent's own default values would look like drift.
- **The tool is offered only when it can succeed.** This is the optimisation measured in [COST.md](../COST.md).
- **Three outcomes are not an HTTP error but still differ:** *answered*, *refused* (guardrail) and *degraded* (the price
  model did not respond). Degraded answers count against the SLO.
- **Personal data does not reach the traces.** The guardrail runs before the root span gets its input.
- **CI writes the image tag to Git.** In Part 1 the cluster used the tag `latest`: Argo CD saw no change after a build, so
  nothing was rolled out.
- **Two Argo CD applications.** The monitoring objects need the Prometheus CRDs. If they are missing, the service still
  deploys.

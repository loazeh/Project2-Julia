# Cost & Resource Estimation (`COST.md`)

## 1. Service Footprint & Resource Sizing

The Mobile Price Classification service runs a lightweight scikit-learn Logistic Regression pipeline wrapped in a FastAPI + Uvicorn ASGI container.

| Component | CPU Request | CPU Limit | Memory Request | Memory Limit | Replicas |
| --- | --- | --- | --- | --- | --- |
| `mobile-price-api` pod | `100m` (0.1 vCPU) | `500m` (0.5 vCPU) | `256 MiB` | `512 MiB` | 2 (HPA max 5) |
| **Total baseline (2 pods)** | **0.2 vCPU** | **1.0 vCPU** | **512 MiB** | **1024 MiB** | **2** |
| **Total peak (5 pods)** | **0.5 vCPU** | **2.5 vCPU** | **1280 MiB** | **2560 MiB** | **5** |

## 2. Environment Cost Breakdown

### A. Local / Academic Deployment (Minikube + GitHub Free)
- **Compute (Minikube on developer workstation):** \$0.00 / month (local Docker/VM driver).
- **CI/CD (GitHub Actions):** \$0.00 / month within GitHub Free tier (2,000 CI minutes/month for private repos; unlimited for public repos). Average pipeline duration: ~2–3 minutes per push.
- **Container Registry (GHCR):** \$0.00 / month within GitHub Free tier (500 MB package storage + 1 GB data transfer; slim multi-stage image is ~180–250 MB).
- **Experiment Tracking (Local MLflow SQLite + filesystem):** \$0.00 / month.

### B. Managed Cloud Equivalent Estimate (Monthly, 24/7 Production)
Assuming deployment to a standard managed Kubernetes cluster (e.g., GKE Autopilot or AWS EKS Fargate equivalents, 730 hours/month):

| Resource | Specification | Est. Unit Price | Monthly Cost (USD) |
| --- | --- | --- | --- |
| Pod Compute (2 baseline pods) | 0.2 vCPU + 0.5 GiB RAM total | ~\$0.0445 / vCPU-hr, ~\$0.0049 / GiB-hr | ~\$8.29 |
| HPA Burst Buffer (avg +1 pod 20% time) | 0.1 vCPU + 0.25 GiB RAM (146 hrs) | Same | ~\$0.83 |
| Load Balancer / Ingress | 1 managed L4/L7 LB | ~\$18.00 / month | ~\$18.00 |
| Artifact & MLflow Storage | 5 GiB object/block storage | ~\$0.10 / GiB-month | ~\$0.50 |
| Container Registry | < 1 GiB stored | ~\$0.10 / GiB-month | ~\$0.10 |
| **Total Estimated Cloud Cost** | | | **~\$27.72 / month** |

## 3. Training & Retraining Cost

- **Training Dataset:** 2,000 rows × 20 numeric features (~125 KB CSV).
- **Compute Time:** ~4–8 seconds on 2 CPU cores (no GPU required).
- **Weekly Retraining Cost (CI runner or cloud VM):** < \$0.05 / month.

## 4. Cost Optimization Levers Applied

1. **No GPU needed:** Tabular hardware specs are solved at 97.5% accuracy with standardized Logistic Regression rather than heavy deep neural networks.
2. **Multi-stage Docker build + split `requirements-serve.txt`:** Excludes `mlflow`, `matplotlib`, and test tooling from the runtime image, cutting image size and memory footprint.
3. **HPA scale-in (`minReplicas: 2`, `maxReplicas: 5`):** Maintains high availability without paying for peak capacity 24/7.
4. **Minikube `NodePort`:** Eliminates cloud LoadBalancer fees during development and academic demonstration.

---

# Part 2: LLM Agent

**Result:** one question costs about **$0.0006** of compute. Our optimisation, one retrieved document instead of two, made this
**22% cheaper** with no loss of quality.

## 1. What we pay for

The LLM dominates: it needs 4 CPU cores for about 5 seconds per question, and the price model needs a few milliseconds. We
rent CPU time and do not pay per token, so **cost follows seconds, not tokens**.

| Item | Value |
| --- | --- |
| LLM server size | 4 vCPU, 5 GiB in minikube; the nearest Azure size is 4 vCPU, 8 GiB |
| Price while running | **$0.432 per hour** in UAE North, Sweden Central and East US; $0.605 in West Europe |
| Minikube on our laptops | $0 |
| GitHub Actions and GHCR | $0 for a public repository |

Prices: Azure Container Apps, consumption plan, read from the [Azure retail price API](https://prices.azure.com/api/retail/prices)
on 23 December 2026 ($0.000024 per vCPU-second, $0.000003 per GiB-second).

## 2. The optimisation: one document instead of two

**Why this one.** Time goes into two things: reading new prompt tokens (about 55 per second) and writing the answer (about 12
per second). The system prompt and the tool schema are the same in every question, so Ollama keeps them in its cache. The
retrieved documents are new every time. Our retrieval puts the right document first for all 15 document questions, so the
second one only cost time.

| 24 golden questions, mean of 2 runs | Before (2 documents) | After (1 document) | Change |
| --- | --- | --- | --- |
| Mean latency | 6.0 s | **4.7 s** | **-22%** |
| Document questions | 4.6 s | 3.2 s | -31% |
| Tool questions | 11.1 s | 9.7 s | -13% |
| Prompt tokens per question | 710 | 593 | -16% |
| **Cost per 1,000 questions** | **$0.72** | **$0.56** | **-22%** |
| Capacity of one LLM server | 599 per hour | 765 per hour | +28% |
| Quality | 91.7% | 95.8% | 1 more correct answer |
| Quality in Arabic | 100% | 100% | same |

The runs alternated (2, 1, 2, 1 documents), so a busy laptop could not favour one side. 23 of the 24 questions became
faster. Repeat it with `AGENT_TOP_K=2 python -m price_agent.evaluate --no-judge`.

**The risk:** a question that needs two documents now gets only one. If we add such questions or more documents, we have to
measure again. The evaluation gate in CI would show the loss.

## 3. What did not work as expected

| Idea | Result | Decision |
| --- | --- | --- |
| Offer the tool only when the question gives a RAM size | 25% fewer prompt tokens, but only 2% less time: the tool schema was already cached | Kept. With a smaller model (Qwen2.5 3B) it raised quality from 71% to 88%, because that model called the tool for no reason. With an API priced per token it would save money |
| 4 threads on 4 cores, instead of Ollama's own choice of 12 | 8% less time in the evaluation, but mixed results in the benchmark: within the noise | Kept, because threads above the CPU limit cannot help. We do not claim a saving |

**The lesson:** on our own server, fewer tokens is not automatically cheaper. Measure the time.

## 4. Speed of the LLM server

| Requests at the same time | Time to first token | Tokens per second | Cost per 1M generated tokens |
| --- | --- | --- | --- |
| 1 | 3.4 s | 8.7 | $13.83 |
| 4 | 17.9 s | 9.0 | $13.32 |

Four users get no more throughput than one: they wait in a queue. More speed needs more CPU or a GPU, not more agent pods.
(`python scripts/benchmark.py --model qwen3-4b-cpu4`)

## 5. Monthly cost in the cloud

| Questions per day | Always on | Scale to zero |
| --- | --- | --- |
| 100 | $315 | about $2 |
| 1,000 | $315 | about $17 |
| 10,000 | $315 | about $170 |

*Always on* is 730 hours. *Scale to zero* counts only the answering time. The real bill is higher, because the server stays on
for some minutes after the last question, and the first question then waits for a cold start of a minute or more.

**Recommendation:** scale to zero for a small shop that accepts a slow first answer. Above roughly 10,000 questions per day,
compare with a hosted API: our full server costs about $0.89 per 1M tokens, and much more per token when it is idle. The
trade-off is data residency (see [MODEL_MEMO.md](docs/MODEL_MEMO.md)).

## 6. How far to trust these numbers

- They come from a laptop (Intel Core Ultra 9 275HX, GPU off, Ollama limited to 4 cores), not from the cloud. A cloud vCPU is
  slower, so expect higher latency and cost there. The *relative* saving should hold.
- The two runs of the same setup differed by 11 and 18%. That is why we repeated them, and why we call 8% noise.

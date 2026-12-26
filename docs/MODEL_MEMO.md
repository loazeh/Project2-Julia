# Memo: Which LLM Should the Phone Shop Agent Use?

**Date:** 23 December 2026 · **Decision:** `qwen3:4b-instruct`, served by Ollama on 4 CPU cores in our own cluster.

## Recommendation

Use **Qwen3 4B Instruct**. Of the four candidates, it had the best quality, it was the only one with every Arabic question
correct, and its licence allows commercial use. Two candidates were slightly faster, but both failed our quality gate.

- **Qwen2.5 3B**, the course default, may be used for research only, and one of its errors was serious: it told a customer
  that we do not deliver to Aqaba, which no document says.
- **Llama 3.2 3B** is the fastest, but it gave wrong Arabic answers about prices and warranty. Arabic is not on its list of
  supported languages.
- **Qwen3.5 2B** also passes the gate, but it needs more than twice the time, and so twice the cost.

## Comparison

| | **Qwen3 4B Instruct** | Qwen3.5 2B | Llama 3.2 3B | Qwen2.5 3B |
| --- | --- | --- | --- | --- |
| Quality (24 questions) | **95.8%** | 91.7% | 87.5% | 83.3% |
| Arabic (8 questions) | **100%** | 75% | 62.5% | 75% |
| Judge score (0 to 1) | 0.94 | 0.92 | 0.88 | 0.94 |
| Passes our gate (85%, Arabic 75%) | **Yes** | Yes | No | No |
| Latency, mean | 4.3 s | 10.7 s | **4.0 s** | 4.3 s |
| Latency, p95 | 10.1 s | 20.3 s | **9.0 s** | 11.9 s |
| Cost per 1,000 questions | $0.52 | $1.29 | **$0.48** | $0.51 |
| Download size | 2.5 GB | 2.7 GB | 2.0 GB | 1.9 GB |
| Licence | **Apache 2.0** | **Apache 2.0** | Llama 3.2 Community | Qwen Research |
| Commercial use | **Yes** | **Yes** | Yes, with conditions | No, needs a separate licence |
| Arabic in the model card | 100+ languages | 201 languages | Not listed | Yes |
| Data residency | Our cluster | Our cluster | Our cluster | Our cluster |

**How it was measured:** the golden set in `evals/golden.jsonl` without the 6 refusal questions, which never reach the
LLM. All four models had the same prompt, the same documents, 4 CPU threads and temperature 0. They ran one after another
on a laptop (Intel Core Ultra 9 275HX, GPU off). The cost is the mean latency at $0.432 per hour (see
[COST.md](../COST.md)). Every answer is in `evals/results/`.

## Data residency

All candidates have open weights and run inside our cluster, so no question leaves it. A hosted API would be simpler and
probably better in Arabic, but every question would go to a server abroad. Jordan's Personal Data Protection Law (No. 24 of
2023, in force since 17 March 2024) restricts the transfer of personal data out of the country. Our guardrail refuses
personal data, but it works with patterns and can miss some, so we prefer not to depend on it.

If we move to a public cloud, there is no Azure region in Jordan. The prices in COST.md are for UAE North, the nearest
region that we checked. That would be a transfer abroad too, and needs a legal review first.

## Why Ollama and not vLLM

- **Memory:** Ollama runs a 4B model quantised to 4 bits in 3.0 GB. The course's vLLM CPU image needs about 7 GB for a 0.6B
  model. Together with Prometheus, Argo CD and MLflow that does not fit on our laptops.
- **Load:** the strength of vLLM is serving many requests at once. We expect a few questions per minute.
- **No lock-in:** the agent uses only the OpenAI-compatible API. To move to vLLM, change `LLM_BASE_URL` and `LLM_MODEL`.

We would switch to vLLM when there is a GPU, or when questions regularly wait in the queue.

## Limits of this comparison

- **The test set is small.** One question is worth 4 points, and one Arabic question 12.5. The order of the last three
  models could change with other questions.
- **The prompt was developed with Qwen3 4B.** The other models might do better with a prompt written for them.
- **The judge was Qwen3 4B itself**, so it may prefer its own style. It also gave a high score to Qwen2.5, which made more
  mistakes. We did not use the judge's score to decide.
- **A cloud vCPU is slower than a laptop core**, so the real latency and cost will be higher.

# Lab 6 model selection

On 27 December 2026, we ran the course selector from `AI381_Lab6_Starter.zip` on the Windows project laptop. From the extracted starter root, the command was `python -m llm.choose_model`, without a CPU override.

```text
Your laptop: NVIDIA GeForce RTX 3060 with 12 GB of GPU memory.
Chosen: qwen3:4b-instruct (GPU), saved in llm/.env
```

The selector file `llm/choose_model.py` had SHA-256 `654ad4f7ff39e63ea0f4b350c7844b98d3c56af2a421df64729c3aca068fe0cb`. The starter and generated environment file stay outside this repository.

## What the agent serves

The first line in [the Modelfile](../k8s/llm/Modelfile) selects `qwen3:4b-instruct`. The agent requests the local alias `qwen3-4b-cpu4`. Its `num_thread 4` parameter limits CPU threads and leaves GPU offloading available. The alias keeps the CI, CPU and GPU profiles compatible.

Both installed names point to the same model layer. The value reported by `ollama show --modelfile` was `sha256-85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9`. A manifest digest can differ because the alias carries its own parameters.

To repeat the check in the [GPU profile](../deploy/compose-ollama/README.md), run from the repository root while the server is active.

```bash
docker compose -f deploy/compose-ollama/compose.yaml exec -T ollama ollama show qwen3:4b-instruct --modelfile
docker compose -f deploy/compose-ollama/compose.yaml exec -T ollama ollama show qwen3-4b-cpu4 --modelfile
docker compose -f deploy/compose-ollama/compose.yaml exec -T ollama ollama ps
```

Compare the two FROM lines. After an agent request, the PROCESSOR column in the last command shows where inference ran. The [model memo](MODEL_MEMO.md) and [cost report](../COST.md#part-2-llm-agent) use the team's separate CPU benchmark.

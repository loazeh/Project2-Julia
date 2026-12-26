#!/usr/bin/env bash
# Inject one fault for the live demo, and undo it.
#   scripts/fault.sh price-api   the price model disappears: tool spans fail, answers are degraded, the SLO alert fires
#   scripts/fault.sh llm         the LLM server disappears: /ask returns 503 and the SLO alert fires
#   scripts/fault.sh fix         undo both
# Argo CD does not undo the fault, because the Application ignores the replica count (it belongs to the HPA).
set -euo pipefail
scale() { kubectl -n mobile-price scale "deploy/$1" --replicas="$2"; }
case "${1:-}" in
  price-api) scale mobile-price-api 0 ;;
  llm)       scale ollama 0 ;;
  fix)       scale mobile-price-api 2; scale ollama 1 ;;
  *) grep '^#' "$0" | tail -n +2; exit 1 ;;
esac

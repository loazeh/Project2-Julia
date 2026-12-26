#!/usr/bin/env bash
# Build the whole platform on minikube: Prometheus, Grafana, Argo CD, then the application through GitOps.
# Needs docker, minikube, kubectl and helm, and 14 GB of free memory. The first run takes 20-30 minutes.
set -euo pipefail
cd "$(dirname "$0")/.."
CPUS="${CPUS:-6}" MEMORY="${MEMORY:-12g}"

minikube start --driver=docker --cpus="$CPUS" --memory="$MEMORY" --addons=metrics-server

helm repo add prometheus-community https://prometheus-community.github.io/helm-charts >/dev/null
helm repo update >/dev/null
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack --version 96.9.4 \
  -n monitoring --create-namespace -f monitoring/values.yaml --wait --timeout 15m

kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -n argocd --server-side --force-conflicts \
  -f https://raw.githubusercontent.com/argoproj/argo-cd/v3.6.7/manifests/install.yaml
kubectl -n argocd rollout status deploy/argocd-server --timeout=10m
kubectl apply -f gitops/

echo "Waiting for the application (the first start downloads the LLM, 2.5 GB)..."
until kubectl -n mobile-price get deploy/ollama deploy/price-agent >/dev/null 2>&1; do sleep 5; done
kubectl -n mobile-price rollout status deploy/ollama --timeout=30m
kubectl -n mobile-price rollout status deploy/price-agent --timeout=10m

cat <<'TXT'

Ready. Open the user interfaces with: bash scripts/port-forward.sh
Passwords:
  Argo CD  admin / kubectl -n argocd get secret argocd-initial-admin-secret -o jsonpath='{.data.password}' | base64 -d
  Grafana  admin / kubectl -n monitoring get secret monitoring-grafana -o jsonpath='{.data.admin-password}' | base64 -d
TXT

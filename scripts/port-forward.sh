#!/usr/bin/env bash
# Open every user interface on localhost. Stop with Ctrl+C.
set -euo pipefail
trap 'kill 0' EXIT
kubectl -n mobile-price port-forward svc/price-agent 8080:80 &
kubectl -n mobile-price port-forward svc/mobile-price-api 8000:80 &
kubectl -n mobile-price port-forward svc/mlflow 5000:5000 &
kubectl -n monitoring port-forward svc/monitoring-grafana 3000:80 &
kubectl -n monitoring port-forward svc/monitoring-kube-prometheus-prometheus 9090:9090 &
kubectl -n argocd port-forward svc/argocd-server 8443:443 &
echo "agent :8080/docs  price API :8000/docs  MLflow :5000  Grafana :3000  Prometheus :9090  Argo CD https://localhost:8443"
wait

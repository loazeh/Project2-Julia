# Minikube with Ollama in Docker Compose

The project laptop has 16 GB of physical RAM and Docker Desktop can use about 7.7 GiB. The default cluster asks for 12 GiB including a 4 GiB request for Ollama. This profile uses a 5600 MB Minikube node and runs the [Lab 6 model](../../docs/LAB6_SELECTION.md) on the laptop's GPU beside it. The application, MLflow, monitoring and Argo CD run in Kubernetes.

## Start on a fresh Docker Desktop host

Use Bash at the repository root. Install Docker with NVIDIA GPU support, Minikube, kubectl and Helm first. Allow space for images and model weights. On the configured recording laptop use its local start script instead of starting a second server.

```bash
minikube start -p ai381-p2 --driver=docker --container-runtime=containerd --kubernetes-version=v1.35.3 --cpus=6 --memory=5600mb --addons=metrics-server
kubectl config current-context
docker network inspect ai381-p2 --format '{{json .IPAM.Config}}'
```

Check that the context is `ai381-p2` and the network is `192.168.49.0/24`. The chosen address `192.168.49.50` must be free. If this network differs, update the address together in `compose.yaml` and `backend.yaml` before deployment.

```bash
docker compose -f deploy/compose-ollama/compose.yaml up -d
docker compose -f deploy/compose-ollama/compose.yaml exec -T ollama ollama create qwen3-4b-cpu4 -f /config/Modelfile
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack --version 96.9.4 -n monitoring --create-namespace -f monitoring/values.yaml -f deploy/compose-ollama/small.yaml --wait --timeout 15m
kubectl create namespace argocd --dry-run=client -o yaml | kubectl apply -f -
kubectl -n argocd apply --server-side -f https://raw.githubusercontent.com/argoproj/argo-cd/v3.6.7/manifests/install.yaml
kubectl -n argocd rollout status deploy/argocd-server --timeout=10m
kubectl apply -f gitops/argocd-monitoring.yaml -f deploy/argocd-compose-application.yaml
kubectl -n argocd get applications -w
```

Use the two named application files above. The default `gitops/argocd-application.yaml` targets the larger profile with an in-cluster model. Both application profiles consume the same image tags from `k8s/kustomization.yaml`.

## Verify the deployment

Wait for both applications to show Synced and Healthy. Press Ctrl+C to end the watch and run `bash scripts/port-forward.sh` in that terminal. In a second terminal run:

```bash
kubectl -n mobile-price get pods
curl -fsS http://localhost:8080/ready
curl -fsS http://localhost:8080/ask -H 'Content-Type: application/json' -d '{"question":"Predict the price tier: RAM 512 MB, battery 800 mAh, 8 GB storage."}'
curl -fsS http://localhost:8080/ask -H 'Content-Type: application/json' -d '{"question":"ما مدة ضمان الهاتف المجدد؟"}'
```

Check the trace ID, price tool result and warranty source. The private Ollama Service forwards to a Compose endpoint using an EndpointSlice. Its companion exposes process CPU time on port 9811 inside the Docker network. The dashboard uses that counter when Kubernetes has no Ollama pod. The four-core reference line applies to the full Kubernetes profile. The smaller profile keeps the custom SLO rules in Prometheus and omits Alertmanager notification routing.

For the fault rehearsal use the price API fault. Restore the price API with `kubectl -n mobile-price scale deploy/mobile-price-api --replicas=2`. The default fault script's LLM recovery command expects an in-cluster Ollama deployment.

Stop the port forwards with Ctrl+C. Stop the profile with `minikube stop -p ai381-p2` and `docker compose -f deploy/compose-ollama/compose.yaml stop`. These commands preserve the data.

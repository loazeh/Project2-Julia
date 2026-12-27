"""Check the optional GPU backend against its GitOps and monitoring configuration."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "deploy" / "compose-ollama"


def load(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_compose_endpoint_matches_private_model_server():
    compose = load(PROFILE / "compose.yaml")
    endpoint, monitor = yaml.safe_load_all((PROFILE / "backend.yaml").read_text(encoding="utf-8"))
    server = compose["services"]["ollama"]
    assert "ports" not in server
    assert endpoint["endpoints"][0]["addresses"] == [server["networks"]["cluster"]["ipv4_address"]]
    assert endpoint["metadata"]["labels"]["kubernetes.io/service-name"] == "ollama"
    assert monitor["spec"]["serviceDiscoveryRole"] == "EndpointSlice"
    port = monitor["spec"]["endpoints"][0]["port"]
    assert {p["name"]: p["port"] for p in endpoint["ports"]} == {"http": 11434, port: 9811}


def test_compose_profile_inherits_gitops_tags_and_model():
    argo = load(ROOT / "deploy" / "argocd-compose-application.yaml")
    original = load(ROOT / "gitops" / "argocd-application.yaml")
    source = argo["spec"]["source"]
    assert source == {**original["spec"]["source"], "path": "deploy/compose-ollama"}
    assert (ROOT / source["path"]).resolve() == PROFILE
    overlay = load(PROFILE / "kustomization.yaml")
    assert "../../k8s" in overlay["resources"]
    assert "images" not in overlay
    assert (ROOT / "k8s" / "llm" / "Modelfile").read_text().splitlines()[0] == "FROM qwen3:4b-instruct"


def test_dashboard_supports_both_cpu_sources():
    dashboard = json.loads((ROOT / "monitoring" / "dashboard.json").read_text(encoding="utf-8"))
    cpu = next(panel for panel in dashboard["panels"] if panel["title"] == "Saturation: LLM CPU")
    query = cpu["targets"][0]["expr"]
    assert "container_cpu_usage_seconds_total" in query
    assert "ollama_process_cpu_seconds_total" in query
    assert 'namespace="mobile-price"' in query

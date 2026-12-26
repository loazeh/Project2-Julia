"""Print the alert rules without the Kubernetes wrapper, for promtool and a local Prometheus."""

import sys
from pathlib import Path

import yaml

rules = Path(__file__).resolve().parents[1] / "monitoring" / "slo-rules.yaml"
yaml.safe_dump(yaml.safe_load(rules.read_text(encoding="utf-8"))["spec"], sys.stdout, sort_keys=False)

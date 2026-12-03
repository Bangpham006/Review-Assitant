from pathlib import Path
from typing import Any, Dict
import yaml


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_rules(path: str | Path = "config/rules.yaml") -> Dict[str, Any]:
    return load_yaml(path)


def load_ontology(path: str | Path = "config/ontology_coco_bdd100k.yaml") -> Dict[str, Any]:
    return load_yaml(path)

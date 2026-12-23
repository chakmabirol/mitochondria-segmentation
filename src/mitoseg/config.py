"""Resolve the dataset and experiment settings in Sections 3.1–3.8 and 4.1–4.8."""

from copy import deepcopy
from dataclasses import dataclass
from math import isclose
from pathlib import Path
from typing import Any

import yaml

Settings = dict[str, Any]
CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def _read(path: Path) -> Settings:
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or not data:
        raise ValueError(f"Expected a nonempty mapping in {path.name}")
    return data


@dataclass
class Study:
    """Shared settings, dataset metadata, experiment definitions and local paths."""

    base: Settings
    datasets: Settings
    experiments: Settings
    paths: dict[str, Path]

    def resolve(
        self,
        experiment: str,
        dataset: str,
        *,
        fold: int | None = None,
        seed: int | None = None,
    ) -> Settings:
        """Return independent run settings. Omit fold to select all applicable folds."""
        specs = self.experiments
        groups = ("benchmark", "ablation", "transfer", "mitoem")
        matches = [group for group in groups if experiment in specs[group]]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous experiment {experiment!r}")
        group = matches[0]
        variant = specs[group][experiment]
        allowed = {
            "benchmark": "sources" if variant.get("sources_only") else "benchmarks",
            "ablation": "sources",
            "transfer": "sources",
            "mitoem": "targets",
        }
        if dataset not in specs[allowed[group]]:
            raise ValueError(f"{experiment} is unavailable for {dataset}")

        cfg = deepcopy(self.base)
        seeds = cfg["seeds"]
        if seed is None:
            seed = seeds["reference"]
        multi = group == "mitoem" or (
            variant.get("additional_seeds_on_sources") and dataset in specs["sources"]
        )
        allowed_seeds = [seeds["reference"]] + (seeds["additional"] if multi else [])
        if type(seed) is not int or seed not in allowed_seeds:
            raise ValueError(f"Unsupported seed {seed} for {dataset}/{experiment}")

        folds = list(range(cfg["splits"]["folds"]))
        if group == "mitoem":
            folds = []
        elif group == "ablation":
            folds = [specs["ablation_fold"]]
        if fold is not None:
            if type(fold) is not int or fold not in folds:
                raise ValueError(f"Unsupported fold {fold} for {experiment}")
            folds = [fold]

        run = deepcopy(specs["reference"])
        for key in run:
            if key in variant:
                run[key] = deepcopy(variant[key])
        if not 0 <= run["k"] <= cfg["splits"]["embargo_radius"]:
            raise ValueError("Context radius exceeds the split embargo")
        probabilities = cfg["augmentation"]["probabilities"]
        for transform in variant.get("disable", []):
            if transform not in probabilities:
                raise ValueError(f"Unknown augmentation {transform}")
            probabilities[transform] = 0.0
        if "weights" in variant:
            cfg["loss"]["weights"] = variant["weights"].copy()

        data = deepcopy(self.datasets[dataset])
        padded = data.pop("padded_input", None)
        if (
            padded
            and experiment == padded["experiment"]
            and seed == seeds[padded["seed_role"]]
        ):
            data["padded_input"] = padded
        if group == "mitoem":
            cfg["training"].update(cfg["mitoem"]["training"])
            cfg["sampling"] = cfg["mitoem"]["sampling"].copy()
        if group in ("mitoem", "transfer"):
            cfg["inference"]["stride"] = cfg["mitoem"]["stride"]
        if group == "transfer":
            run["targets"] = list(specs["targets"])
            del cfg["training"]
        if run["model"] == "nnunet":
            for key in (
                "training",
                "network",
                "augmentation",
                "loss",
                "normalization",
                "sampling",
                "inference",
            ):
                del cfg[key]
        run.update(
            experiment=experiment, group=group, dataset=dataset, folds=folds, seed=seed
        )
        return dict(cfg, run=run, data=data)


def load_study(directory: Path = CONFIGS) -> Study:
    """Read the four YAML files with paths relative to the repository root."""
    directory = directory.resolve()
    base = _read(directory / "base.yaml")
    datasets = _read(directory / "datasets.yaml")
    experiments = _read(directory / "experiments.yaml")
    example = _read(directory / "paths.example.yaml")
    local = directory / "paths.yaml"
    paths = _read(local) if local.exists() else example
    # Older local configurations may still name the unused weights directory.
    paths.pop("weights", None)
    if paths.keys() != example.keys():
        raise ValueError(
            f"Check paths.yaml keys: {sorted(paths.keys() ^ example.keys())}"
        )
    if any(not isinstance(v, str) or not v.strip() for v in paths.values()):
        raise ValueError("Every configured path must be a nonempty string")
    resolved = {k: directory.parent / Path(v).expanduser() for k, v in paths.items()}
    for key in ("benchmarks", "sources", "targets"):
        if not set(experiments[key]) <= datasets.keys():
            raise ValueError(f"Unknown dataset in {key}")
    for weights in (base["sampling"]["probabilities"], base["instance"]["objective"]):
        if min(weights.values()) < 0 or not isclose(sum(weights.values()), 1.0):
            raise ValueError("Sampling and instance weights must each sum to one")
    return Study(base, datasets, experiments, resolved)

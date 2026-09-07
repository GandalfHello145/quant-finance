"""Strict JSON configuration: all numerical choices are part of the experiment."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .models import HestonParams


def load_config(path: str | Path) -> dict:
    with Path(path).open() as stream:
        config = json.load(stream)
    validate_config(config)
    return config


def validate_config(config: dict) -> None:
    required = {"seed", "spot", "strike", "maturity", "rate", "params", "paths",
                "steps", "convergence_steps", "sobol_power", "sobol_replicates",
                "mlmc_samples", "calibration_starts", "calibration_max_nfev",
                "hedge_paths", "hedge_steps", "hedge_frequencies", "cost_rates"}
    if not isinstance(config, dict) or set(config) != required:
        raise ValueError("configuration must contain exactly: " + ", ".join(sorted(required)))
    HestonParams(**config["params"])
    for name in ("spot", "strike", "maturity", "rate"):
        x = config[name]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise ValueError(name + " must be finite and numeric")
        if name != "rate" and x <= 0:
            raise ValueError(name + " must be positive")
    def integer(name, x, minimum):
        if isinstance(x, bool) or not isinstance(x, int) or x < minimum:
            raise ValueError(name + " must be an integer >= " + str(minimum))
    integer("seed", config["seed"], 0)
    for name in ("paths", "steps", "sobol_power", "sobol_replicates",
                 "calibration_starts", "calibration_max_nfev", "hedge_paths", "hedge_steps"):
        integer(name, config[name], 2 if name in {"paths", "sobol_replicates", "hedge_paths"} else 1)
    if config["paths"] < 4 or config["paths"] % 2:
        raise ValueError("paths must be even and at least 4")
    for name in ("convergence_steps", "mlmc_samples", "hedge_frequencies"):
        if not isinstance(config[name], list) or not config[name]:
            raise ValueError(name + " must be a nonempty list")
        for x in config[name]:
            integer(name, x, 2 if name == "mlmc_samples" else 1)
    if max(config["hedge_frequencies"]) > config["hedge_steps"]:
        raise ValueError("hedge frequencies cannot exceed the number of simulation steps")
    if not isinstance(config["cost_rates"], list) or not config["cost_rates"]:
        raise ValueError("cost_rates must be nonempty")
    for cost in config["cost_rates"]:
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
            raise ValueError("cost rates must be finite and nonnegative")


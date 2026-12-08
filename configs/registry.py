"""Experiment registry loader and schema definitions for TurboServe-8G."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ExperimentTier = Literal["core", "extension", "optional"]


class Experiment(BaseModel):
    """Configuration for a single benchmark or serving experiment."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(..., description="Unique experiment identifier, e.g. B1, E2.1, Q0")
    tier: ExperimentTier = Field(..., description="Priority tier: core, extension, or optional")
    phase: int | str = Field(..., description="Project phase number (1-5) or 'stretch'")
    description: str = Field(
        ..., description="High-level description of what this experiment tests"
    )
    hardware: str = Field(
        ..., description="Target hardware environment, e.g. 2060_super, cloud_gpu"
    )
    model: str = Field(..., description="Model identifier or huggingface repo id")
    precision: str = Field(..., description="Weight / activation precision, e.g. fp16, w4a16_gptq")
    config: str = Field(..., description="Path to the serving config YAML for this experiment")
    workload: str = Field(..., description="Workload profile id(s), e.g. W1, W2, A1")
    load_profile: str = Field(
        ..., description="Load pattern: synchronous, concurrent sweep, Poisson"
    )
    primary_metrics: list[str] = Field(..., description="Key metrics tracked for this experiment")
    slo_version: str = Field(default="v1", description="SLO criteria version")
    blog_post: int | None = Field(
        default=None, ge=1, le=5, description="Blog post (1-5) whose story this result feeds"
    )


def load_registry(
    path: str | Path = "configs/experiments.yaml",
) -> dict[str, Experiment]:
    """Load and validate the experiment registry from a YAML file.

    Args:
        path: Path to the experiments.yaml file. Defaults to "configs/experiments.yaml".

    Returns:
        dict[str, Experiment]: Dictionary mapping experiment ID to Experiment object.

    Raises:
        FileNotFoundError: If the registry file does not exist.
        ValueError: If YAML syntax is invalid, schema validation fails, or duplicate IDs exist.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Experiment registry file not found: {file_path}")

    try:
        content = file_path.read_text(encoding="utf-8")
        data = yaml.safe_load(content)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse experiments YAML: {exc}") from exc

    if not isinstance(data, dict) or "experiments" not in data:
        raise ValueError(
            "Invalid registry format: root must be a dict containing 'experiments' list"
        )

    experiments_list = data["experiments"]
    if not isinstance(experiments_list, list):
        raise ValueError("Invalid registry format: 'experiments' must be a list")

    registry: dict[str, Experiment] = {}
    for entry in experiments_list:
        if not isinstance(entry, dict):
            raise ValueError(
                f"Invalid experiment entry (expected dict, got {type(entry)}): {entry}"
            )

        try:
            exp = Experiment.model_validate(entry)
        except ValidationError as exc:
            raise ValueError(
                f"Experiment schema validation failed for '{entry.get('id', '?')}': {exc}"
            ) from exc

        if exp.id in registry:
            raise ValueError(f"Duplicate experiment ID found in registry: {exp.id}")

        registry[exp.id] = exp

    return registry


def get_core_experiments(
    path: str | Path = "configs/experiments.yaml",
) -> dict[str, Experiment]:
    """Return only core-tier experiments from the registry."""
    return {k: v for k, v in load_registry(path).items() if v.tier == "core"}

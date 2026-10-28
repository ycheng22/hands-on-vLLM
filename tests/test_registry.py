"""Tests for the experiment registry and loader."""

from pathlib import Path

import pytest
import yaml

from configs.registry import (
    Experiment,
    get_core_experiments,
    load_registry,
)

EXPECTED_EXPERIMENT_IDS = {
    "B1",
    "B2",
    "M1",
    "E2.1",
    "E2.2",
    "E2.3",
    "E2.4",
    "E2.5",
    "E2.6",
    "Q0",
    "Q1",
    "Q2",
    "Q3",
    "Q4",
    "L1",
    "C1",
    "C2",
    "S1",
    "G1",
}

EXPECTED_CORE_IDS = {
    "B1",
    "B2",
    "M1",
    "E2.1",
    "E2.2",
    "E2.5",
    "Q0",
    "Q1",
    "L1",
    "G1",
}

EXPECTED_EXTENSION_IDS = {
    "E2.3",
    "E2.4",
    "Q2",
    "C1",
}

EXPECTED_OPTIONAL_IDS = {
    "E2.6",
    "Q3",
    "Q4",
    "C2",
    "S1",
}


def test_all_19_ids_loaded() -> None:
    """Test that all 19 Section 6.4 experiment IDs are loaded."""
    registry = load_registry()
    assert len(registry) == 19
    assert set(registry.keys()) == EXPECTED_EXPERIMENT_IDS


def test_core_experiments_present() -> None:
    """Test that all Core-tier experiments are present with correct tier."""
    registry = load_registry()
    core_experiments = get_core_experiments()

    assert set(core_experiments.keys()) == EXPECTED_CORE_IDS
    for exp_id in EXPECTED_CORE_IDS:
        assert exp_id in registry
        assert registry[exp_id].tier == "core"


def test_experiment_tier_categorization() -> None:
    """Test that all tiers (core, extension, optional) match expected sets."""
    registry = load_registry()
    actual_core = {k for k, v in registry.items() if v.tier == "core"}
    actual_extension = {k for k, v in registry.items() if v.tier == "extension"}
    actual_optional = {k for k, v in registry.items() if v.tier == "optional"}

    assert actual_core == EXPECTED_CORE_IDS
    assert actual_extension == EXPECTED_EXTENSION_IDS
    assert actual_optional == EXPECTED_OPTIONAL_IDS


def test_no_duplicate_ids(tmp_path: Path) -> None:
    """Test that duplicate IDs in a YAML raise a ValueError."""
    dup_yaml = tmp_path / "dup.yaml"
    data = {
        "experiments": [
            {
                "id": "B1",
                "tier": "core",
                "phase": 1,
                "description": "First B1",
                "hardware": "2060_super",
                "model": "Qwen/Qwen3-1.7B",
                "precision": "fp16",
                "config": "configs/serve/b1.yaml",
                "workload": "W1",
                "load_profile": "synchronous",
                "primary_metrics": ["ttft"],
                "slo_version": "v1",
            },
            {
                "id": "B1",
                "tier": "core",
                "phase": 1,
                "description": "Second B1 (duplicate)",
                "hardware": "2060_super",
                "model": "Qwen/Qwen3-1.7B",
                "precision": "fp16",
                "config": "configs/serve/b1.yaml",
                "workload": "W1",
                "load_profile": "synchronous",
                "primary_metrics": ["ttft"],
                "slo_version": "v1",
            },
        ]
    }
    dup_yaml.write_text(yaml.dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate experiment ID"):
        load_registry(dup_yaml)


def test_missing_file_raises_error() -> None:
    """Test that loading a non-existent file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_registry("configs/non_existent_file.yaml")


def test_invalid_yaml_raises_error(tmp_path: Path) -> None:
    """Test that malformed YAML raises ValueError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("experiments: [this is not : valid : yaml", encoding="utf-8")

    with pytest.raises(ValueError, match="Failed to parse experiments YAML"):
        load_registry(bad_yaml)


def test_invalid_schema_raises_error(tmp_path: Path) -> None:
    """Test that missing required fields or invalid tier raises ValueError."""
    invalid_tier = tmp_path / "invalid_tier.yaml"
    data = {
        "experiments": [
            {
                "id": "X1",
                "tier": "super_critical",  # Invalid tier
                "phase": 1,
                "description": "Invalid tier test",
                "hardware": "2060_super",
                "model": "Qwen/Qwen3-1.7B",
                "precision": "fp16",
                "config": "configs/serve/x1.yaml",
                "workload": "W1",
                "load_profile": "sync",
                "primary_metrics": ["ttft"],
            }
        ]
    }
    invalid_tier.write_text(yaml.dump(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Experiment schema validation failed"):
        load_registry(invalid_tier)


def test_experiment_fields_populated() -> None:
    """Test that all experiment fields are non-empty and well-formed."""
    registry = load_registry()
    for exp_id, exp in registry.items():
        assert isinstance(exp, Experiment)
        assert exp.id == exp_id
        assert exp.tier in {"core", "extension", "optional"}
        assert exp.description
        assert exp.hardware
        assert exp.model
        assert exp.precision
        assert exp.config.startswith("configs/serve/")
        assert exp.workload
        assert exp.load_profile
        assert len(exp.primary_metrics) > 0
        assert exp.slo_version == "v1"

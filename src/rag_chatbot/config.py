"""Load an explicit local baseline in the JSON-compatible subset of YAML."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Runtime:
    device: str = "cpu"
    real_models: bool = False
    chunk_size: int = 500
    chunk_overlap: int = 50

    def __post_init__(self) -> None:
        if self.device != "cpu" or self.real_models is not False:
            raise ValueError("Only CPU offline settings are supported")
        if type(self.chunk_size) is not int or type(self.chunk_overlap) is not int:
            raise ValueError("Chunk settings must be integers")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("Require 0 <= overlap < size")


@dataclass(frozen=True, slots=True)
class Baseline:
    version: str = "synthetic-baseline-v1"
    dimension: int = 128
    dense_k: int = 4
    sparse_k: int = 4
    dense_weight: float = 0.7
    fusion_constant: int = 60
    context_limit: int = 8
    context_chars: int = 4000

    def __post_init__(self) -> None:
        if self.version != "synthetic-baseline-v1":
            raise ValueError("Unsupported baseline version")
        for value in (self.dimension, self.dense_k, self.sparse_k, self.fusion_constant,
                      self.context_limit, self.context_chars):
            if type(value) is not int or value < 1:
                raise ValueError("Baseline counts must be positive integers")
        if type(self.dense_weight) not in (int, float) or not 0 < self.dense_weight < 1:
            raise ValueError("Dense weight must be between zero and one")


def load_baseline(raw: bytes) -> tuple[Runtime, Baseline]:
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or not {"runtime", "historical"} <= data.keys() <= {
        "runtime", "historical", "baseline"
    }:
        raise ValueError("Expected runtime and historical sections")
    runtime = data["runtime"]
    if not isinstance(runtime, dict) or set(runtime) != set(Runtime.__dataclass_fields__):
        raise ValueError("Unexpected or missing runtime settings")
    if not isinstance(data["historical"], dict):
        raise ValueError("Historical settings must be an object")
    baseline = data.get("baseline", {})
    if not isinstance(baseline, dict) or baseline.keys() - Baseline.__dataclass_fields__.keys():
        raise ValueError("Invalid baseline settings")
    return Runtime(**runtime), Baseline(**baseline)


def load_runtime(path: Path) -> Runtime:
    return load_baseline(path.read_bytes())[0]

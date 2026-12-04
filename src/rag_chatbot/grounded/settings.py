"""Versioned resource limits for local grounded generation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Settings:
    version: str = "grounded-v1"
    model: str = "part-07-qwen3-instruct.json"
    device: str = "cpu"
    runtime: str = "transformers"
    context_tokens: int = 2048
    output_tokens: int = 256
    max_claims: int = 3
    max_units: int = 12
    max_documents: int = 6
    question_chars: int = 600
    validation_ms: int = 500
    load_seconds: int = 45
    timeout_seconds: int = 35
    retry: int = 0
    structured_output: str = "strict-json-v1"
    sampling: str = "greedy"
    context_policy: str = "whole-units-or-abstain"
    security_policy: str = "local-pinned-extractive-v1"

    def __post_init__(self):
        baseline = type(self).__dataclass_fields__
        for name in ("version", "model", "device", "runtime", "retry", "structured_output",
                     "sampling", "context_policy", "security_policy"):
            value = getattr(self, name)
            default = baseline[name].default
            if type(value) is not type(default) or value != default:
                raise ValueError("Unsupported generation policy")
        for value, minimum, maximum in (
            (self.context_tokens, 256, 2048), (self.output_tokens, 16, 256), (self.max_claims, 1, 3),
            (self.max_units, 1, 16), (self.max_documents, 1, 8), (self.question_chars, 1, 1000),
            (self.validation_ms, 1, 1000), (self.load_seconds, 1, 90), (self.timeout_seconds, 1, 90),
        ):
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError("Generation limit out of bounds")
        if self.output_tokens >= self.context_tokens:
            raise ValueError("No space remains for the input")

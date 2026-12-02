"""Local source-support scoring for complete Turkish candidate propositions."""

import hashlib
import math
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

from .document_input import assert_plain, checked_root

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
NLI_REVISION = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
NLI_FILES = {
    "config.json": "4e4430c95100d613df80fa01276f231931e1b535557cf62fbb3cc50323e50cca",
    "model.safetensors": "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e",
    "tokenizer.json": "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810",
    "tokenizer_config.json": "df9fd3a4482cc4a866788244824573fab8e74dadd1609d4f0e5997f9e96921dc",
    "spm.model": "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3",
    "special_tokens_map.json": "9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9",
    "added_tokens.json": "fb697283833d25e2c711f1bc37730ecd8b20f4bd5f015db1d84aefe0adc9155a",
}


@dataclass(frozen=True, slots=True)
class SupportScores:
    entailment: float
    neutral: float
    contradiction: float

    def __post_init__(self):
        values = self.entailment, self.neutral, self.contradiction
        if (not all(math.isfinite(value) and 0 <= value <= 1 for value in values)
                or not math.isclose(sum(values), 1, abs_tol=1e-5)):
            raise ValueError("Invalid NLI score distribution")


class SourceSupport(Protocol):
    def score(self, premise: str, hypothesis: str) -> SupportScores: ...


def label_order(id_to_label):
    normalized = {int(key): value.strip().lower() for key, value in id_to_label.items()}
    if set(normalized) != {0, 1, 2} or set(normalized.values()) != {"entailment", "neutral", "contradiction"}:
        raise ValueError("Unknown NLI label mapping")
    return tuple(normalized[i] for i in range(3))


class LocalNLI:
    def __init__(self, root: Path, descriptor, *, enabled=False):
        if (not enabled or descriptor.get("model") != NLI_MODEL or descriptor.get("revision") != NLI_REVISION
                or descriptor.get("license") != "MIT" or descriptor.get("files") != NLI_FILES):
            raise ValueError("Explicit authorization and approved NLI artifact inventory required")
        root = checked_root(root)
        if set(NLI_FILES) != {path.name for path in root.iterdir()}:
            raise ValueError("NLI snapshot has unexpected or missing files")
        for name, expected in NLI_FILES.items():
            path = root / name
            info = assert_plain(path)
            cap = 3 * 1024**3 if name == "model.safetensors" else 20_000_000
            if not path.is_file() or not 0 < info.st_size <= cap:
                raise ValueError("Invalid NLI artifact")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError("NLI artifact digest mismatch")

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        load = {"local_files_only": True, "trust_remote_code": False, "token": False}
        self.tokenizer = AutoTokenizer.from_pretrained(root, use_fast=True, **load)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            root, use_safetensors=True, dtype=torch.float32, **load).to("cpu").eval()
        self.labels = label_order(self.model.config.id2label)
        self.runtime = f"torch-{version('torch')}/transformers-{version('transformers')}/fp32"

    def score(self, premise, hypothesis):
        if not premise.strip() or not hypothesis.strip() or "?" in hypothesis:
            raise ValueError("NLI expects a source premise and a declarative hypothesis")
        encoded = self.tokenizer(premise, hypothesis, truncation=False, return_tensors="pt")
        if encoded["input_ids"].shape[-1] > 512:
            raise ValueError("Premise and hypothesis exceed NLI input budget")
        with self.torch.inference_mode():
            logits = self.model(**encoded).logits
            if tuple(logits.shape) != (1, 3):
                raise ValueError("Expected one score per configured NLI label")
            probabilities = logits[0].float().softmax(dim=-1).tolist()
        return SupportScores(**dict(zip(self.labels, probabilities, strict=True)))

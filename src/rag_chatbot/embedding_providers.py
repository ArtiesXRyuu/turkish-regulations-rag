"""CPU embedding contracts with explicit document and query encodings."""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Protocol

from .model_inventory import MODELS, artifact_hashes, verify_artifacts
from .embeddings import HashEmbedder, Vector, validate_vector


@dataclass(frozen=True, slots=True)
class ModelSpec:
    provider: str
    model_id: str
    revision: str
    dimension: int
    tokenizer_id: str
    tokenizer_revision: str
    max_length: int | None
    pooling: str
    query_instruction: str = ""
    document_instruction: str = ""
    normalization: str = "l2-or-zero"
    metric: str = "inner-product"
    device: str = "cpu"
    runtime_version: str = "1"

    def __post_init__(self):
        if type(self.dimension) is not int or not 1 <= self.dimension <= 4096:
            raise ValueError("Unsupported embedding dimension")
        if self.max_length is not None and (type(self.max_length) is not int or not 1 <= self.max_length <= 8192):
            raise ValueError("Invalid CPU sequence budget")
        if (self.device, self.normalization, self.metric) != ("cpu", "l2-or-zero", "inner-product"):
            raise ValueError("Incompatible device, metric or normalization")


class Provider(Protocol):
    spec: ModelSpec

    def embed_documents(self, texts: Sequence[str]) -> tuple[Vector, ...]: ...
    def embed_query(self, text: str) -> Vector: ...


def checked_vector(raw, spec: ModelSpec) -> Vector:
    if not isinstance(raw, (tuple, list)) or any(type(value) not in (int, float) for value in raw):
        raise ValueError("Invalid embedding values")
    vector = tuple(raw)
    validate_vector(vector, spec.dimension)
    norm = math.hypot(*vector)
    if norm and not math.isclose(norm, 1.0, abs_tol=1e-5):
        raise ValueError("Expected L2 normalized embedding")
    return vector


class HashProvider:
    def __init__(self, dimension: int):
        self.spec = ModelSpec("HASH_TEST_DOUBLE", "sha256-token-count", "1", dimension,
                              "turkish-lexical-regex", "1", None, "bucket-count")
        self._hash = HashEmbedder(dimension)

    def embed_documents(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        return self._hash.embed(texts)

    def embed_query(self, text: str) -> Vector:
        return self._hash.embed((text,))[0]


class LocalSafetensorProvider:
    """Opt-in CPU adapter for explicitly verified local snapshots only."""

    def __init__(self, root: Path, spec: ModelSpec, files: dict[str, str], *, enabled=False):
        if (not enabled or spec.provider != "LOCAL_PRETRAINED" or spec.max_length is None
                or not re.fullmatch(r"[a-f0-9]{40}", spec.revision)
                or spec.pooling not in {"mean", "cls", "last-token"}):
            raise ValueError("Explicit local model authorization and pinned configuration required")
        approved = next((MODELS[name] for name in ("bert", "qwen") if MODELS[name]["id"] == spec.model_id), None)
        identity = spec.revision, spec.dimension, spec.pooling
        if (approved is None or identity != (approved["revision"], approved["spec"]["dimension"],
                                              approved["spec"]["pooling"])
                or spec.max_length > 512 or spec.tokenizer_id != spec.model_id
                or spec.tokenizer_revision != spec.revision):
            raise ValueError("Unapproved model snapshot or CPU comparison configuration")
        if files != artifact_hashes(approved["files"]):
            raise ValueError("Unverified local model inventory")
        root = verify_artifacts(root, approved["files"])
        import torch
        from transformers import AutoModel, AutoTokenizer

        runtime = f"torch-{version('torch')}/transformers-{version('transformers')}/fp32"
        self.spec, self.torch = replace(spec, runtime_version=runtime), torch
        self.tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False,
                                                       use_fast=True, token=False)
        self.model = AutoModel.from_pretrained(root, local_files_only=True, trust_remote_code=False,
                                              use_safetensors=True, token=False, dtype=torch.float32).to("cpu").eval()

    def _encode(self, texts, instruction):
        torch = self.torch
        result = []
        for text in texts:  # Deliberate CPU batch cap of one.
            if not text.strip():
                result.append((0.0,) * self.spec.dimension)
                continue
            encoded = self.tokenizer(instruction + text, add_special_tokens=True, truncation=False,
                                     return_tensors="pt")
            if encoded["input_ids"].shape[-1] > self.spec.max_length:
                raise ValueError("Input exceeds model budget including instruction and special tokens")
            with torch.inference_mode():
                hidden = self.model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].bool()
                if self.spec.pooling == "mean":
                    vector = hidden[0, mask[0]].float().mean(dim=0)
                elif self.spec.pooling == "cls":
                    vector = hidden[0, 0].float()
                else:
                    vector = hidden[0, mask[0]].float()[-1]
                unit = torch.nn.functional.normalize(vector, dim=0)
            result.append(checked_vector(unit.tolist(), self.spec))
        return tuple(result)

    def embed_documents(self, texts: Sequence[str]) -> tuple[Vector, ...]:
        return self._encode(texts, self.spec.document_instruction)

    def embed_query(self, text: str) -> Vector:
        return self._encode((text,), self.spec.query_instruction)[0]


class ModelOffsets:
    """Use a locally verified fast tokenizer's character offsets."""

    def __init__(self, provider: LocalSafetensorProvider):
        if not provider.tokenizer.is_fast or provider.spec.document_instruction:
            raise ValueError("Model chunking requires fast offsets and no document instruction")
        self.tokenizer = provider.tokenizer
        self.identity = provider.spec.tokenizer_id
        self.revision = provider.spec.tokenizer_revision
        self.budget = provider.spec.max_length - self.tokenizer.num_special_tokens_to_add(pair=False)

    def offsets(self, text: str):
        raw = self.tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        # Some byte tokenizers emit several IDs for one Unicode span.
        # Reject such windows rather than under-counting those IDs.
        return tuple(map(tuple, raw["offset_mapping"]))

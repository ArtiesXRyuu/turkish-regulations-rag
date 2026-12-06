"""Reusable lifetime for the approved grounded answer backend."""

from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

from ..document_input import checked_root
from ..model_worker import ModelWorker
from ..retrieval_cli import _snapshot, prepare_engine
from ..worker_isolation import IsolationUnavailable
from .candidate_b import CandidateBQA
from .gguf_runtime import ALLOWED_GGUF_MODELS, LocalGGUFGeneration, resolve_local_gguf_artifacts
from .local_model import LocalGeneration
from .pipeline import GroundedQA, result

RETRIEVAL_CONFIG = Path("configs/retrieval-part-06-8.yaml")
GENERATION_CONFIG = Path("configs/generation-part-07.yaml")
CANDIDATE_B_CONFIG = Path("configs/generation-part-10-1b-candidate-b.yaml")
DETERMINISTIC_RESEARCH_CONFIG = Path("configs/generation-part-10-1d-deterministic-research.yaml")
BERT_DESCRIPTOR = "part-06.7-bert.json"
_CANDIDATE_B_VERSIONS = {"candidate-b-v1", "candidate-b-deterministic-v1"}


class AnswerService:
    """Own one retrieval index and at most one persistent generation worker."""

    def __init__(self, root, settings, mode):
        self.root = checked_root(root)
        self.settings, self.mode = settings, mode
        self.state = "NOT_INITIALIZED"
        self.failure = None
        self.index = self.qa = self.worker = None
        self.filters = {}
        self.startup_ms = {}
        self.resources = ExitStack()

    def _unavailable(self, state, reason, status="MODEL_UNAVAILABLE"):
        self.state = state
        self.failure = status, reason

    def start(self, config, backend, embedding_descriptor, generation_descriptor, *,
              path="recovery", allow_undated=False, filters=(), strict=False, network_denied=False):
        if self.state != "NOT_INITIALIZED":
            raise RuntimeError("Answer service may only be initialized once")
        if self.mode == "DISABLED":
            self._unavailable("DISABLED", None, "DISABLED")
            return self
        is_candidate_b = self.settings.version in _CANDIDATE_B_VERSIONS
        if self.mode == "DETERMINISTIC_EXTRACTIVE" and not is_candidate_b:
            raise ValueError("DETERMINISTIC_EXTRACTIVE mode requires a Candidate B configuration")
        if self.settings.version == "candidate-b-deterministic-v1" and self.mode == "LOCAL_PRETRAINED":
            raise ValueError("Deterministic research configuration cannot run in LOCAL_PRETRAINED mode")
        if self.mode == "LOCAL_PRETRAINED" and not embedding_descriptor:
            self._unavailable("MODEL_UNAVAILABLE", "EMBEDDING_DESCRIPTOR_REQUIRED")
            return self
        if self.mode != "LOCAL_PRETRAINED" and generation_descriptor:
            raise ValueError("A generation descriptor requires explicit local mode")
        if network_denied and self.mode != "LOCAL_PRETRAINED":
            raise ValueError("Worker network isolation requires local model execution")
        self.state = "LOADING"
        started = perf_counter()
        try:
            engine, profile, metadata_filters, _, _ = prepare_engine(self.root, config, backend, embedding_descriptor)
        except (FileNotFoundError, ImportError, RuntimeError, ValueError, OSError, KeyError) as error:
            if strict and not isinstance(error, (FileNotFoundError, ImportError, RuntimeError)):
                raise
            state = "MODEL_UNAVAILABLE" if embedding_descriptor else "INDEX_UNAVAILABLE"
            self._unavailable(state, "RETRIEVAL_RUNTIME_UNAVAILABLE")
            return self
        self.startup_ms["retrieval"] = (perf_counter() - started) * 1000
        if profile.rerank_mode != "DISABLED" or profile.semantic_policy.require_nli:
            raise ValueError("The generation command requires the independent CPU retrieval profile")
        if not engine.index.rows:
            self._unavailable("INDEX_UNAVAILABLE", "EMPTY_INDEX")
            return self
        self.index = engine.index
        self.filters = metadata_filters
        for item in filters:
            key, value = item.split("=", 1)
            self.filters[key] = value
        if self.mode == "LOCAL_PRETRAINED":
            started = perf_counter()
            try:
                if is_candidate_b:
                    runtime_dir, model_path, model_key = resolve_local_gguf_artifacts(
                        self.root, generation_descriptor or self.settings.model
                    )
                    # Candidate B local GGUF policy strictly requires kernel worker network denial;
                    # fail closed with WORKER_ISOLATION_UNAVAILABLE if libseccomp cannot be applied.
                    self.worker = self.resources.enter_context(ModelWorker(
                        LocalGGUFGeneration, runtime_dir, model_path, model_key, self.settings,
                        load_timeout=self.settings.load_seconds, network_denied=True,
                    ))
                else:
                    self.worker = self.resources.enter_context(ModelWorker(
                        LocalGeneration, *_snapshot(self.root, generation_descriptor or self.settings.model),
                        self.settings, load_timeout=self.settings.load_seconds, network_denied=network_denied,
                    ))
            except IsolationUnavailable:
                self._unavailable("MODEL_UNAVAILABLE", "WORKER_ISOLATION_UNAVAILABLE")
                return self
            except TimeoutError:
                self._unavailable("MODEL_UNAVAILABLE", "LOCAL_MODEL_LOAD_DEADLINE", "TIMEOUT")
                return self
            except (OSError, ValueError, RuntimeError):
                self._unavailable("MODEL_UNAVAILABLE", "GENERATION_RUNTIME_UNAVAILABLE")
                return self
            self.startup_ms["generation"] = (perf_counter() - started) * 1000
        if is_candidate_b:
            strategy = "deterministic_extractive" if self.mode == "DETERMINISTIC_EXTRACTIVE" else self.settings.selection_strategy
            self.qa = CandidateBQA(
                engine, profile, self.settings, self.mode, self.worker,
                selection_strategy=strategy, allow_undated=allow_undated,
            )
        else:
            self.qa = GroundedQA(engine, profile, self.settings, self.mode, self.worker, path=path,
                                 allow_undated=allow_undated)
        self.state = "READY"
        return self

    def answer(self, question):
        if self.state == "READY" and self.worker and (self.worker.dead or self.worker.process.exitcode is not None):
            self._unavailable("DEGRADED", "GENERATION_WORKER_STOPPED")
        if self.state != "READY":
            status, reason = self.failure or ("MODEL_UNAVAILABLE", "SERVICE_NOT_READY")
            return result(status, self.mode, reason=reason)
        output = self.qa.answer(question, filters=self.filters)
        if self.worker and self.worker.dead:
            self._unavailable("DEGRADED", "GENERATION_WORKER_STOPPED")
        return output

    def health(self):
        worker_ready = bool(self.worker and not self.worker.dead and self.worker.process.exitcode is None)
        state = "DEGRADED" if self.state == "READY" and self.worker and not worker_ready else self.state
        generation_model = None
        if worker_ready:
            if self.settings.version in _CANDIDATE_B_VERSIONS:
                spec = ALLOWED_GGUF_MODELS.get(self.settings.model)
                generation_model = f"{spec['model_id']}:{spec['quantization']}" if spec else self.settings.model
            else:
                generation_model = "Qwen/Qwen3-0.6B"
        return {
            "ready": state == "READY", "state": state, "mode": self.mode,
            "architecture": self.settings.version,
            "index_ready": self.index is not None, "model_ready": worker_ready,
            "backend": self.index.manifest["dense_backend"] if self.index else None,
            "embedding_model": self.index.spec.model_id if self.index else None,
            "generation_model": generation_model,
            "device": "cpu", "startup_ms": dict(self.startup_ms),
            "worker_network_denied": bool(worker_ready and getattr(self.worker, "network_denied", False)),
        }

    def close(self):
        if self.state != "STOPPED":
            self.state = "STOPPING"
            self.resources.close()
            self.index = self.qa = self.worker = None
            self.state = "STOPPED"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

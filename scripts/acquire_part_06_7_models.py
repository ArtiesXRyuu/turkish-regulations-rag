#!/usr/bin/env python3
"""Acquire only pinned PART 06.7 safetensors snapshots from Hugging Face."""

import argparse
import hashlib
import json
import os
import re
import shutil
import ssl
import sys
import tempfile
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import monotonic
from urllib.parse import urlsplit


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_chatbot.document_input import assert_plain, checked_root
from rag_chatbot.model_inventory import MODELS



GIB = 1024**3
HOSTS = frozenset({
    "huggingface.co", "cas-server.xethub.hf.co", "cas-server.xethub-eu.hf.co",
    "transfer.xethub.hf.co", "transfer.xethub-eu.hf.co", "us.aws.cdn.hf.co",
    "us.gcp.cdn.hf.co", "cdn-lfs-us-1.hf.co", "cdn-lfs-eu-1.hf.co",
})
SAFE_FILES = frozenset({
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "generation_config.json",
    "vocab.txt", "merges.txt", "vocab.json", "sentencepiece.bpe.model", "spm.model",
    "special_tokens_map.json", "added_tokens.json",
})


def _official(url):
    parts = urlsplit(url)
    if (parts.scheme != "https" or parts.hostname not in HOSTS or parts.port not in {None, 443}
            or parts.username is not None or parts.password is not None):
        raise ValueError("Unapproved artifact redirect")
    return parts.hostname


class OfficialRedirects(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _official(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Transfer:
    def __init__(self, seconds, budget=6 * GIB):
        self.deadline = monotonic() + seconds
        self.bytes = 0
        self.budget = budget
        self.hosts = set()
        self.lock = Lock()

    def received(self, size, hostname=None):
        with self.lock:
            self.bytes += size
            if hostname:
                self.hosts.add(hostname)
            if self.bytes > self.budget:
                raise ValueError("Cumulative transfer budget exceeded")

    def remaining(self):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("Artifact acquisition deadline exceeded")
        return remaining


def _opener():
    return urllib.request.build_opener(
        OfficialRedirects(), urllib.request.HTTPSHandler(context=ssl.create_default_context())
    )


def _download(url, target, expected_size, expected_sha256, transfer):
    _official(url)
    opener = _opener()
    request = urllib.request.Request(url, headers={"User-Agent": "turkish-regulations-rag/0.5.4"})
    digest = hashlib.sha256()
    size = 0
    try:
        with opener.open(request, timeout=min(20, transfer.remaining())) as response, target.open("xb") as stream:
            transfer.received(0, _official(response.url))
            declared = response.headers.get("Content-Length")
            if declared is not None and declared != str(expected_size):
                raise ValueError("Artifact response size differs from reviewed metadata")
            while True:
                transfer.remaining()
                block = response.read1(min(1024 * 1024, expected_size - size + 1, transfer.budget - transfer.bytes + 1))
                if not block:
                    break
                transfer.received(len(block))
                size += len(block)
                if size > expected_size:
                    raise ValueError("Artifact exceeds reviewed transfer budget")
                stream.write(block)
                digest.update(block)
    except urllib.error.HTTPError as error:
        raise OSError(f"Artifact HTTP {error.code} at {_official(error.url)}") from None
    except urllib.error.URLError:
        raise OSError("Artifact connection failed") from None
    if size != expected_size or digest.hexdigest() != expected_sha256:
        raise ValueError(f"Artifact size or SHA-256 differs from reviewed metadata ({target.name})")


def _download_ranges(url, target, size, digest, transfer, workers):
    _official(url)
    stride = 64 * 1024**2
    with target.open("xb") as stream:
        stream.truncate(size)

    def receive(start):
        end = min(start + stride, size) - 1
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        try:
            with _opener().open(request, timeout=min(20, transfer.remaining())) as response:
                transfer.received(0, _official(response.url))
                if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                    raise ValueError("Official CDN did not return the reviewed artifact range")
                with target.open("r+b", buffering=0) as file:
                    file.seek(start)
                    remaining = end - start + 1
                    while remaining:
                        transfer.remaining()
                        block = response.read1(min(1024**2, remaining))
                        if not block:
                            raise ValueError("Incomplete artifact range")
                        transfer.received(len(block))
                        if file.write(block) != len(block):
                            raise OSError("Short write while staging artifact")
                        remaining -= len(block)
        except urllib.error.HTTPError as error:
            raise OSError(f"Artifact HTTP {error.code} at {_official(error.url)}") from None
        except urllib.error.URLError:
            raise OSError("Artifact range connection failed") from None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(receive, range(0, size, stride)):
            pass
    with target.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"Reassembled artifact SHA-256 differs ({target.name})")


def _descriptor(model):
    files = {filename: digest for filename, (_, digest) in model["files"].items()}
    identity = {"spec": model["spec"]} if "spec" in model else {
        "model": model["id"], "revision": model["revision"]
    }
    return (json.dumps(identity | {"files": files, "license": model["license"]},
                       indent=2, sort_keys=True) + "\n").encode()


def _verify_snapshot(snapshot, inventory):
    if snapshot.is_symlink() or not snapshot.is_dir() or set(inventory) != {p.name for p in snapshot.iterdir()}:
        raise ValueError("Incomplete or unsafe local snapshot")
    for name, (size, digest) in inventory.items():
        path = snapshot / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
            raise ValueError("Local artifact type or size differs from reviewed metadata")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Local artifact SHA-256 differs from reviewed metadata")


def _plan(root, names, models=None, prefix="part-06.7", model_limit=3 * GIB):
    models = MODELS if models is None else models
    plan = []
    for name in names:
        model = models[name]
        inventory = model["files"]
        size = sum(size for size, _ in inventory.values())
        if (not re.fullmatch(r"[a-f0-9]{40}", model["revision"])
                or not {"config.json", "model.safetensors"} <= inventory.keys() <= SAFE_FILES
                or size > model_limit or any(length <= 0 or not re.fullmatch(r"[a-f0-9]{64}", digest)
                                          for length, digest in inventory.values())):
            raise ValueError("Unapproved model artifact inventory")
        raw = _descriptor(model)
        digest = hashlib.sha256(raw).hexdigest()
        snapshot = root / f"{digest}-snapshot"
        descriptor = root / f"{prefix}-{name}.json"
        if descriptor.exists() or descriptor.is_symlink():
            if (descriptor.is_symlink() or not descriptor.is_file()
                    or descriptor.stat().st_size != len(raw) or descriptor.read_bytes() != raw):
                raise ValueError("Invalid pre-existing model descriptor")
            _verify_snapshot(snapshot, inventory)
        elif snapshot.exists() or snapshot.is_symlink():
            _verify_snapshot(snapshot, inventory)
        plan.append((name, model, size, raw, digest, snapshot, descriptor))
    return plan


def acquire(root: Path, names, *, seconds=720, workers=1, emit=None, models=None,
            prefix="part-06.7", model_limit=3 * GIB, transfer_limit=6 * GIB, headroom=GIB):
    root = root.absolute()
    # Windows can expand a short path alias when resolving the directory.
    # Check lexical components for links before canonicalizing the path.
    for path in (*root.parents, root):
        try:
            assert_plain(path)
        except FileNotFoundError:
            continue
    root.mkdir(mode=0o700, exist_ok=True)
    root = checked_root(root)
    names = tuple(dict.fromkeys(names))
    plan = _plan(root, names, models, prefix, model_limit)
    missing = sum(size for _, _, size, _, _, snapshot, _ in plan if not snapshot.exists())
    if sum(entry[2] for entry in plan) > transfer_limit or shutil.disk_usage(root).free < missing + headroom:
        raise ValueError("Artifact or free-disk budget exceeded")
    transfer = Transfer(seconds, transfer_limit)
    records = []
    for name, model, size, raw, digest, snapshot, descriptor in plan:
        reused = snapshot.exists()
        before = transfer.bytes
        try:
            with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=root) as temporary:
                stage = Path(temporary)
                if not reused:
                    payload = stage / "snapshot"
                    payload.mkdir()
                    for filename, (expected_size, checksum) in model["files"].items():
                        url = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{filename}"
                        if workers > 1 and expected_size >= 128 * 1024**2:
                            _download_ranges(url, payload / filename, expected_size, checksum, transfer, workers)
                        else:
                            _download(url, payload / filename, expected_size, checksum, transfer)
                    if snapshot.exists():
                        _verify_snapshot(snapshot, model["files"])
                    else:
                        payload.rename(snapshot)
                if not descriptor.exists():
                    staged_descriptor = stage / "descriptor.json"
                    staged_descriptor.write_bytes(raw)
                    os.replace(staged_descriptor, descriptor)
        except (OSError, ValueError) as error:
            if emit is None:
                raise
            emit({"name": name, "status": "BLOCKED", "error": str(error),
                  "transfer_bytes": transfer.bytes - before, "hosts": sorted(transfer.hosts)})
            continue
        record = {"name": name, "status": "PASS", "model": model["id"], "revision": model["revision"],
                  "license": model["license"], "descriptor": descriptor.name, "descriptor_sha256": digest,
                  "snapshot_bytes": size, "transfer_bytes": transfer.bytes - before, "reused": reused,
                  "hosts": sorted(transfer.hosts)}
        records.append(record)
        if emit is not None:
            emit(record)
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=tuple(MODELS))
    parser.add_argument("--root", type=Path, default=Path(".rag-models"))
    parser.add_argument("--seconds", type=int, default=720)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 3600:
        parser.error("--seconds must be between 1 and 3600")
    records = acquire(args.root, args.models, seconds=args.seconds, workers=args.workers, emit=lambda record: print(json.dumps(record), flush=True))
    raise SystemExit(0 if len(records) == len(set(args.models)) else 1)

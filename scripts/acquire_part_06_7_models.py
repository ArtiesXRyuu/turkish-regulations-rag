#!/usr/bin/env python3
"""Acquire only pinned PART 06.7 safetensors snapshots from Hugging Face."""

import argparse
import hashlib
import json
import os
import shutil
import ssl
import tempfile
import urllib.request
from pathlib import Path


MODELS = {
    "bert": {
        "id": "dbmdz/bert-base-turkish-cased",
        "revision": "b6e1de16c983e0f2c70664591ea3f22810072608",
        "license": "MIT",
        "files": {
            "config.json": (385, "3be8dbe74813f59a252773db34bd67640166d36c507ded3b06b55f91f05ce78a"),
            "model.safetensors": (444996256, "18e29c6c61a046ab18fa48aeec3dce1285b09c5648d9ba68da1474940b9a9fcd"),
            "tokenizer_config.json": (60, "abb7cc8c813870875157e0dff63bc21bb521d4b5d3c35c2eb9facaee4fd9532f"),
            "vocab.txt": (251003, "ca72d2012b1e46ed42f5df2dc9675f9da0b37a481601785cb4dff91f67fcca65"),
        },
        "spec": {"provider":"LOCAL_PRETRAINED","model_id":"dbmdz/bert-base-turkish-cased",
                 "revision":"b6e1de16c983e0f2c70664591ea3f22810072608","dimension":768,
                 "tokenizer_id":"dbmdz/bert-base-turkish-cased","tokenizer_revision":"b6e1de16c983e0f2c70664591ea3f22810072608",
                 "max_length":512,"pooling":"mean","query_instruction":"","document_instruction":""},
    },
    "qwen": {
        "id": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "license": "Apache-2.0",
        "files": {
            "config.json": (727, "b5bf1f51fc45be473a54718cef92448d90a1be001bf9b9a44b8c7f10a19feaa9"),
            "merges.txt": (1671853, "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
            "model.safetensors": (1191586416, "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
            "tokenizer.json": (11423705, "1eb9a4c31c1e857554293cc0e2a3ce0209732dcf57e59a6c6618cd32ddd8ed2b"),
            "tokenizer_config.json": (9706, "253153d0738ceb4c668d2eff957714dd2bea0b56de772a9fdccd96cbf517e6a0"),
            "vocab.json": (2776833, "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
        },
        "spec": {"provider":"LOCAL_PRETRAINED","model_id":"Qwen/Qwen3-Embedding-0.6B",
                 "revision":"97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3","dimension":1024,
                 "tokenizer_id":"Qwen/Qwen3-Embedding-0.6B","tokenizer_revision":"97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
                 "max_length":512,"pooling":"last-token",
                 "query_instruction":"Instruct: Retrieve Turkish regulation passages that answer the query\nQuery: ",
                 "document_instruction":""},
    },
    "bge-reranker": {
        "id": "BAAI/bge-reranker-v2-m3",
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "license": "Apache-2.0",
        "files": {
            "config.json": (795, "13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a"),
            "model.safetensors": (2271071852, "d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286"),
            "sentencepiece.bpe.model": (5069051, "b8a54190d2b9256881ed34ab5428786629f929dd5a579350a6ef4735b86a9208"),
            "special_tokens_map.json": (964, "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835"),
            "tokenizer.json": (17098273, "2f9a11890d1e28f9cc72c9c9aa9c5c6d9abee5dae7381dbfbd6bb100cb80eba8"),
            "tokenizer_config.json": (1173, "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4"),
        },
    },
}


def _download(url, target, expected_size, expected_sha256):
    digest = hashlib.sha256()
    size = 0
    request = urllib.request.Request(url, headers={"User-Agent": "turkish-regulations-rag/part-06.7"})
    with urllib.request.urlopen(request, timeout=120, context=ssl.create_default_context()) as response, target.open("xb") as stream:
        while block := response.read(1024 * 1024):
            size += len(block)
            if size > expected_size:
                raise ValueError("Artifact exceeds reviewed size")
            digest.update(block)
            stream.write(block)
    if size != expected_size or digest.hexdigest() != expected_sha256:
        raise ValueError("Artifact size or SHA-256 differs from reviewed metadata")


def acquire(root: Path, names):
    root.mkdir(exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a local model directory")
    total = sum(MODELS[name]["files"][file][0] for name in names for file in MODELS[name]["files"])
    if total > 6 * 1024**3 or shutil.disk_usage(root).free < total + 3 * 1024**3:
        raise ValueError("PART 06.7 artifact or free-disk budget exceeded")
    records = []
    for name in names:
        model = MODELS[name]
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=root) as temporary:
            stage = Path(temporary)
            for filename, (size, digest) in model["files"].items():
                url = f"https://huggingface.co/{model['id']}/resolve/{model['revision']}/{filename}"
                _download(url, stage / filename, size, digest)
            files = {filename: digest for filename, (_, digest) in model["files"].items()}
            descriptor = ({"spec": model["spec"], "files": files, "license": model["license"]}
                          if "spec" in model else
                          {"model": model["id"], "revision": model["revision"], "files": files,
                           "license": model["license"]})
            raw = (json.dumps(descriptor, indent=2, sort_keys=True) + "\n").encode()
            descriptor_sha = hashlib.sha256(raw).hexdigest()
            snapshot = root / f"{descriptor_sha}-snapshot"
            descriptor_path = root / f"part-06.7-{name}.json"
            if snapshot.exists() or descriptor_path.exists():
                raise FileExistsError("Refusing to overwrite an existing local model snapshot")
            descriptor_path.write_bytes(raw)
            os.replace(stage, snapshot)
            records.append({"name": name, "model": model["id"], "revision": model["revision"],
                            "descriptor": descriptor_path.name, "descriptor_sha256": descriptor_sha,
                            "snapshot_bytes": sum(size for size, _ in model["files"].values())})
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=tuple(MODELS))
    parser.add_argument("--root", type=Path, default=Path(".rag-models"))
    args = parser.parse_args()
    print(json.dumps(acquire(args.root.resolve(), args.models), indent=2))

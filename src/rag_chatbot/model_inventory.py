"""Canonical artifact sizes and hashes for the reviewed retrieval models."""

import hashlib
import stat

from .document_input import assert_plain, checked_root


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
            "tokenizer.json": (11423705, "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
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
            "sentencepiece.bpe.model": (5069051, "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"),
            "special_tokens_map.json": (964, "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835"),
            "tokenizer.json": (17098273, "69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15"),
            "tokenizer_config.json": (1173, "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4"),
        },
    },
    "nli": {
        "id": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        "revision": "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c",
        "license": "MIT",
        "files": {
            "config.json": (1066, "4e4430c95100d613df80fa01276f231931e1b535557cf62fbb3cc50323e50cca"),
            "model.safetensors": (557652046, "65af59b1ff4450b09ecbf13ca35c840dbf038b26ff8e10e5ea89ca724828ed1e"),
            "tokenizer.json": (16331396, "3aca3ce69a0a35aeb144a52c4f1d41c4246b8785f8f398315cc8fb6b24057810"),
            "tokenizer_config.json": (1256, "df9fd3a4482cc4a866788244824573fab8e74dadd1609d4f0e5997f9e96921dc"),
            "spm.model": (4305025, "13c8d666d62a7bc4ac8f040aab68e942c861f93303156cc28f5c7e885d86d6e3"),
            "special_tokens_map.json": (286, "9463f61e1b109a8eb4688b829260d7c6b1e6dff04c98ff7269bb89e2b92369b9"),
            "added_tokens.json": (23, "fb697283833d25e2c711f1bc37730ecd8b20f4bd5f015db1d84aefe0adc9155a"),
        },
    },
}



def artifact_hashes(inventory):
    return {name: digest for name, (_, digest) in inventory.items()}


def verify_artifacts(root, inventory):
    root = checked_root(root)
    if set(inventory) != {entry.name for entry in root.iterdir()}:
        raise ValueError("Incomplete or unexpected model artifact inventory")
    for name, (size, digest) in inventory.items():
        path = root / name
        info = assert_plain(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError("Unexpected model artifact size")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Model artifact hash mismatch")
    return root

"""Reviewed immutable upstream inventory for the CPU generation profile."""

MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
FILES = {
    "config.json": (726, "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"),
    "generation_config.json": (239, "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2"),
    "tokenizer_config.json": (9732, "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "model.safetensors": (1503300328, "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
}
MODEL = {
    "id": MODEL_ID,
    "revision": REVISION,
    "license": "Apache-2.0",
    "files": FILES,
    "spec": {
        "provider": "LOCAL_PRETRAINED", "model_id": MODEL_ID, "revision": REVISION,
        "tokenizer_id": MODEL_ID, "tokenizer_revision": REVISION,
        "family": "Qwen3ForCausalLM", "artifact_format": "safetensors", "quantization": "none",
        "chat_template": "pinned tokenizer_config.json, enable_thinking=False",
        "upstream_context": 32768, "runtime_context": 2048, "runtime": "transformers 5.25.0 CPU",
    },
}
DESCRIPTOR = "part-07-qwen3-instruct.json"

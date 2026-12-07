#!/usr/bin/env python3
"""Validate tracked evidence and scan text locally without reporting secret values."""

import argparse
import json
from pathlib import Path
import re
import subprocess

HISTORICAL_BASE = "2f7e83a9763d37a2025d2fe232d8e870c62a307b"
EVIDENCE = "evidence/testing-security/"
PART_09_MERGE = "063cdf0d05e6f5618320594116e7c0a97d51ad30"
PART_10_BASE = "27613d47d062adf76009ef42043309d21977e3ff"
PART_10_1A_MERGE = "8d5f2eef6546a255ff3e1ff5c848b700518261f6"
PART_10_1B_MERGE = "5ba12f4661b20ea4e7d8d263e85080e6db713817"
PART_10_1C_MERGE = "0d4c8bc6a1c1907b102cd33426b45ab18501aa52"
PART_10_1D_PRE_PATCH = "bc4e0887c0c9d095f874250bd4ebd3f07c1d9398"
PART_10_1D_MERGE = "cc6c0f4c535fdce5804f657c1b901f475c74a95e"
PART_11_MERGE = "9314472a1cee7f14effb9910bb6150afb16560a3"
BENCHMARK = ("evidence/benchmark/", "data/evaluation/part-10/")
PART_10_1A = ("evidence/oracle-diagnostics/phase-04/", "evidence/model-selection-part-10-1a/")
PART_10_1B = ("evidence/architecture-remediation-part-10-1b/",)
PART_10_1C = ("evidence/fresh-benchmark-part-10-1c/", "data/evaluation/part-10-1c/")
PART_10_1D = ("evidence/targeted-remediation-part-10-1d/", "data/evaluation/part-10-1d/")
PART_10_1D_SAFETY_PATCH = ("evidence/final-safety-patch-part-10-1d/",)
PART_11_DEMO = ("evidence/part-11-demo/",)
PART_12_FINAL_DELIVERY = ("evidence/part-12-final-delivery/",)
PATTERNS = {
    "hugging_face": rb"\bhf_[a-zA-Z0-9]{30,}\b",
    "github": rb"\b(?:gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{40,})\b",
    "private_key": rb"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----",
    "openai_key": rb"\bsk-(?:proj-)?[a-zA-Z0-9_-]{30,}\b",
    "aws_key": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "signed_url": rb"[?&](?:X-Amz-Signature|X-Goog-Signature|Signature)=[A-Fa-f0-9]{24,}",
    "url_credentials": rb"https?://[^\s/@:]{2,}:[^\s/@]{12,}@",
    "credential_assignment": rb"(?im)^\s*(?:export\s+)?(?:password|api[_-]?key|auth[_-]?token)\s*[:=]\s*['\"]?[a-zA-Z0-9_./+=-]{20,}['\"]?\s*$",
    "authorization_bearer": rb"(?i)\bAuthorization\s*:\s*Bearer\s+[a-zA-Z0-9_.-]{30,}",
}
SENSITIVE_PATH = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\.[^/]+)?|\.rag-models|\.venv|models|raw)(?:$|/)"
    r"|\.(?:safetensors|gguf|faiss|pem|key|pkl|pickle|joblib|pt|pth)$"
)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def scan_content(raw, path, scope):
    if b"\0" in raw:
        return []
    return [
        {"rule": name, "scope": scope, "path": path, "line": raw.count(b"\n", 0, match.start()) + 1}
        for name, pattern in PATTERNS.items() for match in re.finditer(pattern, raw)
    ]


def history():
    paths = {}
    for entry in git("rev-list", "--objects", "HEAD", HISTORICAL_BASE).splitlines():
        object_id, _, name = entry.partition(b" ")
        if name:
            paths[object_id] = name.decode("utf-8", errors="replace")
    findings = []
    count = 0
    # Request object type and length first so binary or non-blob objects can be
    # consumed without displaying content on the terminal.
    result = subprocess.run(["git", "cat-file", "--batch"], input=b"\n".join(paths) + b"\n",
                            capture_output=True, check=True).stdout
    stream = memoryview(result)
    position = 0
    for object_id, path in paths.items():
        header_end = result.index(b"\n", position)
        fields = result[position:header_end].split()
        if len(fields) != 3 or fields[0] != object_id:
            raise ValueError("Git object stream is inconsistent")
        size = int(fields[2])
        position = header_end + 1
        if fields[1] == b"blob":
            count += 1
            findings.extend(scan_content(stream[position:position+size].tobytes(), path, "reachable_history"))
        position += size + 1
    return findings, count


def check(include_history):
    tracked = [Path(name) for name in git("ls-files", "-z").decode().rstrip("\0").split("\0")]
    findings = []
    violations = []
    json_count = 0
    for path in tracked:
        name = path.as_posix()
        if SENSITIVE_PATH.search(name) and name != ".env.example":
            violations.append(name)
        raw = path.read_bytes()
        findings.extend(scan_content(raw, name, "tracked"))
        if path.suffix == ".json":
            json.loads(raw)
            json_count += 1
    protected = [
        name for name in git("diff", "--name-only", HISTORICAL_BASE, "--", "evidence", "data/evaluation",
                             "LICENSE", "LICENSE-SCOPE.md").decode().splitlines()
        if not name.startswith((EVIDENCE, *BENCHMARK, *PART_10_1A, *PART_10_1B, *PART_10_1C, *PART_10_1D, *PART_10_1D_SAFETY_PATCH, *PART_11_DEMO, *PART_12_FINAL_DELIVERY))
    ]
    protected.extend(git("diff", "--name-only", PART_09_MERGE, "--", EVIDENCE).decode().splitlines())
    protected.extend(git("diff", "--name-only", PART_10_BASE, "--", *BENCHMARK).decode().splitlines())
    protected.extend(git("diff", "--name-only", PART_10_1A_MERGE, "--", *PART_10_1A).decode().splitlines())
    protected.extend(git("diff", "--name-only", PART_10_1B_MERGE, "--", *PART_10_1B).decode().splitlines())
    protected.extend(git("diff", "--name-only", PART_10_1C_MERGE, "--", *PART_10_1C).decode().splitlines())
    protected.extend(git("diff", "--name-only", PART_10_1D_PRE_PATCH, "--", *PART_10_1D).decode().splitlines())
    protected.extend(git("diff", "--name-only", PART_10_1D_MERGE, "--", *PART_10_1D_SAFETY_PATCH).decode().splitlines())
    protected.extend(git("diff", "--name-only", PART_11_MERGE, "--", *PART_11_DEMO).decode().splitlines())
    historical_findings, history_count = history() if include_history else ([], 0)
    return {"status": "FAIL" if findings or historical_findings or violations or protected else "PASS",
            "tracked_files": len(tracked), "json_count": json_count, "reachable_history_blobs": history_count,
            "findings": findings + historical_findings, "prohibited_files": violations, "changed_protected_files": protected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="include reachable historical blobs")
    args = parser.parse_args()
    result = check(args.history)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())

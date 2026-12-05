# Local inference isolation

The main process owns the approved corpus, embedding model, FAISS index, Gradio listener and the worker IPC pipe. Existing application controls include exact source paths, platform-appropriate file checks, projected citations, loopback route admission, offline loading and credential scrubbing. These guard application operations. The Python process and mounted framework do not establish an OS boundary for filesystem reads.

## Verified Linux worker network policy

```sh
.venv/bin/python -m rag_chatbot serve --deny-worker-network --allow-undated-fixtures
.venv/bin/python -I -m pytest tests/security/test_worker_isolation.py --require-optional
```

The opt-in profile installs a libseccomp filter in the spawned generation worker before loading the model. The filter denies socket creation and network communication through the selected Linux calls. Multiprocessing pipe IPC and required local socket pairs remain available. The loopback listener stays in the main process. A required filter failure produces an unavailable state and never starts an unrestricted worker. Health reports kernel enforcement only for an initialized restricted worker. The same policy is selectable for the grounded CLI.

A real loopback listener was reachable from an ordinary child. The restricted worker received `EPERM`. The actual CPU Qwen3 UI was also measured with the verified filter enabled.

## Filesystem and cross-platform scope

The Cloud kernel interface returned `ENOSYS` for the Landlock ABI query. An unprivileged namespace probe could not write its UID mapping. Neither produced an enforceable worker filesystem policy in the current Cloud environment. Directory-relative descriptor opens on Linux reject links and validate the opened file, which protects the supported ingestion path. They do not constrain arbitrary native filesystem access from the process. Keep the model cache under a trusted local user's control. Windows process-level filesystem and network confinement require separate verified mechanisms.

[Linux Landlock API](https://docs.kernel.org/userspace-api/landlock.html) · [libseccomp load API](https://man7.org/linux/man-pages/man3/seccomp_load.3.html) · [Network enforcement evidence](../evidence/testing-security/os-network-isolation.json) · [Filesystem assessment](../evidence/testing-security/os-filesystem-isolation.json)

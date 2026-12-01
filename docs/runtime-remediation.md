# Part 06.5 runtime remediation

The local review branch starts at migration commit `f9f0abaa06f3b5bde34cf4cdd7c79b14f5b5f64f`. The development version is `0.5.1.dev0`.

The Cloud machine ran Debian 13 x86_64 and CPython 3.12.14. CPU FAISS 1.16.0 and the PDF, DOCX and XLSX dependencies ran natively. The dependency-free installation was also verified in a separate environment. See [setup](cloud-environment-setup.md) for the three hashed Linux wheel locks. The Cloud platform blocked the official Hugging Face origin, so the two pretrained comparisons remain open. No weights were downloaded.

The original frozen questions, source bytes, article chunks, RRF parameters and historical Windows evidence are retained. The evaluation executes both evidence policies over the same index and question order. The Cloud baseline reproduces 22/30 false abstentions, 0.267 delivered chunk recall and 4/4 unsupported abstentions. The remediation profile produced 8/30 false abstentions, 0.733 delivered chunk and exact support span recall and 4/4 unsupported abstentions. The separately frozen 18-item synthetic control set retained 7/7 unsupported abstentions and yielded 0.818 support span recall.

From the repository root with the verified Linux environment:

```sh
.venv/bin/python -IB scripts/evaluate_remediation.py
.venv/bin/python -IB scripts/evaluate_remediation.py --backend python-test-double
.venv/bin/python -IB scripts/evaluate_remediation.py --control
.venv/bin/python -IB -m rag_chatbot evaluate-retrieval --backend faiss \
  --config configs/retrieval-remediation.yaml
```

Use only the development set for tuning. The additional control set was frozen by hash before implementation. Its labels are author-created and have no independent human validation. The runtime evidence and phase decisions are under [evidence/remediation](../evidence/remediation).

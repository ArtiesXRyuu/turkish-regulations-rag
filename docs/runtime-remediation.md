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

## Part 06.6 follow-up

The follow-up branch starts at merged PART 06.5 commit `79ab6e7a92739d9119f4d6ddea0710811b90180b` and advances the development version to `0.5.2.dev0`. Debian 13.7, CPython 3.12.14, the three Linux hash locks, FAISS 1.16.0, Torch 2.15.0+cpu, Transformers 5.25.0, Tokenizers 0.23.3, and Safetensors 0.8.0 were revalidated. Active Cloud policy still denied the official host with proxy HTTP 403, so I03 and H01 remain blocked and no model files were acquired.

The separate span-v2 profile resolves all three prior retrieval failures and three of five prior evidence failures. The two role-inference cases intentionally remain abstentions. The development result is 2/30 false abstentions, 0.933 delivered/exact span recall, and 4/4 unsupported abstention. The previous control is 11/11 plus 7/7. A 26-question control was created and hashed before implementation, then run exactly once after the profile froze: 8/19 answerable spans and 7/7 safe abstentions. The failed 80% delivery objective is preserved. Run the reproducible bounded model-free ablation with `python -IB scripts/evaluate_part_06_6.py`. Records are under [evidence/remediation-06-6](../evidence/remediation-06-6).

## Part 06.7 follow-up

The active Cloud policy reaches official Hugging Face metadata with verified TLS. Pinned metadata confirms the reviewed BERT, Qwen embedding and BGE reranker revisions, licenses, sizes and safetensors SHA-256 values. All hash-locked Linux runtime profiles install and pass `pip check`. Weight resolution redirects to `us.aws.cdn.hf.co`; that observed host is saved in a restricted-policy draft but is not active in the running environment, so no weights or actual forward passes have run.

The separate span-v3 profile corrects the eleven known PART 06.6 control false abstentions without changing the frozen labels or accepting the known unsafe cases. The fresh once-run control nevertheless reaches only 9/26 exact answerable deliveries with 10/10 safe abstentions. See [PART 06.7 evidence](../evidence/remediation-06-7).

## Part 06.8

PART 06.8 reused CPython 3.12 and the existing CPU locks, repaired the recovered revision-mismatch regression, and recorded the [initial and final test runs](../evidence/remediation-06-8/regression-test-summary.json).

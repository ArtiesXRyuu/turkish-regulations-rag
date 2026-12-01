# Original technical parameters

| Area | Static evidence from deneme3.ipynb |
|---|---|
| Parsing | Cell 2 uses PyPDFLoader, Docx2txtLoader and pandas read_excel with openpyxl for XLSX and xlrd for XLS. It walks directories and catches per-file exceptions. OCR is absent. |
| Normalization and metadata | Cell 2 attempts Latin-1 to UTF-8 repair, removes U+FFFD and applies NFKC. PDF loader page metadata is retained where available. Spreadsheet rows flatten column/value pairs. |
| Splitting | Cell 3 uses RecursiveCharacterTextSplitter with size 500 and overlap 50. Separators are newline plus Madde, double newline, newline and space, in order. No custom length function or minimum is specified. Prefixing the heading after splitting can increase final length. |
| Dense embedding | Cell 4 names dbmdz/bert-base-turkish-cased. Revision, dimension, explicit normalization, FAISS index type and metric are UNKNOWN. Builds with from_documents, saves to faiss_index and conditionally reloads. |
| BM25 and fusion | Cell 6 uses BM25Retriever.from_documents(chunks), sparse k=4, dense k=4 and EnsembleRetriever weights 0.7 dense, 0.3 sparse. Tokenizer, BM25 hyperparameters, exact fusion implementation and final context limit are UNKNOWN without a resolved dependency version. No separate reranker is wired. Chain type is stuff. |
| Generation | Cell 5 names deepseek-ai/deepseek-llm-7b-chat (7B label). CUDA branch requests 4-bit quantization with float16 compute and device_map auto. CPU dtype, model revision, context window, top-p and top-k are UNKNOWN. max_new_tokens=150, do_sample=False, temperature=0.3 is passed. Effective sampling behavior is RUNTIME UNVERIFIED. |
| Prompt and citations | Cell 6 requests short academic Turkish anchored in context, with “Bilmiyorum” when unsupported. Exact prompt is preserved in the cell 6 text. Cell 8 formats retrieved filenames and available pages and keeps UI state. No article-level claim verification. |
| Runtime | Cells 0–1 use unpinned installs, Colab Drive and a hardcoded data root. Python 3 kernel metadata, exact version UNKNOWN. LangChain, FAISS, rank_bm25, Transformers, bitsandbytes and Gradio are used or declared. Runtime is RUNTIME UNVERIFIED. |

## Local environment observed on 2026-12-01

Windows x64, registry release 26H2, build 26300.9974. Intel Core i7-11800H, 16 logical processors visible. Physical core count, total RAM and available RAM were not verified because CIM access was denied. NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB dedicated VRAM and driver 617.42. NVIDIA-SMI reports CUDA UMD 13.4. CUDA Toolkit availability and framework CUDA functionality are unverified. C: free space was 215,588,503,552 bytes. Git 2.53.0.windows.2. The Python launcher found no installed runtimes and two python.exe aliases or shims were visible. No interpreter version was verified.

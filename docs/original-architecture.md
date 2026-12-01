# Original architecture

Evidence is from deneme3.ipynb. Cell indices are zero-based. See the [Stage 02 audit summary](handoff/stage-02-summary.md) for variants. All historical runtime behavior is RUNTIME UNVERIFIED.

1. Cells 0–1 install packages and mount Drive. The data directory is under the Colab Drive mount.
2. Cell 2 walks the corpus and builds LangChain documents. PDF pages, DOCX text and spreadsheet rows become documents with source, filename and category metadata where available.
3. Cell 3 splits documents and adds chunk identifiers and a category/filename heading. The article separator is a heuristic. No structured article identifier is extracted.
4. Cell 4 builds or reloads a FAISS index with a Hugging Face embedding. The old reload path permits unsafe deserialization.
5. Cell 5 configures a Transformers local generation pipeline. First use may fetch artifacts. Cell 6 combines FAISS and BM25 and sends the selected context to the model.
6. Cells 7–8 demonstrate questions and format retrieved filenames/pages. Gradio keeps UI history in state without feeding it back into the prompt. No claim-level citation validation is present.

The recovered Chroma modules belong to another incomplete branch. The FAISS/BM25 hybrid flow is original academic work.

## Institution and corpus

Kırıkkale University is supported by the KKU_Chatbot_AI notebook introduction, deneme3 cell 8 interface text, and local regulation/directive titles. The supplied official source domain is oidb.kku.edu.tr. The corpus also includes higher-education and administrative materials. No second university corpus was established from the inspected evidence. File contents were not exhaustively checked for institutional origin, current legal version or personal data. Six excess duplicate instances were identified by hash. Forms, logs and document metadata may carry personal data. Redistribution rights remain unknown. Part 04 owns corpus construction.

# Part 04 document ingestion

## Architecture and execution

Local intake validates the authorized directory and relative paths, reads bounded bytes, hashes the input, verifies the format and invokes a lazy parser adapter. Parsers return extracted blocks and structured outcomes. The registry exports only parser metadata and counts, not extracted text, formula values or personal data matches. A malformed document does not abort the batch. The original baseline and all three academic snapshots remain separate.

Run from the project directory with the documents extra available:

```powershell
python -m rag_chatbot inspect-document --input tests/fixtures/ingestion/sample.pdf --config configs/ingestion.yaml
python -m rag_chatbot ingest --input tests/fixtures/ingestion --reviews tests/fixtures/ingestion/reviews.json --as-of 2026-12-01 --config configs/ingestion.yaml --manifest-output evidence/ingestion/document-manifest.json
python -m rag_chatbot validate-manifest --input evidence/ingestion/document-manifest.json
python -m rag_chatbot list-documents --manifest evidence/ingestion/document-manifest.json
```

Inspect emits a summary, not the text. The explicit date determines the effective-period check. Input is a single local directory. The output path must be outside the input and within a trusted local destination. Existing output is replaced atomically only after it is recognized as a valid manifest. There is no download command or OCR execution switch. Part 03 commands remain available.

## Parser decisions

| Format | Implementation | Coordinates and supported features | Limits |
|---|---|---|---|
| PDF | pdfplumber 0.11.9, MIT, with pdfminer.six 20251230 | One-based physical page, text line boxes, detected table cells and cell boxes, empty page detection and image-only page OCR flags | Printed labels unknown. Layout and tables are heuristic, particularly borderless and rotated tables. Text and table representations may overlap. Images with a partial digital text layer are flagged for review. |
| DOCX | python-docx 1.2.0, MIT | Body headings and paragraphs, ordered top-level tables, row and grid-column positions, NFKC blocks | No physical page calculation. Merged Word cells can repeat content. Headers, footnotes, pictures and nested tables are outside the current extraction contract. External relationships and macro packages are rejected. |
| XLSX | openpyxl 3.1.5, MIT | Named sheets, row and column coordinates, blanks, first-row header flag, merged ranges, typed cached/numeric/date values | Header position is a convention. Formulas and existing cached values are separate, with null for an absent cache. Cached values may be stale. No formula execution, charts or external link fetching. |
| TXT | CPython UTF-8 | Explicit bounded input for fictional policy fixtures | Invalid UTF-8 is rejected. |
| XLS and DOC | Unsupported | Structured unsupported result | xlrd is an XLS-only candidate. Legacy binary support is deferred. |

pypdf is a lightweight BSD-3-Clause alternative, but its visitor coordinates and text extraction are not a table parser. PyMuPDF provides rich native blocks and bounding boxes. Its AGPL/commercial licensing needs a distribution decision, so it was not selected. The selected versions work in the bundled Windows CPython 3.12.14 environment. Linux wheel resolution and tests are pending.

## OCR and structure

OCR is disabled. An image-only page reports OCR_REQUIRED, and a document containing both extracted content and such pages is PARTIAL. An empty page without images is counted separately. The optional OCR protocol records page, engine identity, version, language, result, confidence and coordinates. The Tesseract model set includes Turkish tur. No installed Tesseract was found and no OCR was executed. Vector outlines, unusual text encodings and low quality text layers can need manual review. OCR alone cannot establish article or legal status.

Normalization retains raw text and produces a separate NFKC form per block. It tracks headings and chapters, MADDE, EK MADDE, GEÇİCİ MADDE, subparagraphs, clauses and table coordinates. Cross references remain unresolved numeric mentions. No layout-derived pages are fabricated for Word or Excel. The Part 03 chunker is unchanged.

## Safety limits

Local inputs default to 8 MB each. Open XML limits include 512 entries, 32 MB expanded size, a 200:1 compression ratio, forbidden member paths, links, encryption and macros, DTD and entity rejection, 128 XML nesting levels, and spreadsheet coordinate and cell checks before deserialization. Output is bounded to 50,000 blocks and 250,000 characters. Limits can be tightened, with ceilings defined in code. The PDF adapter caps pages and output. These are application limits, not an OS memory or time sandbox. Treat native parser execution as suitable only for project-controlled files reviewed for intake. Some PDF decoding work occurs before output limits can be checked. Local path checks assume intake directories cannot be concurrently replaced by unauthorized users.

## Official references reviewed on 2026-12-01

- [pdfplumber v0.11.9](https://github.com/jsvine/pdfplumber/tree/v0.11.9) for page objects, text and table coordinates.
- [pypdf](https://pypi.org/project/pypdf/) and [PyMuPDF](https://pypi.org/project/PyMuPDF/) for PDF alternatives and licensing.
- [python-docx 1.2.0](https://pypi.org/project/python-docx/1.2.0/) and [openpyxl 3.1.5](https://pypi.org/project/openpyxl/3.1.5/) for supported formats and dependencies.
- [xlrd](https://pypi.org/project/xlrd/) for the legacy XLS boundary.
- [Tesseract Turkish language data](https://github.com/tesseract-ocr/tessdata/blob/main/tur.traineddata) for the optional language setting.

# Citation validation

Prompt-local identifiers such as `E1` refer to exact proposition units from authorized projected source rows. Generated JSON may supply a part number, an ID and optional exact quotation and offsets. Extra metadata fields and duplicate identifiers fail the schema. A quote must equal the complete proposition and supplied offsets must match its half-open source interval. Scope spans receive the same projection check. Citation resolution happens against the timed request's context table.

Application output resolves the canonical evidence and document-version IDs, synthetic status, effective interval, trusted URL from the source registry, article, paragraph, clause, and source locations. The query and context eligibility checks are repeated at citation acceptance. Physical PDF pages and printed page labels are distinct. DOCX and XLSX locations are retained when known. Missing metadata remains null. URLs are validated under the existing source host policy, and user-visible references are rendered as text.

A valid ID or exact quote can still answer the wrong question. The claim verifier runs after citation validation and before rendering. For the concrete fabrication, provenance and projection checks, see [integration contracts](../tests/integration/test_grounded_generation.py).

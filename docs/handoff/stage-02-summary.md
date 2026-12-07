# Sanitized RAG source and governance summary

Stage 00 found only documentation. Stage 02 rediscovered 14 valid Colab notebooks, nine overlapping exports, two incomplete Python modules, and 73 document instances with 67 unique contents. The source classification was FOUND — COMPLETE CANDIDATE (STATIC; RUNTIME UNVERIFIED). deneme3.ipynb was selected for its coherent document, retrieval and citation flow. KKU_Chatbot_AI.ipynb was retained as comparison evidence only. The primary historical notebook and the alternate notebook were never executed during the audit. The independent backup was user-confirmed in Part 01 and six selected copies matched SHA-256. Physical independence was unverified.

The original notebook parsed Turkish PDF, DOCX and spreadsheet inputs, used NFKC, 500/50 character chunks, multilingual retrieval (FAISS and BM25), a historical Turkish BERT encoder, DeepSeek and Gradio. See the [recovery map](../recovery-map.md) and [parameters](../original-technical-parameters.md) for precise source locations and unknowns. Historical Chroma and Streamlit fragments were not the selected baseline.

Security findings included a plaintext historical Hugging Face credential, public Gradio sharing, untrusted index deserialization, unsafe ZIP extraction, and identity-bearing notebook and document data. The credential value, notebooks, original native indexes, model artifacts, corpus, logs and backups are excluded. Token revocation remains unverified. Only the three reviewed source cell text snapshots from Part 01 are included. They are inert reference materials. Their release rights beyond this authorized private transfer remain unverified.

The original source archives are read-only. The governance policy requires actual test records, secret and corpus exclusion, rights-cleared or fictional fixtures, and separate review before external release.

This is an English repository-safe summary of the original Stage 02 audit, RAG handoff and applicable source protection rules. It is not a byte copy. The technical project plan PDF was not found in the scoped local search.

Migration checks matched all 11 binary fixtures to the fictional ingestion inventory and examined format and metadata. Deliberately broken, blank, encrypted and image-only fixtures remain regression inputs. The authored PDF subset uses editable embedding (Arial OS/2 fsType 0x0008). The standalone font is not included. See the [Microsoft document embedding guidance](https://learn.microsoft.com/en-us/typography/fonts/font-faq#document-embedding).

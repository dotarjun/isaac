# Scientific RAG Pipeline

This implementation adds a small, testable core for scientific retrieval-augmented generation without introducing a new runtime dependency.

## What changed

- Uploaded documents are chunked with scientific section awareness instead of generic character-only splitting.
- Each embedded chunk receives provenance metadata:
  - `scientific_section`
  - `citation_key`
  - `citation_locator`
  - `rag_source_type`
  - `provenance`
- Project and single-document retrieval no longer require a lexical full-text match before ranking. Results are hybrid-ranked by vector distance with a lexical boost.
- Chat reference context is formatted as numbered scientific sources instead of raw JSON so the model can cite retrieved material directly.

## Why this helps ISAAC-497

Scientific users need answers grounded in uploaded documents and saved research references. The previous path embedded chunks but did not create a durable citation/provenance contract between ingestion, retrieval, and chat generation. This makes citation quality brittle and makes it hard to distinguish a page, section, upload, or Semantic Scholar-style source later in the pipeline.

The new metadata contract keeps source details attached to each retrieved chunk, so the AI can answer from project documents while preserving source labels that can be shown or cited.

## Verification

Run the focused unit tests from the `api` directory:

```bash
PYTHONPATH=. python -m unittest discover -s tests -p "test_*.py"
```

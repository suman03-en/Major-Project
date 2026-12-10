# Evaluation Module (`src/evaluation/`)

This module benchmarks retrieval accuracy across embedding/reranking strategies and validates end-to-end grounded Legal QA Citations against golden datasets.

---

## 1. Retrieval Benchmark (`evaluate_bge_m3.py`)

**Purpose**: Computes Information Retrieval metrics (**MRR**, **NDCG**, **Recall**, **Precision**, **MAP**, **HitRate**) at `K_VALUES = [1, 3, 5, 7, 10]` for **Dense**, **Sparse**, **Hybrid** (`HYBRID_DENSE_WEIGHT=1.0`, `HYBRID_SPARSE_WEIGHT=0.3`), and optional **Reranker** (`BAAI/bge-reranker-v2-m3`, top `RERANKER_TOP_N=100` from Hybrid) retrieval via `evaluate_retrieval()` and `compute_all_metrics()`.

**Workflow**:
1. **Loads Data (`load_data`)**: Discovers `*_dataset.json` Act corpora via `resolve_corpus_paths()` (defaulting to `Settings.EXTRACTED_JSONS_DIR`) and loads `src/evaluation/gold_dataset.json`, validating that every `relevant_part_in_doc` Provision ID exists in the corpus without mutating the gold file.
2. **Encodes**: Encodes queries and Provisions through `LegalChunkEmbedder` (using `LegalChunkEmbedder.build_embedding_text()` by default, or raw `Provision` `text` with `--raw-text`).
3. **Evaluates**:
   - **Dense** cosine similarity (`dense_vecs`).
   - **Sparse** lexical overlap (`compute_lexical_score` over `lexical_weights`).
   - **Hybrid** weighted sum (`1.0 * dense + 0.3 * sparse`).
   - **Reranker** [Optional]: Scores the top-N Hybrid candidates (`--top-n`, default `100`) using `BAAI/bge-reranker-v2-m3` unless `--skip-reranker` / `--no-rerank` is passed.
4. **Output & Baseline Deltas**: Prints K-indexed metric tables (plus signed deltas if `--baseline` is supplied) and writes `timestamp`, `config`, `results`, and optional `delta_vs_baseline` to `src/evaluation/evaluation_results.json` (or `--output`).

**CLI Usage & Flags**:
```bash
python -m src.evaluation.evaluate_bge_m3 [OPTIONS]
```
- `--model`: Embedding model name or checkpoint path (defaults to `Settings.EMBEDDING_MODEL`, `BAAI/bge-m3`).
- `--corpus`: Path to an Act `*_dataset.json` or directory (defaults to `Settings.EXTRACTED_JSONS_DIR`).
- `--gold`: Path to gold evaluation JSON file (defaults to `src/evaluation/gold_dataset.json`).
- `--output`: Path to write the JSON report (defaults to `src/evaluation/evaluation_results.json`).
- `--baseline`: Optional baseline report JSON used to compute `delta_vs_baseline`.
- `--skip-reranker`, `--no-rerank`: Skip cross-encoder reranker evaluation.
- `--top-n`: Number of Hybrid candidates to rerank (default `100`).
- `--raw-text`: Evaluate raw Provision `text` instead of enriched `LegalChunkEmbedder.build_embedding_text()`.

---

## 2. End-to-End Legal QA Evaluation (`evaluate_legal_qa.py`)

**Purpose**: Evaluates full `RAGPipeline.answer()` output, exact Section/Subsection Citation grounding, and `VerificationLayer` pass rate against `src/evaluation/legal_qa_eval.json`.

**Scoring (`score_eval_case`)**:
- Runs `VerificationLayer.verify(answer, chunks=chunks)` (`verifier_valid`).
- Computes `sub_recall` (fraction of `expected_subsections` retrieved under `expected_section`).
- Requires every `expected_subsections` entry to be cited and zero `forbidden_subsections` to be cited in the generated answer.
- Prints per-case `[PASS]` / `[FAIL]` status, `sub_recall`, `cited`, `expected`, and `ungrounded` citations, followed by an overall pass summary.

**Usage**:
```bash
python -m src.evaluation.evaluate_legal_qa
```

---

## 3. Chart Generation (`plot_results.py`)

Reads `src/evaluation/evaluation_results.json` and generates grouped bar charts (`mrr_comparison.png`, `ndcg_comparison.png`, `recall_comparison.png`, `hitrate_comparison.png`) in `src/evaluation/charts/` comparing all evaluated methods across `k_values`.

```bash
python -m src.evaluation.plot_results
```

---

## 4. Metrics Explained

When reviewing `evaluation_results.json`, the retrieval metrics measure:

- **MRR (Mean Reciprocal Rank)**: Evaluates how high the *first* relevant Provision appears in the search results (`1.0` means the target Provision is always rank #1).
- **NDCG (Normalized Discounted Cumulative Gain)**: Evaluates overall ranking quality, penalizing relevant Provisions placed lower in the top-K list.
- **Recall**: Percentage of all relevant Provisions successfully retrieved in the top K results.
- **Precision**: Fraction of the top K retrieved results that are relevant.
- **MAP (Mean Average Precision)**: Mean precision across relevant positions within the top K results.
- **HitRate**: Binary indicator of whether *at least one* relevant Provision appears in the top K results (`1` = Yes, `0` = No).

---

## 5. Golden Datasets (`gold_dataset.json` & `legal_qa_eval.json`)

- **`gold_dataset.json`**: Retrieval ground truth mapping Nepali queries to exact Provision IDs:
```json
{
  "query": "कम्पनी संस्थापना गर्न चाहने व्यक्तिले प्रस्तावित नाम स्वीकृतिको लागि कहाँ र कसरी निवेदन दिनुपर्छ?",
  "relevant_part_in_doc": "company_act_2063-2063-ch2-sec4-sub1"
}
```
- **`legal_qa_eval.json`**: End-to-end Legal QA test cases specifying `id`, `query`, `expected_act_slug`, `expected_section`, `expected_subsections`, `forbidden_subsections`, and `notes` (covering Section 43 share transfer exceptions, Section 3 incorporation, and Section 13 private-to-public conversion).

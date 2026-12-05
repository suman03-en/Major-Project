# Embedding Module (`src/embedding/`)

This module handles converting statutory **Provisions** into mathematical vectors (Embeddings) and interacting with the Qdrant Vector Database.

---

## 1. `embedder.py`

**Purpose**: Wraps `BAAI/bge-m3` (or a fine-tuned checkpoint configured via `Settings.EMBEDDING_MODEL`) to generate both Dense semantic vectors and Sparse lexical weights.

**Key Components**:
- **`resolve_embedding_model_name(model_name)`**: Resolves an explicit model argument, `Settings.EMBEDDING_MODEL` from `.env`/environment, or falls back to `DEFAULT_MODEL_NAME` (`"BAAI/bge-m3"`).
- **`LegalChunkEmbedder` Class**: Auto-detects if a GPU (`cuda`) is available and loads `BGEM3FlagModel` using the resolved model path.
- **`build_embedding_text(chunk)`**: Crucial for accuracy. It prepends the **Provision**'s hierarchy (Act, Chapter, Section, Sub-section, Clause) and appends its provisos and explanations to the raw text. This ensures that a short sentence like *"Must register within 35 days"* is embedded with the context *"Company Act -> Section 3 -> Must register..."*.
- **`embed_chunks(chunks)`**: Takes the JSON **Provisions**, processes them through the model, and returns a list of dictionaries formatted exactly for Qdrant insertion (with deterministic UUIDs).

**Dependencies**: `FlagEmbedding`, `torch`.

---

## 2. `vector_store.py`

**Purpose**: Manages the connection to Qdrant, handles database initialization, and performs the actual search queries.

**Key Components**:
- **`QdrantVectorStore` Class**: Connects to the database and ensures the `nepali_legal_chunks` collection exists with the correct vector configurations (1024-dim Dense, Sparse Vector support).
- **`hybrid_search()`**: The core retrieval function.
  - Uses Qdrant's `Prefetch` API to run two concurrent searches: one for Dense vectors and one for Sparse vectors.
  - Applies **Reciprocal Rank Fusion (RRF)** to fuse the two lists of results, giving preference to **Provisions** that score high in both semantic and keyword matching.

**Dependencies**: `qdrant-client`.

---

## 3. `reranker.py`

**Purpose**: Provides an optional second stage of ranking for maximum precision using a Cross-Encoder model.

**Key Components**:
- **`CrossEncoderReranker` Class**: Loads the `BAAI/bge-reranker-v2-m3` model.
- **`rerank()`**: Takes the top `N` results from the hybrid search and passes them through the cross-encoder alongside the user's query. The cross-encoder looks at the query and **Provision** simultaneously to generate a highly accurate relevance score. The results are then re-sorted based on this new score.

---

## 4. Contrastive Fine-Tuning & Checkpoint Export (`src/training/`)

**Purpose**: Improves same-Section Provision discrimination by fine-tuning `BAAI/bge-m3` externally on Google Colab (ADR-0004) with joint Dense + Sparse + ColBERT contrastive supervision over `build_embedding_text()` strings.

**Key Components**:
- **`src/training/contrastive_dataset.py` & `src/cli/prepare_training_data.py`**: Validates externally generated `(query, positive_id)` pairs against extracted Act datasets, creates leak-free Section-grouped `train`/`val`/`test`/`pilot_train` splits (holding out `company_act_2063` Sections `3`, `13`, `43`), and mines blended same-Section sibling + `BAAI/bge-m3` hybrid Top-K hard negatives while excluding `relevant_ids` and `section_summary` **Provisions**.
- **`src/training/m3_lora_trainer.py`**: Wraps `FlagEmbedding` 1.3.3 `encoder_only.m3` with `peft` LoRA adapters on `["query", "key", "value", "dense"]` while keeping `colbert_linear` and `sparse_linear` trainable (`unified_finetuning=True`, `use_self_distill=True`), provides `free_pilot` (T4) and `pro_full` (L4/A100) presets, initializes single-process `torch.distributed`, and merges adapters via `merge_and_unload()` into a standalone checkpoint validated by `validate_merged_checkpoint_dir()`.
- **`notebooks/bge_m3_colab_training.ipynb`**: Step-by-step Colab notebook covering Step 0 baseline evaluation, dataset preparation, `free_pilot` -> `pro_full` training, LoRA merge, `--baseline` delta verification, and local `EMBEDDING_MODEL` + `python -m src.cli.ingest --recreate` handoff.

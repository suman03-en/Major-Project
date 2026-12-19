# Embedding & Contrastive Training Modules (`src/embedding/`, `src/training/`)

These modules convert statutory **Provisions** into Dense + Sparse vectors (`BAAI/bge-m3` or a fine-tuned checkpoint), store and search them in Qdrant, optionally cross-encoder rerank results, and prepare/fine-tune LoRA contrastive checkpoints.

---

## 1. `src/embedding/embedder.py`

**Purpose**: Wraps `BGEM3FlagModel` (`BAAI/bge-m3` or a fine-tuned checkpoint via `Settings.EMBEDDING_MODEL`) to generate 1024-dim Dense semantic vectors and Sparse lexical weights.

**Key Components**:
- **`DEFAULT_MODEL_NAME` / `EMBEDDING_DIM`**: `"BAAI/bge-m3"` and `1024`.
- **`resolve_embedding_model_name(model_name=None)`**: Resolves an explicit model argument, `Settings.EMBEDDING_MODEL` from `.env`/environment, or falls back to `DEFAULT_MODEL_NAME`.
- **`compute_lexical_score(weights_1, weights_2)`**: Computes the sparse lexical dot-product score between two BGE-M3 token-weight maps.
- **`LegalChunkEmbedder(model_name=None, device=None, batch_size=32, show_progress=True)`**:
  - Auto-detects `"cuda"` vs `"cpu"` (`use_fp16 = (device == "cuda")`) and loads `BGEM3FlagModel`.
  - `encode(...)` / `embed_texts(texts)`: Returns `'dense_vecs'` and `'lexical_weights'`.
  - `build_embedding_text(chunk)` (and `build_embedding_texts(chunks)`): Joins hierarchy labels (`ऐन`, `परिच्छेद`, `दफा`, `उपदफा`, `खण्ड`), main `text`, `provisos`, and `explanations` with `" | "`, while the Qdrant payload preserves raw `chunk["text"]`.
  - `embed_chunks(chunks, act_source)`: Produces Qdrant-ready dicts with deterministic UUID5 (`uuid.uuid5(uuid.NAMESPACE_URL, chunk["id"])`), `vector`, `sparse`, and `payload` (`chunk_id`, `type`, `hierarchy`, `text`, `act_source`, `stats`, plus optional `act_slug`, `act_title`, `citation`, `page`, `provisos`, `explanations`, `refs`).

**Dependencies**: `FlagEmbedding`, `torch`.

---

## 2. `src/embedding/vector_store.py`

**Purpose**: Manages the Qdrant collection (`nepali_legal_chunks`) and executes Dense, Sparse, and Hybrid RRF searches.

**Key Components**:
- **Defaults**: `DEFAULT_QDRANT_URL = "http://localhost:6333"`, `DEFAULT_COLLECTION = "nepali_legal_chunks"`, `DEFAULT_VECTOR_DIM = 1024`, `UPSERT_BATCH_SIZE = 100`.
- **`QdrantVectorStore(url=DEFAULT_QDRANT_URL, collection_name=DEFAULT_COLLECTION, vector_dim=DEFAULT_VECTOR_DIM)`**: Supports HTTP Qdrant URLs and `":memory:"` for in-memory testing.
- **`ensure_collection()` / `delete_collection()` / `get_collection_info()`**: Configures the anonymous Dense vector (`Distance.COSINE`, dim `1024`) and named `"sparse"` `SparseVectorParams(modifier=None)`.
- **`upsert_points(points)` / `upsert_chunks(chunks, dense_vecs, sparse_vecs, act_source)`**: Batch-upserts **Provisions** in batches of `100` using deterministic UUID5 IDs and full payload metadata.
- **`search(query_dense, query_sparse, search_type="hybrid", top_k=5, act_filter=None, score_threshold=None)`**:
  - `"dense"` and `"sparse"`: Single-index `query_points()` with optional `act_filter` (`act_source`) and `score_threshold`.
  - `"hybrid"`: Uses `Prefetch` (`limit=top_k * 2`) over both Dense and Sparse indexes and fuses rankings via `FusionQuery(fusion=Fusion.RRF)`.
  - Returns result dicts with `score`, `chunk_id`, `act_source`, `type`, `hierarchy`, `text`, `stats`, and `status`.

**Dependencies**: `qdrant-client`.

---

## 3. `src/embedding/reranker.py`

**Purpose**: Optional Stage-2 cross-encoder reranking using `BAAI/bge-reranker-v2-m3`.

**Key Components**:
- **Defaults**: `DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"`, `MAX_LENGTH = 512`.
- **`CrossEncoderReranker(model_name=DEFAULT_RERANKER_MODEL, device=None, use_fp16=None, max_length=MAX_LENGTH)`**: Loads HuggingFace `AutoTokenizer` and `AutoModelForSequenceClassification` directly (avoiding `FlagReranker` wrapper incompatibilities) with auto CUDA/fp16 detection.
- **`compute_scores(query, texts, normalize=True)`**: Computes `(query, text)` relevance logits (sigmoid-normalized to `[0, 1]` when `normalize=True`).
- **`rerank(query, candidates, top_k=5, normalize=True)`**: Sorts candidate **Provisions** descending by `rerank_score`, preserving `original_score`.

**Dependencies**: `transformers`, `torch`.

---

## 4. Contrastive Fine-Tuning & Checkpoint Export (`src/training/`)

**Purpose**: Improves same-**Section** **Provision** discrimination by fine-tuning `BAAI/bge-m3` externally on Google Colab (ADR-0004) with joint Dense + Sparse + ColBERT contrastive supervision over `LegalChunkEmbedder.build_embedding_text()` strings.

**Key Components**:
- **`src/training/contrastive_dataset.py` & `src/cli/prepare_training_data.py`**:
  - `load_provision_index()` & `load_positive_pairs()`: Validates externally prepared `(query, positive_id)` pairs against extracted Act datasets (disallowing `section_summary` positives unless `allow_summary_positives=True`).
  - `split_positive_pairs()`: Creates leak-free `(act_slug, sec)`-grouped `train`/`val`/`test` splits while forcing `DEFAULT_RESERVED_SECTIONS` (`company_act_2063:3`, `company_act_2063:13`, `company_act_2063:43`) into `test`.
  - `mine_hard_negatives()` & `build_contrastive_dataset()`: Uses `BGEM3HybridScorer` (or offline `LexicalFallbackScorer`) to mine blended same-**Section** sibling + corpus Top-K hard negatives while excluding `positive_id`, `relevant_ids`, and `section_summary` **Provisions**, exporting `train.jsonl`, `val.jsonl`, `test.jsonl`, `pilot_train.jsonl`, and `split_summary.json`.
- **`src/training/m3_lora_trainer.py`**:
  - `PRESETS` (`free_pilot` for Colab T4, `pro_full` for L4/A100) & `resolve_preset()`: Configures `TrainingPreset` hyperparameters (`unified_finetuning=True`, `use_self_distill=True`, LoRA on `("query", "key", "value", "dense")`).
  - `ensure_single_process_dist()` & `apply_m3_lora()`: Initializes single-rank `torch.distributed` and wraps `EncoderOnlyEmbedderM3Model` with `peft` LoRA adapters while keeping `colbert_linear` and `sparse_linear` trainable.
  - `train_m3_lora()`, `merge_live_m3_model()`, `merge_and_export_m3_checkpoint()`, and `validate_merged_checkpoint_dir()`: Merges LoRA adapters via `merge_and_unload()` into a standalone checkpoint (`config.json`, model weights, tokenizer files, `colbert_linear.pt`, `sparse_linear.pt`) for drop-in loading via `Settings.EMBEDDING_MODEL`. Supports `--dry-run` / `--print-config`, `--merge-only`, and `--no-merge`.
- **`notebooks/bge_m3_colab_training.ipynb`**: Step-by-step Colab notebook covering baseline evaluation, dataset preparation, `free_pilot` → `pro_full` training, LoRA merge, baseline delta verification, and local `EMBEDDING_MODEL` + `python -m src.cli.ingest --recreate` handoff.

"""
Embedder Module
===============
Loads BAAI/bge-m3 via SentenceTransformer and generates dense vector
embeddings for structured legal-text chunks produced by the extraction
pipeline.

Usage:
    from src.embedding.embedder import LegalChunkEmbedder

    embedder = LegalChunkEmbedder()
    vectors  = embedder.embed_chunks(chunks, act_source="company_act")
"""

import logging
import os
import uuid
from collections.abc import Mapping
from typing import Any

# Suppress noisy HuggingFace Hub logs during model download.
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

from FlagEmbedding import BGEM3FlagModel

from src.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default model – BAAI/bge-m3: multilingual, 1024-dim, supports Nepali.
# ---------------------------------------------------------------------------
DEFAULT_MODEL_NAME: str = "BAAI/bge-m3"
EMBEDDING_DIM: int = 1024


def resolve_embedding_model_name(model_name: str | None = None) -> str:
    """Resolve an explicit model name, configured ``EMBEDDING_MODEL``, or default."""
    explicit = (model_name or "").strip()
    if explicit:
        return explicit
    configured = (get_settings().EMBEDDING_MODEL or "").strip()
    return configured or DEFAULT_MODEL_NAME


def compute_lexical_score(
    weights_1: Mapping[Any, float],
    weights_2: Mapping[Any, float],
) -> float:
    """Compute sparse lexical dot-product score between two BGE-M3 token-weight maps."""
    if len(weights_1) > len(weights_2):
        weights_1, weights_2 = weights_2, weights_1
    return float(
        sum(
            float(weight) * float(weights_2[token])
            for token, weight in weights_1.items()
            if token in weights_2
        )
    )


class LegalChunkEmbedder:
    """Wraps BGEM3FlagModel to embed Nepali legal-text chunks (Dense & Sparse)."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        batch_size: int = 32,
        show_progress: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        model_name : str | None
            HuggingFace model identifier or local path. Defaults to
            ``Settings.EMBEDDING_MODEL`` (falling back to ``DEFAULT_MODEL_NAME``).
        device : str | None
            Torch device string (``"cpu"``, ``"cuda"``).  ``None`` = auto-detect.
        batch_size : int
            Encoding batch size – tune to your GPU memory.
        show_progress : bool
            Display a tqdm progress bar during encoding.
        """
        resolved_model = resolve_embedding_model_name(model_name)
        # Auto-detect CUDA GPU when no device is specified.
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        use_fp16 = device == "cuda"
        self.model_name = resolved_model
        self.model = BGEM3FlagModel(resolved_model, use_fp16=use_fp16, device=device)
        self.batch_size = batch_size
        self.show_progress = show_progress

        logger.info(
            "Model loaded  ▸ model=%s  ▸ dim=%d  ▸ device=%s",
            resolved_model,
            EMBEDDING_DIM,
            device,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int | None = None,
        max_length: int | None = None,
        return_dense: bool = True,
        return_sparse: bool = True,
        return_colbert_vecs: bool = False,
    ) -> dict[str, Any]:
        """Encode texts via the underlying ``BGEM3FlagModel`` using embedder defaults."""
        encode_kwargs: dict[str, Any] = {
            "batch_size": batch_size if batch_size is not None else self.batch_size,
            "return_dense": return_dense,
            "return_sparse": return_sparse,
            "return_colbert_vecs": return_colbert_vecs,
        }
        if max_length is not None:
            encode_kwargs["max_length"] = max_length
        return self.model.encode(texts, **encode_kwargs)

    def embed_texts(self, texts: list[str]) -> dict[str, Any]:
        """
        Encode a list of raw text strings into dense and sparse vectors.

        Returns
        -------
        Dict
            Contains 'dense_vecs' and 'lexical_weights'.
        """
        # BGEM3FlagModel.encode returns a dict with 'dense_vecs' and 'lexical_weights'
        return self.encode(
            texts,
            batch_size=self.batch_size,
            return_dense=True,
            return_sparse=True,
            return_colbert_vecs=False,
        )

    @staticmethod
    def build_embedding_text(chunk: dict[str, Any]) -> str:
        """
        Compose the **whole Provision** into a single embedding string by
        combining every available field:

        1. Hierarchy path  (परिच्छेद → दफा → उपदफा → खण्ड)
        2. Main text
        3. Provisos  (तर …)
        4. Explanations  (स्पष्टीकरण …)

        Example output::

            परिच्छेद: कम्पनीको संस्थापना | दफा: संक्षिप्त नाम र प्रारम्भ
            | उपदफा: (२) | यस ऐनको नाम … | तर कुनै पब्लिक कम्पनीले …

        The *stored* text in the Qdrant payload remains the original
        raw ``chunk["text"]`` for display purposes.
        """
        hierarchy = chunk.get("hierarchy", {})
        sections: list[str] = []

        # ── Hierarchy labels ────────────────────────────────────────
        if chunk.get("act_title"):
            sections.append(f"ऐन: {chunk['act_title']}")
        if "ch_title" in hierarchy:
            sections.append(f"परिच्छेद: {hierarchy['ch_title']}")
        if "sec_title" in hierarchy:
            sections.append(f"दफा: {hierarchy['sec_title']}")
        if "sub" in hierarchy:
            sections.append(f"उपदफा: ({hierarchy['sub']})")
        if "clause" in hierarchy:
            sections.append(f"खण्ड: ({hierarchy['clause']})")
        if "sub_cl" in hierarchy:
            sections.append(f"उपखण्ड: ({hierarchy['sub_cl']})")

        # ── Main body text ──────────────────────────────────────────
        sections.append(chunk["text"])

        # ── Provisos (तर …) ────────────────────────────────────────
        sections.extend(chunk.get("provisos", []))

        # ── Explanations (स्पष्टीकरण …) ────────────────────────────
        sections.extend(chunk.get("explanations", []))

        return " | ".join(sections)

    @staticmethod
    def _build_embedding_text(chunk: dict[str, Any]) -> str:
        """Backward-compatible alias for :meth:`build_embedding_text`."""
        return LegalChunkEmbedder.build_embedding_text(chunk)

    def build_embedding_texts(self, chunks: list[dict[str, Any]]) -> list[str]:
        """Compose context-enriched embedding strings for a list of Provisions."""
        return [self.build_embedding_text(chunk) for chunk in chunks]

    def embed_chunks(
        self,
        chunks: list[dict[str, Any]],
        act_source: str,
    ) -> list[dict[str, Any]]:
        """
        Embed pipeline JSON chunks and return Qdrant-ready point dicts.

        Each returned dict has:
        - ``point_id``  : deterministic UUID derived from chunk ``id``.
        - ``vector``    : list[float] of length ``EMBEDDING_DIM`` (dense).
        - ``sparse``    : dict of ``{token_id: weight}`` (lexical sparse).
        - ``payload``   : dict with ``id``, ``type``, ``hierarchy``,
                          ``text``, ``act_source``, ``stats``.

        The embedding is generated from *context-enriched* text
        (hierarchy titles + raw text) so short fragments are
        semantically meaningful.  The payload ``text`` still stores
        the original raw text.

        Parameters
        ----------
        chunks : list[dict]
            Chunk list straight from the pipeline JSON (``dataset["chunks"]``).
        act_source : str
            Identifier of the source act (e.g. ``"comapy_act_dataset"``).
        """
        if not chunks:
            logger.warning("Empty chunk list – nothing to embed.")
            return []

        # Build context-enriched texts for embedding.
        texts = self.build_embedding_texts(chunks)
        embeddings = self.embed_texts(texts)
        dense_vecs = embeddings["dense_vecs"]
        sparse_vecs = embeddings["lexical_weights"]

        points: list[dict[str, Any]] = []
        for chunk, dense_vec, sparse_vec in zip(chunks, dense_vecs, sparse_vecs):
            # Deterministic UUID so re-ingesting the same chunk overwrites
            # rather than duplicating.
            point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, chunk["id"]))

            payload: dict[str, Any] = {
                "chunk_id": chunk["id"],
                "type": chunk.get("type", ""),
                "hierarchy": chunk.get("hierarchy", {}),
                "text": chunk["text"],
                "act_source": act_source,
                "stats": chunk.get("stats", {}),
            }

            # Carry optional hierarchy/authority/temporal fields when present.
            for optional_key in (
                "parent_id",
                "act_slug",
                "act_title",
                "citation",
                "page",
                "status",
                "effective_date",
                "bs_year",
                "authority_tier",
                "source_type",
                "requirement_category",
                "amendment_note",
                "provisos",
                "explanations",
                "refs",
            ):
                if optional_key in chunk and chunk[optional_key] is not None:
                    payload[optional_key] = chunk[optional_key]

            points.append(
                {
                    "point_id": point_id,
                    "vector": dense_vec.tolist(),
                    "sparse": sparse_vec, # Dict of token_id: weight
                    "payload": payload,
                }
            )

        logger.info(
            "Embedded %d chunks from '%s' (dim=%d).",
            len(points),
            act_source,
            EMBEDDING_DIM,
        )
        return points
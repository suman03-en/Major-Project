# Nepali Legal RAG

A grounded legal and business-registration assistant for Nepal that combines statutory text retrieval with procedural knowledge-graph navigation.

## Language

**Act**:
A statutory enactment, regulation (Niyamawali), or official legal instrument ingested into the knowledge base.
_Avoid_: Document, file, law-text

**Section**:
A numbered statutory division (`दफा`) within an Act, identified by `sec` without requiring a chapter number.
_Avoid_: Article, part

**Provision**:
A single retrievable statutory unit (subsection, clause, proviso, or section summary) stored in the vector index with citations and temporal status.
_Avoid_: Chunk, snippet, record

**Procedure**:
A named multi-step administrative workflow (`Process → Step`) in the knowledge graph linking required documents, offices, fees, and wait times.
_Avoid_: Workflow, guide, flow

**Query Shape**:
The structural classification (`SIMPLE`, `BROAD`, `MULTI_PART`) used by `QueryTransformer` to decide between single-query translation, multi-query expansion, or query decomposition.
_Avoid_: Query intent (which denotes routing: `PROCEDURAL`, `LEGAL_FACT`, `OUT_OF_SCOPE`)

**Citation**:
A deduplicated, grounded statutory reference (`Act, Section/Subsection`) attached to an assistant turn and filtered to only the Provisions actually cited in the answer.
_Avoid_: Raw chunk dump

**Conversation**:
A persisted multi-turn session in `SQLiteSessionStore` (`sessions` + `messages`) maintaining turn history, citations, thinking steps, and active Procedure state.
_Avoid_: Ephemeral chat

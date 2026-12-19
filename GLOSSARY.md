# BizGuide: A Knowledge-Driven Business Registration Navigation and Agentic Platform Using RAG and LLM

A grounded legal and business-registration assistant for Nepal that combines statutory text retrieval with procedural knowledge-graph navigation.

## Language

**Legal Instrument**:
Any official legal or administrative source ingested into the knowledge base (Constitution, Act, Regulation, Rule, Directive, or Official Notice), ranked by `Authority Tier`.
_Avoid_: Document, file, law-text

**Authority Tier**:
The 7-level legal precedence rank (`1: Constitution` → `7: Secondary source`) determining which source prevails when provisions conflict.

**Act**:
A statutory enactment passed by Parliament (`ऐन`), sitting at Authority Tier 2 above Regulations, Rules, and Directives.
_Avoid_: Using "Act" as an umbrella for Directives or Notices

**Section**:
A numbered statutory division (`दफा`) within a Legal Instrument, identified by `sec` without requiring a chapter number.
_Avoid_: Article, part

**Subsection**:
A numbered subdivision (`उपदफा`) directly under a Section, written in parentheses like `(१)`.

**Clause**:
A lettered subdivision (`खण्ड`) under a Section or Subsection, written with Devanagari consonants like `(क)`, `(ख)`.
_Avoid_: Confusing Clause (`खण्ड`) with Subsection (`उपदफा`)

**Sub-clause**:
A numbered subdivision (`उपखण्ड`) nested inside a Clause, written like `(१)`, `(२)` or `(i)`, `(ii)`.

**Proviso**:
A statutory exception or qualification attached to a Provision (`प्रतिबन्धात्मक वाक्यांश`, typically introduced by `तर`).

**Explanation**:
An authoritative statutory clarification appended to a Provision (`स्पष्टीकरण`).

**Requirement Category**:
The four-way classification separating `Statutory` (Act), `Regulatory` (Regulation/Rule), `Administrative` (Directive/Notice/office workflow), and `Practical recommendation` (non-binding guidance).

**Conditionality**:
Whether a legal requirement is `Mandatory`, `Conditional`, `Optional`, or `Exempted`, including entity-specific applicability.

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

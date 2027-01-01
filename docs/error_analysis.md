
# Quantitative IR Error Analysis (Issue #14)

## Overview

An error analysis was performed on the 10 evaluation queries out of 40 in `ground_truth_40.json` where the Information Retrieval pipeline failed to retrieve at least one relevant chunk in the Top-3 results (Recall@3 failure).

## Failure Categories & Root Cause Analysis

### 1. Colloquial Vocabulary Mismatch

- **Queries affected:** #16
- **Root Cause:** The query uses informal/colloquial phrasing ("преписвам", "подсказвам") while the source regulatory text relies strictly on formal legal terminology ("нерегламентирани средства", "нарушаване на изпитния ред"). BM25 lexical search failed to match terms.

### 2. Multi-part / Complex Queries

- **Queries affected:** #9, #13, #27, #29
- **Root Cause:** Queries contain multiple independent sub-questions requiring information spread across different articles or paragraphs. The retrieval pipeline retrieved a chunk addressing only one aspect, pushing other necessary chunks outside Top-3.

### 3. Document Context Mismatch

- **Queries affected:** #24, #25
- **Root Cause:** Queries regarding student scholarships retrieved generic student rights/obligations from general regulations (`PUDSU`, `PODSU`) instead of scoping strictly to the specialized scholarship regulations (`STIPENDII`).

### 4. Granularity & Adjacent Chunk Penalization

- **Queries affected:** #15, #23, #26
- **Root Cause:** The retriever identified adjacent paragraphs or items within the correct document section, but the Cross-Encoder reranker demoted the exact annotated ground truth chunk just below the Top-3 threshold.

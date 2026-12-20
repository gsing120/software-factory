# Contract: rattle-recall semantic search

## Requires
- effects: none
- Corpus is the factory's own contracts, docs, lessons, and code.
- Search runs in the agent process: no network, no API key, no vector database.

## Ensures
- Median query latency is under 10 ms on the indexed corpus, measured by bench, never claimed.
- Ranking is deterministic: same corpus and query always return the same hits in the same order.
- Paraphrased queries still retrieve the governing contract or lesson (synonym + trigram features).
- The index is rebuildable from source files at any time; it is a cache, never the truth.
- Queries over an empty or unreadable corpus are rejected with default deny and no hits, never fabricated results.

## Failure modes
- Median latency at or over 10 ms: verdict rejected, shrink corpus or features before shipping.
- Empty corpus: report plainly, return no hits.

## Assumptions
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.

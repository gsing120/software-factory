# Rattle Recall: semantic search inside the factory

Moss (usemoss/moss, a Y Combinator startup, about 6.3k GitHub stars when
checked Dec 20, 2026) proved the demand: semantic search in under 10 ms,
inside the agent's own runtime, with an OpenAI-compatible API and examples
for Pipecat, LiveKit, and Next.js. Moss itself is a hosted, credentialed
service (BSD-2-Clause + PolyForm Shield, project id and key, billed
credits), so the factory gets an independent implementation of the idea,
written around a Rattle contract. No code copied, no API key, no network.

## What it does

`sf recall` indexes the factory's own memory: contracts, docs, promoted
lessons, recorded failure lessons, and code. Ranking is hybrid: TF-IDF
cosine over token and character-trigram features, exact-term boost, and
small synonym expansion, so a paraphrased question still finds the
governing contract or lesson. It runs in the agent process, zero
dependencies, and the index is a rebuildable cache, never the truth.

Latency is measured, not claimed. The contract win requires a median
query under 10 ms on the indexed corpus, checked by `sf recall bench`.
Measured Dec 20, 2026 on this repo: 563 chunks, median 1.55 ms,
p95 2.52 ms, verdict win.

## Commands

```bash
python3 -m software_factory recall demo --repo .
python3 -m software_factory recall query "how do lessons get promoted" --repo .
python3 -m software_factory recall bench --repo .
python3 -m software_factory recall plan --repo .
```

Verdict core in Rattle at `rattle-recall/src/lib.rt`. Honest limit: the
`.rt` scaffold is not yet compiled by the research-preview Rattle
toolchain, dated in `contracts/rattle-recall.md`. This is hybrid
lexical-semantic ranking, not a neural embedding model; it wins on
latency, privacy, and zero setup for factory-scale corpora.

# Contract: rattle-decay attention decay and context pollution prevention

## Requires
- effects: fs (read/write only `.factory/attention.json` during ledger persistence; scaffold writes only `contracts/rattle-decay.md` and `rattle-decay/`)
- Python 3.11+ standard library only with zero third-party runtime dependencies and zero network calls.
- Decay parameters are validated under default deny: `half_life > 0`, `frequency_boost >= 0`, `threshold >= 0`, `max_tokens > 0`, and non-empty keys.
- Pinned or protected sections (`priority >= 100` or `pinned=True`) are explicitly marked before context packing.

## Ensures
- Decayed attention score follows `base_weight * (0.5 ** (age / half_life)) * (1.0 + frequency_boost * log1p(access_count))` deterministically for every tracked key.
- Pinned entries and protected sections (`priority >= 100`) are never evicted as stale regardless of turn age.
- Stale non-protected topics below `eviction_threshold` are evicted before truncating active or frequently accessed topics.
- Recall integration preserves the zero-overhead fast path when `attention_ledger is None` and filters stale tracked sources while boosting active frequent sources when decay is enabled.
- Multi-turn benchmark proof requires `decay_tokens < naive_tokens`, `decay_recall_accuracy >= naive_recall_accuracy`, 100% retention of frequent active topics, non-zero eviction of stale topics, and median query latency under 10 ms.
- Every decay report emits a canonical offline-verifiable SHA-256 (and optional HMAC-SHA256) receipt verified via constant-time `hmac.compare_digest`; tampered receipts are rejected under default deny.
- The verdict core is written in Rattle (`rattle-decay/src/lib.rt`) and mirrored by the Python harness.

## Failure modes
- Invalid parameters (`half_life <= 0`, negative `threshold`, `max_tokens <= 0`, or empty key): raises `ValueError` immediately under default deny.
- Empty context item corpus passed to `evaluate_decay_budget`: returns `verdict="rejected"` with diagnostic reason and a verifiable receipt.
- Receipt payload digest or HMAC signature mismatch: `verify_decay_receipt` returns `(False, errors)` and rejects the artifact.
- Accuracy regression, zero token savings, or dropped frequent active topic in benchmark proof: verdict evaluates to `"rejected"`.

## Assumptions
- Turn-based exponential half-life decay with logarithmic frequency reinforcement captures multi-turn working-memory relevance without requiring external embeddings or stateful vector services.
- Approximate token counting (`ceil(len(text) / 4)`) provides deterministic, provider-independent token budget measurement.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.

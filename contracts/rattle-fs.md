# Contract: rattle-fs shared workspace filesystem for agents

## Requires
- effects: fs (chunk store / metadata persistence and mount sync write only under caller-chosen directories; no network calls)
- Python 3.11+ standard library only with zero third-party runtime dependencies.
- Inspiration only: the Compound-style idea (one cloud `workspace/` mounted everywhere, large files streamed on demand, <0.5s propagation, metadata store tracking versions separate from byte store, ephemeral workers). No public Compound repository or licence was found in research (explainer videos only; adjacent prior art Cloudflare `artifact-fs` Apache-2.0 and Turso `agentfs` MIT noted, not copied). This lane is an independent clean-room implementation under the repo MIT licence.
- Paths are workspace-relative under default deny: absolute paths, `..` escapes, backslashes and NUL bytes raise `ValueError`.
- `chunk_size > 0`, lease `ttl_seconds > 0`, lease mode in {exclusive, shared}, non-empty author/agent/snapshot names.

## Ensures
- Content-addressed chunk store: every chunk is keyed by its SHA-256; identical chunks across files and versions are stored once (dedupe hits and bytes saved are accounted in `ChunkStore.stats()`); disk-backed chunks are integrity-checked on load.
- Versioned files: every write/delete/rollback/restore/merge appends a new version with parent pointer, author, message and content SHA-256; history is never rewritten; rollback restores old content as a new version; no-op writes create no version and no event.
- Optimistic concurrency: a write whose `base_version` is stale raises `ConflictError` instead of clobbering; `merge_write` 3-way merges text (base/ours/theirs), combining non-overlapping edits and raising `MergeConflictError` with conflict markers on overlapping edits.
- Live change feed: subscribers are notified synchronously inside the write (propagation is the callback cost, measured in the bench against the 500 ms budget); `poll(since_seq)` gives offline/ephemeral agents exact catch-up; prefix filters apply to both.
- Range streaming reads: `read_range` fetches only chunks overlapping the requested range and reports chunks touched/total and bytes fetched; `stream` yields chunk by chunk so large files never land in memory whole.
- Agent leases/locks with expiry: exclusive leases block other agents' writes and conflicting acquisitions (including subtree overlap), shared leases coexist, expired leases stop blocking and can be reaped, renewal of an expired lease is denied.
- Snapshot/restore: a snapshot pins {path: version} plus the tree SHA-256; restore appends versions (and tombstones files absent from the snapshot) and reports whether the resulting tree hash matches the snapshot.
- Mount-like local sync dir: `Mount.pull` materializes the workspace transferring only chunks the mount has never seen; `Mount.push` ingests local edits with optimistic concurrency and clean text merge on divergence; local and shared tree digests converge after sync.
- Ephemeral worker checkout: a worker gets a materialized subtree plus leases, commits changes back, and its directory/leases are discarded on close while the workspace persists.
- Persistence split: metadata ledger as JSON plus content-addressed chunk files (metadata-store / byte-store roles); loading verifies the tree digest and rejects mismatch.
- Bench proof vs naive full-copy sync: after a small edit round, delta sync transfers strictly fewer bytes than copying every byte, both end at the identical tree SHA-256 (also equal to the workspace digest), propagation stays under 500 ms, and the receipt verifies while a tampered copy is rejected; otherwise the verdict is `rejected`.
- Every report can emit a canonical offline-verifiable SHA-256 (and optional HMAC-SHA256 via `SF_RECEIPT_KEY`) receipt verified via constant-time `hmac.compare_digest`; tampered receipts are rejected under default deny.
- The verdict core is written in Rattle (`rattle-fs/src/lib.rt`) and mirrored by the Python harness (`fs_is_win`, `lease_blocks`, `range_is_minimal`).

## Failure modes
- Illegal path, non-positive chunk size/TTL, bad lease mode, empty author: raises `ValueError` immediately under default deny.
- Reading a missing path, tombstone, or unknown version: raises `FileNotFoundError`; unknown snapshot raises `KeyError`.
- Stale-base write: `ConflictError` carrying path, base and current version; overlapping merge: `MergeConflictError` carrying marked-up text and region count.
- Write under another agent's live exclusive lease, or acquiring a conflicting lease: `LeaseError`.
- Chunk integrity failure or loaded tree-digest mismatch: `RattleFSError`, nothing is served.
- Receipt payload digest or HMAC mismatch: `verify_fs_receipt` returns `(False, errors)`.
- Bench byte regression, hash divergence, propagation at/over 500 ms, or unverifiable receipt: verdict evaluates to `"rejected"`.

## Assumptions
- In-process metadata ledger with synchronous subscriber notification is the honest local analogue of a Durable Object + push feed; `save`/`load` and the mount chunk cache are the seams a network transport would replace, and no network latency is claimed.
- Fixed-size chunking dedupes identical blocks and in-place edits well; insertions shift later chunk boundaries (content-defined chunking is future work, listed in the completeness inventory under `not_claimed`).
- Mount-like means a synced directory, not a FUSE/POSIX mount; no authN/authZ beyond author labels and leases.
- @assumed(review-by: 2027-01-20) Rattle .rt scaffold is not yet compiled by the research-preview toolchain.

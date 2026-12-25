"""Rattle Recall: in-process semantic search for the factory.

Moss (usemoss/moss, YC) proved the demand: semantic search in under 10 ms,
inside the agent's own runtime, no round trip to a vector database. Moss is
a hosted, credentialed service (BSD-2-Clause + PolyForm Shield), so this is
an independent implementation of the idea for the factory, not a copy:

- Indexes the factory's own memory: contracts, docs, lessons, code.
- Hybrid ranking: BM25 lexical score plus TF-IDF cosine over token and
  character-trigram features, with small synonym expansion, so paraphrased
  queries still find the right chunk.
- Runs in-process, zero dependencies, no network, no API key.
- Latency is measured, not claimed: the contract win requires a median
  query under 10 ms on the indexed corpus, verified by ``sf recall bench``.
- Verdict core written in Rattle (``rattle-recall/src/lib.rt``).
"""

from __future__ import annotations

from array import array
import datetime
import hashlib
import heapq
import hmac
import json
import math
import subprocess
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

RECALL_SCHEMA_VERSION = "1.0"
RECALL_TOOL_NAME = "rattle-recall"

_TOKEN = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    "the a an and or of to in is are for with on by as at from that this it be "
    "not no do does how what when where which who".split()
)
_SYNONYMS = {
    "fast": ("speed", "speedup", "latency", "performance", "quick"),
    "faster": ("speed", "speedup", "fast", "latency"),
    "result": ("output", "identical", "same"),
    "closed": ("watertight", "solid", "manifold"),
    "repair": ("heal", "healing", "recover"),
    "speed": ("fast", "speedup", "latency", "performance"),
    "heal": ("healing", "repair", "recover", "self-healing"),
    "learn": ("lesson", "lessons", "memory", "promote"),
    "search": ("recall", "retrieval", "find", "query", "semantic"),
    "mesh": ("3d", "solid", "watertight", "model"),
    "contract": ("ensures", "requires", "clause", "spec"),
    "agent": ("loop", "coder", "orchestrator"),
    "fail": ("failure", "failed", "error", "broken"),
    "money": ("transfer", "balance", "payment"),
}

_SUFFIX_RULES: tuple[tuple[str, str, int], ...] = (
    ("izations", "ize", 3),
    ("ization", "ize", 3),
    ("ational", "ate", 3),
    ("fulness", "ful", 3),
    ("ousness", "ous", 3),
    ("iveness", "ive", 3),
    ("ements", "", 3),
    ("ement", "", 3),
    ("ments", "", 3),
    ("ment", "", 3),
    ("ness", "", 3),
    ("ings", "", 3),
    ("ing", "", 3),
    ("ied", "y", 3),
    ("ies", "y", 3),
    ("ers", "", 3),
    ("ed", "", 3),
    ("es", "", 3),
    ("ly", "", 3),
    ("er", "", 3),
    ("s", "", 3),
)


def _stem(token: str) -> str:
    """Lightweight deterministic English suffix stemmer (pure stdlib)."""
    if len(token) <= 3 or "_" in token or token.isdigit():
        return token
    for suffix, repl, min_base in _SUFFIX_RULES:
        if token.endswith(suffix):
            base = token[: -len(suffix)]
            if len(base) >= min_base:
                if suffix == "s" and token.endswith(("ss", "us", "is")):
                    return token
                # Collapse doubled trailing consonant after stripping -ing/-ed/-er
                if suffix in ("ing", "ed", "er") and len(base) >= 3 and base[-1] == base[-2] and base[-1] not in "lsz":
                    base = base[:-1]
                return base + repl
    return token


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _stemmed_tokens(tokens: list[str]) -> list[str]:
    return [_stem(t) for t in tokens]


def _features(tokens: list[str]) -> Counter:
    feats: Counter = Counter()
    intern = sys.intern
    for token in tokens:
        t_i = intern(token)
        feats[t_i] += 2.0
        st = _stem(token)
        if st != token:
            feats[intern(st)] += 1.2
        padded = f"#{token}#"
        for i in range(len(padded) - 2):
            feats[intern("~" + padded[i:i + 3])] += 0.5
    return feats


class RecallIndex:
    """In-process hybrid BM25 + TF-IDF trigram cosine index over text chunks."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75, alpha: float = 0.5) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.alpha = float(alpha)
        self.chunks: list[dict[str, Any]] = []
        self._idf: dict[str, float] = {}
        self._bm25_idf: dict[str, float] = {}
        self._bm25_tf: list[Counter] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 1.0
        self._vectors: list[dict[str, float]] = []
        self._postings: dict[str, Any] = defaultdict(lambda: array("I"))
        self._bm25_postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        self._exact_postings: dict[str, Any] = defaultdict(lambda: array("I"))
        self._token_sets: list[frozenset[str]] = []
        self._source_multipliers: list[float] = []

    def add(
        self,
        source: str,
        text: str,
        *,
        doc_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        added = 0
        meta = dict(metadata) if metadata else {}
        effective_doc_id = doc_id if doc_id is not None else source
        for chunk in _chunk_text(text):
            tokens = _tokens(chunk)
            if len(tokens) < 3:
                continue
            self.chunks.append({
                "doc_id": effective_doc_id,
                "source": source,
                "text": chunk,
                "tokens": tokens,
                "metadata": dict(meta),
            })
            added += 1
        return added

    def upsert_doc(
        self,
        doc_id: str,
        source: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Insert or replace all chunks belonging to ``doc_id`` and rebuild index."""
        self.chunks = [c for c in self.chunks if c.get("doc_id") != doc_id]
        added = self.add(source, text, doc_id=doc_id, metadata=metadata)
        self.build()
        return added

    def delete_doc(self, doc_id: str) -> int:
        """Delete all chunks belonging to ``doc_id`` and rebuild index."""
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.get("doc_id") != doc_id]
        removed = before - len(self.chunks)
        if removed:
            self.build()
        return removed

    def build(self) -> "RecallIndex":
        df: Counter = Counter()
        bm25_df: Counter = Counter()
        raw_vectors: list[Counter] = []
        self._bm25_tf = []
        self._doc_lens = []

        for chunk in self.chunks:
            toks = chunk["tokens"]
            stems = _stemmed_tokens(toks)
            tf = Counter(stems)
            self._bm25_tf.append(tf)
            self._doc_lens.append(len(stems))
            for term in tf:
                bm25_df[term] += 1

            feats = _features(toks)
            raw_vectors.append(feats)
            for feat in feats:
                df[feat] += 1

        total = max(len(self.chunks), 1)
        self._avgdl = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0
        if self._avgdl <= 0.0:
            self._avgdl = 1.0
        self._idf = {f: math.log(1 + total / (1 + count)) for f, count in df.items()}
        self._bm25_idf = {
            term: math.log((total - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in bm25_df.items()
        }
        self._vectors = []
        self._postings = defaultdict(lambda: array("I"))
        self._bm25_postings = defaultdict(list)
        self._exact_postings = defaultdict(lambda: array("I"))
        self._token_sets = []
        self._source_multipliers = []
        k1 = self.k1
        b = self.b
        avgdl = self._avgdl
        bm25_idf = self._bm25_idf
        idf_map = self._idf
        intern = sys.intern

        for idx in range(len(raw_vectors)):
            feats = raw_vectors[idx]
            raw_vectors[idx] = None  # type: ignore[assignment]
            vector: dict[str, float] = {}
            norm_sq = 0.0
            for f, c in feats.items():
                w = (1.0 + math.log(c)) * idf_map.get(f, 0.0)
                vector[f] = w
                norm_sq += w * w
                self._postings[f].append(idx)
            inv_norm = 1.0 / (math.sqrt(norm_sq) or 1.0)
            for f in vector:
                vector[f] *= inv_norm
            self._vectors.append(vector)

            chunk_toks = self.chunks[idx]["tokens"]
            tset = frozenset(intern(t) for t in chunk_toks) | frozenset(intern(t) for t in _stemmed_tokens(chunk_toks))
            self._token_sets.append(tset)
            for tok in tset:
                self._exact_postings[tok].append(idx)

            tf_map = self._bm25_tf[idx]
            denom_base = k1 * (1.0 - b + b * (self._doc_lens[idx] / avgdl))
            for term, tf in tf_map.items():
                if tf > 0:
                    idf_val = bm25_idf.get(term, 0.0)
                    if idf_val > 0.0:
                        self._bm25_postings[intern(term)].append(
                            (idx, idf_val * ((tf * (k1 + 1.0)) / (tf + denom_base)))
                        )

            source = self.chunks[idx]["source"]
            if source.startswith("contracts/") or source.startswith("docs/"):
                self._source_multipliers.append(1.25)
            elif source.startswith("tests/") or "/test_" in source:
                self._source_multipliers.append(0.55)
            else:
                self._source_multipliers.append(1.0)
        return self

    def _matches_filters(self, chunk: dict[str, Any], filters: dict[str, Any] | None) -> bool:
        if not filters:
            return True
        meta = chunk.get("metadata") or {}
        for key, expected in filters.items():
            actual = meta.get(key) if key in meta else chunk.get(key)
            if isinstance(expected, (list, tuple, set, frozenset)):
                if actual not in expected:
                    return False
            else:
                if actual != expected:
                    return False
        return True

    def _bm25_score(self, idx: int, query_stems: list[str]) -> float:
        tf_map = self._bm25_tf[idx]
        dl = self._doc_lens[idx]
        k1 = self.k1
        b = self.b
        denom_base = k1 * (1.0 - b + b * (dl / self._avgdl))
        score = 0.0
        bm25_idf = self._bm25_idf
        for term in query_stems:
            tf = tf_map.get(term, 0)
            if tf <= 0:
                continue
            idf = bm25_idf.get(term, 0.0)
            score += idf * ((tf * (k1 + 1.0)) / (tf + denom_base))
        return score / (score + 1.0) if score > 0.0 else 0.0

    def query(
        self,
        text: str,
        *,
        top_k: int = 5,
        attention_ledger: Any | None = None,
        current_turn: int | None = None,
        decay_threshold: float = 0.0,
        record_hits: bool = False,
        filters: dict[str, Any] | None = None,
        min_score: float = 0.0,
        alpha: float | None = None,
    ) -> dict[str, Any]:
        if decay_threshold < 0:
            raise ValueError("decay_threshold must be >= 0")
        eff_alpha = self.alpha if alpha is None else max(0.0, min(1.0, float(alpha)))
        start = time.perf_counter()
        if not text or not text.strip() or not self.chunks:
            empty_result: dict[str, Any] = {
                "query": text,
                "hits": [],
                "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                "corpus_chunks": len(self.chunks),
            }
            if attention_ledger is not None:
                empty_result["dropped_stale"] = 0
            return empty_result
        query_tokens = _tokens(text)
        expanded = list(query_tokens)
        for token in query_tokens:
            expanded.extend(_SYNONYMS.get(token, ()))
            st = _stem(token)
            if st != token:
                expanded.extend(_SYNONYMS.get(st, ()))
        query_stems = list(dict.fromkeys(_stemmed_tokens(expanded)))
        qfeats = _features(expanded)
        idf = self._idf
        qvector = {f: (1 + math.log(c)) * idf.get(f, 0.5) for f, c in qfeats.items()}
        qnorm = math.sqrt(sum(v * v for v in qvector.values())) or 1.0
        q_items = [(f, v / qnorm) for f, v in qvector.items()]
        postings = self._postings
        bm25_postings = self._bm25_postings
        exact_postings = self._exact_postings
        vectors = self._vectors
        token_sets = self._token_sets
        multipliers = self._source_multipliers
        exact_weight = 0.35 / max(len(query_tokens), 1)
        query_stem_pairs = [(t, _stem(t)) for t in query_tokens]
        chunks = self.chunks

        # Stage 1: inverted-list BM25 + exact-token accumulation (O(postings), avoids scanning full corpus)
        bm25_raw: dict[int, float] = {}
        for term in query_stems:
            plist = bm25_postings.get(term)
            if plist:
                for idx, contrib in plist:
                    bm25_raw[idx] = bm25_raw.get(idx, 0.0) + contrib

        exact_hits_map: dict[int, int] = {}
        for t, st in query_stem_pairs:
            if t == st:
                plist_t = exact_postings.get(t)
                if plist_t:
                    for idx in plist_t:
                        exact_hits_map[idx] = exact_hits_map.get(idx, 0) + 1
            else:
                seen_for_tok: set[int] = set()
                pt = exact_postings.get(t)
                if pt:
                    seen_for_tok.update(pt)
                ps = exact_postings.get(st)
                if ps:
                    seen_for_tok.update(ps)
                for idx in seen_for_tok:
                    exact_hits_map[idx] = exact_hits_map.get(idx, 0) + 1

        candidates_iter: Iterable[int]
        if bm25_raw or exact_hits_map:
            cand_keys = set(bm25_raw.keys())
            if exact_hits_map:
                cand_keys.update(exact_hits_map.keys())
            candidates_iter = cand_keys
        else:
            trigram_cands: set[int] = set()
            for feat in qfeats:
                hits_for_feat = postings.get(feat)
                if hits_for_feat:
                    trigram_cands.update(hits_for_feat)
            candidates_iter = trigram_cands

        shortlist_k = max(64, top_k * 12)

        if attention_ledger is None:
            if filters:
                filtered_cands = [
                    idx for idx in candidates_iter if self._matches_filters(chunks[idx], filters)
                ]
            else:
                filtered_cands = list(candidates_iter)

            # Prune large candidate sets using Stage-1 lexical upper bound before dense trigram cosine
            if len(filtered_cands) > shortlist_k and (bm25_raw or exact_hits_map):
                prelim = [
                    (
                        (
                            (bm25_raw.get(idx, 0.0) / (bm25_raw.get(idx, 0.0) + 1.0))
                            + exact_weight * exact_hits_map.get(idx, 0)
                        )
                        * multipliers[idx],
                        idx,
                    )
                    for idx in filtered_cands
                ]
                rerank_cands = [idx for _sc, idx in heapq.nlargest(shortlist_k, prelim)]
            else:
                rerank_cands = filtered_cands

            # Stage 2: exact hybrid BM25 + full TF-IDF trigram cosine rerank on shortlist
            scored = []
            one_minus_alpha = 1.0 - eff_alpha
            for idx in rerank_cands:
                vector = vectors[idx]
                v_get = vector.get
                cosine = 0.0
                for feat, weight in q_items:
                    val = v_get(feat)
                    if val is not None:
                        cosine += weight * val
                raw_b = bm25_raw.get(idx, 0.0)
                bm25 = (raw_b / (raw_b + 1.0)) if raw_b > 0.0 else 0.0
                exact_hits = exact_hits_map.get(idx, 0)
                hybrid = one_minus_alpha * bm25 + eff_alpha * cosine
                score = (hybrid + exact_weight * exact_hits) * multipliers[idx]
                if score > 0 and score >= min_score:
                    scored.append((score, idx))
            scored.sort(key=lambda item: (-item[0], item[1]))
            hits = [
                {
                    "score": round(score, 4),
                    "source": chunks[idx]["source"],
                    "doc_id": chunks[idx].get("doc_id", chunks[idx]["source"]),
                    "metadata": dict(chunks[idx].get("metadata") or {}),
                    "snippet": " ".join(chunks[idx]["text"].split())[:220],
                }
                for score, idx in scored[:top_k]
            ]
            return {
                "query": text,
                "hits": hits,
                "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                "corpus_chunks": len(self.chunks),
            }

        source_cache: dict[str, tuple[float, bool]] = {}
        dropped_stale = 0
        surviving_decayed: list[tuple[int, float]] = []
        for idx in candidates_iter:
            chunk = chunks[idx]
            if filters and not self._matches_filters(chunk, filters):
                continue
            source = chunk["source"]
            cached = source_cache.get(source)
            if cached is None:
                if source in attention_ledger:
                    attn_score = float(attention_ledger.score(source, current_turn=current_turn))
                    stale = decay_threshold > 0.0 and bool(
                        attention_ledger.is_stale(
                            source,
                            current_turn=current_turn,
                            threshold=decay_threshold,
                        )
                    )
                else:
                    attn_score = 0.0
                    stale = False
                cached = (attn_score, stale)
                source_cache[source] = cached
            attn_score, stale = cached
            if stale:
                dropped_stale += 1
                continue
            surviving_decayed.append((idx, attn_score))

        if len(surviving_decayed) > shortlist_k and (bm25_raw or exact_hits_map):
            prelim_d = [
                (
                    (
                        (bm25_raw.get(idx, 0.0) / (bm25_raw.get(idx, 0.0) + 1.0))
                        + exact_weight * exact_hits_map.get(idx, 0)
                    )
                    * multipliers[idx]
                    * (0.5 + attn_score),
                    idx,
                    attn_score,
                )
                for idx, attn_score in surviving_decayed
            ]
            rerank_decayed = [(idx, attn_score) for _sc, idx, attn_score in heapq.nlargest(shortlist_k, prelim_d)]
        else:
            rerank_decayed = surviving_decayed

        decayed_scored: list[tuple[float, int, float]] = []
        one_minus_alpha = 1.0 - eff_alpha
        for idx, attn_score in rerank_decayed:
            vector = vectors[idx]
            v_get = vector.get
            cosine = 0.0
            for feat, weight in q_items:
                val = v_get(feat)
                if val is not None:
                    cosine += weight * val
            raw_b = bm25_raw.get(idx, 0.0)
            bm25 = (raw_b / (raw_b + 1.0)) if raw_b > 0.0 else 0.0
            exact_hits = exact_hits_map.get(idx, 0)
            hybrid = one_minus_alpha * bm25 + eff_alpha * cosine
            relevance = (hybrid + exact_weight * exact_hits) * multipliers[idx]
            if relevance > 0:
                score = relevance * (0.5 + attn_score)
                if score >= min_score:
                    decayed_scored.append((score, idx, attn_score))
        decayed_scored.sort(key=lambda item: (-item[0], item[1]))
        hits = [
            {
                "score": round(score, 4),
                "source": chunks[idx]["source"],
                "doc_id": chunks[idx].get("doc_id", chunks[idx]["source"]),
                "metadata": dict(chunks[idx].get("metadata") or {}),
                "snippet": " ".join(chunks[idx]["text"].split())[:220],
                "attention_score": round(attn_score, 4),
            }
            for score, idx, attn_score in decayed_scored[:top_k]
        ]
        if record_hits and hits:
            touched: set[str] = set()
            for hit in hits:
                src = hit["source"]
                if src not in touched:
                    touched.add(src)
                    attention_ledger.touch(src, turn=current_turn)
        return {
            "query": text,
            "hits": hits,
            "dropped_stale": dropped_stale,
            "latency_ms": round((time.perf_counter() - start) * 1000, 3),
            "corpus_chunks": len(self.chunks),
        }

    def save_index(self, path: Path | str) -> Path:
        """Persist index state to a JSON file on disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": RECALL_SCHEMA_VERSION,
            "k1": self.k1,
            "b": self.b,
            "alpha": self.alpha,
            "chunks": [
                {
                    "doc_id": c.get("doc_id", c["source"]),
                    "source": c["source"],
                    "text": c["text"],
                    "tokens": c["tokens"],
                    "metadata": c.get("metadata") or {},
                }
                for c in self.chunks
            ],
        }
        out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_index(cls, path: Path | str) -> "RecallIndex":
        """Load a persisted JSON index from disk and rebuild runtime postings."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        idx = cls(
            k1=float(data.get("k1", 1.5)),
            b=float(data.get("b", 0.75)),
            alpha=float(data.get("alpha", 0.5)),
        )
        for item in data.get("chunks", []):
            toks = list(item.get("tokens") or _tokens(item.get("text", "")))
            idx.chunks.append({
                "doc_id": item.get("doc_id", item["source"]),
                "source": item["source"],
                "text": item["text"],
                "tokens": toks,
                "metadata": dict(item.get("metadata") or {}),
            })
        return idx.build()


def save_index(index: RecallIndex, path: Path | str) -> Path:
    """Persist ``index`` to ``path`` as JSON."""
    return index.save_index(path)


def load_index(path: Path | str) -> RecallIndex:
    """Load a ``RecallIndex`` from JSON at ``path``."""
    return RecallIndex.load_index(path)


def _chunk_text(text: str, *, max_chars: int = 700) -> list[str]:
    chunks, current = [], []
    size = 0
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        if size + len(block) > max_chars and current:
            chunks.append("\n".join(current))
            current, size = [], 0
        current.append(block)
        size += len(block)
    if current:
        chunks.append("\n".join(current))
    return chunks


_INDEX_SUFFIXES = {".md", ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs",
                   ".java", ".rb", ".php", ".c", ".h", ".cpp", ".cs", ".rt",
                   ".toml", ".txt"}


def _repo_files(repo: Path) -> list[Path]:
    """Tracked files via git when available, so Recall works on any repo."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "ls-files"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
        files = [repo / line for line in out.splitlines() if line.strip()]
        files = [f for f in files if f.suffix in _INDEX_SUFFIXES and f.is_file()
                 and f.name not in {"bench.py", "BENCH.md"}]
        if files:
            return files[:2000]
    except (OSError, subprocess.SubprocessError):
        pass
    files = []
    for path in sorted(repo.rglob("*")):
        if any(part in {".git", ".factory", "node_modules", "__pycache__"}
               for part in path.parts):
            continue
        if (path.is_file() and path.suffix in _INDEX_SUFFIXES
                and path.name not in {"bench.py", "BENCH.md"}):
            files.append(path)
    return files[:2000]


def index_repo(repo: Path) -> RecallIndex:
    repo = Path(repo).resolve()
    index = RecallIndex()
    for path in _repo_files(repo):
        index.add(str(path.relative_to(repo)),
                  path.read_text(encoding="utf-8", errors="ignore"))
    lessons_md = repo / ".factory" / "LESSONS.md"
    if lessons_md.is_file():
        index.add(".factory/LESSONS.md",
                  lessons_md.read_text(encoding="utf-8", errors="ignore"))
    lessons_path = repo / ".factory" / "memory.jsonl"
    if lessons_path.is_file():
        for line in lessons_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                lesson = json.loads(line)
                index.add(".factory/memory.jsonl", str(lesson.get("lesson", "")))
    return index.build()


def _canonical_json_bytes(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def build_recall_receipt(bench_dict: dict[str, Any], signing_key: str = "") -> dict[str, Any]:
    """Seal a Recall benchmark result in a canonical SHA-256 (+ optional HMAC-SHA256) receipt."""
    payload: dict[str, Any] = {
        "schema_version": RECALL_SCHEMA_VERSION,
        "tool": RECALL_TOOL_NAME,
        "corpus_chunks": int(bench_dict.get("corpus_chunks", 0)),
        "queries": int(bench_dict.get("queries", 0)),
        "rounds_per_query": int(bench_dict.get("rounds_per_query", 0)),
        "hit_count": int(bench_dict.get("hit_count", 0)),
        "median_latency_ms": float(bench_dict.get("median_latency_ms", 0.0)),
        "p95_latency_ms": float(bench_dict.get("p95_latency_ms", 0.0)),
        "budget_ms": float(bench_dict.get("budget_ms", 10.0)),
        "verdict": str(bench_dict.get("verdict", "rejected")),
        "created_at": str(
            bench_dict.get(
                "created_at",
                datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            )
        ),
    }
    canonical = _canonical_json_bytes(payload)
    receipt = dict(payload)
    receipt["payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    if signing_key:
        receipt["signature_hmac_sha256"] = hmac.new(
            signing_key.encode("utf-8"), canonical, hashlib.sha256
        ).hexdigest()
    else:
        receipt["signature_hmac_sha256"] = ""
    return receipt


def verify_recall_receipt(receipt: dict[str, Any], signing_key: str = "") -> tuple[bool, list[str]]:
    """Verify a Rattle Recall receipt offline using constant-time SHA-256 / HMAC-SHA256."""
    if not isinstance(receipt, dict):
        return False, ["receipt must be a JSON object"]
    errors: list[str] = []
    if receipt.get("tool") != RECALL_TOOL_NAME:
        errors.append(f"unexpected tool: {receipt.get('tool')!r}")
    if receipt.get("verdict") not in {"win", "rejected"}:
        errors.append(f"invalid verdict: {receipt.get('verdict')!r}")
    expected_sha = receipt.get("payload_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        errors.append("missing or invalid payload_sha256")
        return False, errors

    payload = {
        k: v
        for k, v in receipt.items()
        if k not in {"payload_sha256", "signature_hmac_sha256"}
    }
    canonical = _canonical_json_bytes(payload)
    actual_sha = hashlib.sha256(canonical).hexdigest()
    if not hmac.compare_digest(actual_sha, expected_sha):
        errors.append(f"payload_sha256 mismatch: expected {expected_sha}, computed {actual_sha}")

    if signing_key:
        sig = receipt.get("signature_hmac_sha256", "")
        if not isinstance(sig, str) or not sig:
            errors.append("missing signature_hmac_sha256 for provided signing_key")
        else:
            expected_sig = hmac.new(
                signing_key.encode("utf-8"), canonical, hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(sig, expected_sig):
                errors.append("signature_hmac_sha256 mismatch")

    # Enforce .rt contract invariant on win receipts
    if receipt.get("verdict") == "win":
        if int(receipt.get("corpus_chunks", 0)) <= 0:
            errors.append("win verdict requires corpus_chunks > 0")
        if int(receipt.get("hit_count", 0)) <= 0:
            errors.append("win verdict requires hit_count > 0")
        if float(receipt.get("median_latency_ms", 999.0)) >= float(receipt.get("budget_ms", 10.0)):
            errors.append("win verdict requires median_latency_ms < budget_ms")

    return len(errors) == 0, errors


def bench_recall(
    repo: Path,
    *,
    queries: list[str] | None = None,
    rounds: int = 25,
    signing_key: str = "",
) -> dict[str, Any]:
    index = index_repo(repo)
    probes = queries or [
        "how does the factory heal itself",
        "prove a speedup with identical output",
        "watertight 3d solid from a pipe line",
        "never weaken a contract clause",
        "semantic search inside the agent runtime",
    ]
    latencies: list[float] = []
    results: list[dict[str, Any]] = []
    hit_count = 0
    for probe in probes:
        runs = [index.query(probe, top_k=3) for _ in range(max(1, rounds))]
        latencies.extend(run["latency_ms"] for run in runs)
        top_hits = runs[0]["hits"][:1]
        hit_count += len(runs[0]["hits"])
        results.append({"query": probe, "top": top_hits})
    median_ms = round(statistics.median(latencies), 3) if latencies else 0.0
    p95_idx = max(0, int(len(latencies) * 0.95) - 1) if latencies else 0
    p95_ms = round(sorted(latencies)[p95_idx], 3) if latencies else 0.0
    corpus_chunks = len(index.chunks)
    is_win = corpus_chunks > 0 and hit_count > 0 and median_ms < 10.0
    report: dict[str, Any] = {
        "corpus_chunks": corpus_chunks,
        "queries": len(probes),
        "rounds_per_query": rounds,
        "hit_count": hit_count,
        "median_latency_ms": median_ms,
        "p95_latency_ms": p95_ms,
        "budget_ms": 10.0,
        "verdict": "win" if is_win else "rejected",
        "results": results,
    }
    report["receipt"] = build_recall_receipt(report, signing_key=signing_key)
    return report


def rattle_recall_contract_text() -> str:
    return """# Contract: rattle-recall semantic search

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
"""


def rattle_recall_source_text() -> str:
    return '''#![targets("x86_64-linux")]

// Rattle Recall verdict core, written in Rattle (.rt).
// Semantic search inside the agent runtime, latency measured not claimed.

#[total]
pub fn is_recall_win(median_latency_micros: u32, hit_count: u32) -> bool
    ensures fast {
        result ≡ true → median_latency_micros < 10000
    }
    ensures useful {
        result ≡ true → hit_count > 0
    }
{
    median_latency_micros < 10000 && hit_count > 0
}
'''


def scaffold_recall(repo: Path) -> list[Path]:
    root = Path(repo).resolve()
    files = {
        root / "contracts" / "rattle-recall.md": rattle_recall_contract_text(),
        root / "rattle-recall" / "src" / "lib.rt": rattle_recall_source_text(),
        root / "rattle-recall" / "README.md": (
            "# rattle-recall\n\nIn-process semantic search for the factory "
            "(`sf recall query|bench|demo|plan`), written around a Rattle contract. "
            "Independent implementation inspired by Moss; no hosted service, no API key.\n"
        ),
    }
    written = []
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8", errors="ignore") != text:
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def demo_recall(repo: Path) -> dict[str, Any]:
    bench = bench_recall(repo)
    return {
        "lane": "rattle-recall",
        "corpus_chunks": bench["corpus_chunks"],
        "median_latency_ms": bench["median_latency_ms"],
        "p95_latency_ms": bench["p95_latency_ms"],
        "budget_ms": bench["budget_ms"],
        "verdict": bench["verdict"],
        "examples": [
            {"query": r["query"],
             "top_source": r["top"][0]["source"] if r["top"] else None,
             "score": r["top"][0]["score"] if r["top"] else None}
            for r in bench["results"]
        ],
    }


_INDEX_CACHE: dict[str, tuple[float, RecallIndex]] = {}


def _corpus_signature(repo: Path) -> float:
    latest = 0.0
    for path in _repo_files(repo):
        latest = max(latest, path.stat().st_mtime)
    for extra in (repo / ".factory" / "LESSONS.md", repo / ".factory" / "memory.jsonl"):
        if extra.is_file():
            latest = max(latest, extra.stat().st_mtime)
    return latest


def cached_index(repo: Path) -> RecallIndex:
    """Index once per corpus version; every loop reuses it in-process."""
    repo = Path(repo).resolve()
    signature = _corpus_signature(repo)
    cached = _INDEX_CACHE.get(str(repo))
    if cached is None or cached[0] != signature:
        index = index_repo(repo)
        _INDEX_CACHE[str(repo)] = (signature, index)
        return index
    return cached[1]


def recall_context(
    repo: Path,
    query: str,
    *,
    top_k: int = 4,
    exclude_sources: set[str] | None = None,
    max_chars: int = 2400,
    attention_ledger: Any | None = None,
    current_turn: int | None = None,
    decay_threshold: float = 0.0,
    record_hits: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    """Formatted recalled-memory section for agent prompts.

    This is how Recall improves the factory itself: every coder, reviewer,
    and healing loop starts from the most relevant contracts, lessons, and
    docs instead of rediscovering them or loading the whole repo.
    """
    if decay_threshold < 0:
        raise ValueError("decay_threshold must be >= 0")
    try:
        index = cached_index(repo)
    except OSError:
        return "", []
    if not index.chunks or not query.strip():
        return "", []
    if attention_ledger is None:
        result = index.query(query, top_k=top_k + len(exclude_sources or ()))
    else:
        result = index.query(
            query,
            top_k=top_k + len(exclude_sources or ()),
            attention_ledger=attention_ledger,
            current_turn=current_turn,
            decay_threshold=decay_threshold,
            record_hits=False,
        )
    hits = [h for h in result["hits"]
            if h["source"] not in (exclude_sources or set())][:top_k]
    if not hits:
        return "", []
    lines = ["## Recalled Factory Memory (semantic search, "
             f"{result['latency_ms']}ms over {result['corpus_chunks']} chunks)"]
    size = len(lines[0])
    kept = []
    for hit in hits:
        block = f"- [{hit['source']}] {hit['snippet']}"
        if size + len(block) > max_chars and kept:
            break
        lines.append(block)
        size += len(block)
        kept.append(hit)
    if record_hits and attention_ledger is not None and kept:
        touched: set[str] = set()
        for hit in kept:
            src = hit["source"]
            if src not in touched:
                touched.add(src)
                attention_ledger.touch(src, turn=current_turn)
    return "\n".join(lines), kept


# ---------------------------------------------------------------------------
# Fine lanes A: namespaces / multi-index (R9) + loopback HTTP server (R10)
# ---------------------------------------------------------------------------

class RecallNamespaces:
    """Named collection of independent ``RecallIndex`` instances.

    Each namespace keeps its own corpus/IDF; ``query_all`` merges hits across
    namespaces (tagged with ``namespace``) sorted by score.
    """

    def __init__(self) -> None:
        self._indexes: dict[str, RecallIndex] = {}

    def create(self, name: str, **index_kwargs: Any) -> RecallIndex:
        if not name or not str(name).strip():
            raise ValueError("namespace name must be non-empty")
        if name not in self._indexes:
            self._indexes[name] = RecallIndex(**index_kwargs)
        return self._indexes[name]

    def get(self, name: str) -> RecallIndex:
        if name not in self._indexes:
            raise KeyError(f"unknown recall namespace: {name!r}")
        return self._indexes[name]

    def delete(self, name: str) -> bool:
        return self._indexes.pop(name, None) is not None

    def names(self) -> list[str]:
        return sorted(self._indexes)

    def upsert(self, namespace: str, doc_id: str, source: str, text: str,
               metadata: dict[str, Any] | None = None) -> int:
        return self.create(namespace).upsert_doc(doc_id, source, text, metadata=metadata)

    def query(self, namespace: str, text: str, **kwargs: Any) -> dict[str, Any]:
        result = self.get(namespace).query(text, **kwargs)
        result["namespace"] = namespace
        return result

    def query_all(self, text: str, *, top_k: int = 5, **kwargs: Any) -> dict[str, Any]:
        hits: list[dict[str, Any]] = []
        chunks = 0
        for name in self.names():
            result = self._indexes[name].query(text, top_k=top_k, **kwargs)
            chunks += int(result.get("corpus_chunks", 0))
            hits.extend({**hit, "namespace": name} for hit in result.get("hits", []))
        hits.sort(key=lambda h: (-float(h.get("score", 0.0)), h["namespace"], h.get("source", "")))
        return {"query": text, "hits": hits[:top_k], "corpus_chunks": chunks,
                "namespaces": self.names()}

    def save_all(self, path: Path | str) -> Path:
        out = Path(path); out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": RECALL_SCHEMA_VERSION, "namespaces": {}}
        for name, index in sorted(self._indexes.items()):
            payload["namespaces"][name] = {
                "k1": index.k1, "b": index.b, "alpha": index.alpha,
                "chunks": [{"doc_id": c.get("doc_id", c["source"]), "source": c["source"],
                            "text": c["text"], "tokens": c["tokens"],
                            "metadata": c.get("metadata") or {}} for c in index.chunks],
            }
        out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_all(cls, path: Path | str) -> "RecallNamespaces":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        manager = cls()
        for name, spec in (data.get("namespaces") or {}).items():
            index = manager.create(name, k1=float(spec.get("k1", 1.5)),
                                   b=float(spec.get("b", 0.75)),
                                   alpha=float(spec.get("alpha", 0.5)))
            for item in spec.get("chunks", []):
                index.chunks.append({
                    "doc_id": item.get("doc_id", item["source"]), "source": item["source"],
                    "text": item["text"],
                    "tokens": list(item.get("tokens") or _tokens(item.get("text", ""))),
                    "metadata": dict(item.get("metadata") or {}),
                })
            index.build()
        return manager


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def make_recall_http_server(
    store: "RecallIndex | RecallNamespaces",
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    default_namespace: str = "default",
):
    """Loopback-only stdlib HTTP search server (optional, never auto-started).

    Endpoints: ``GET /health``, ``GET /namespaces``,
    ``POST /query`` and ``POST /v1/search`` with
    ``{query, namespace?, top_k?, filters?, min_score?}``,
    ``POST /upsert`` with ``{namespace?, doc_id, source, text, metadata?}``.
    Refuses non-loopback binds. Returns a ``ThreadingHTTPServer`` the caller
    runs (``serve_forever`` in a thread) and shuts down; port 0 = ephemeral.
    """
    import http.server

    if host not in _LOOPBACK_HOSTS:
        raise ValueError(f"recall HTTP server is loopback-only, refused host {host!r}")
    manager = store if isinstance(store, RecallNamespaces) else None
    if manager is None:
        manager = RecallNamespaces()
        manager._indexes[default_namespace] = store  # same process, shared index

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # keep test/CLI output clean
            pass

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 1_000_000:
                raise ValueError("request body must be 1..1000000 bytes")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("request body must be a JSON object")
            return data

        def do_GET(self) -> None:  # noqa: N802 (stdlib handler name)
            if self.path in ("/health", "/"):
                self._send(200, {"ok": True, "tool": RECALL_TOOL_NAME,
                                 "namespaces": manager.names()})
            elif self.path == "/namespaces":
                self._send(200, {"namespaces": manager.names()})
            else:
                self._send(404, {"error": f"unknown path {self.path}"})

        def do_POST(self) -> None:  # noqa: N802
            try:
                data = self._body()
                namespace = str(data.get("namespace") or default_namespace)
                if self.path in ("/query", "/v1/search"):
                    query_text = str(data.get("query") or data.get("text") or "")
                    if not query_text.strip():
                        raise ValueError("query must be non-empty")
                    if namespace == "*":
                        result = manager.query_all(
                            query_text, top_k=int(data.get("top_k", 5)),
                            filters=data.get("filters"),
                            min_score=float(data.get("min_score", 0.0)))
                    else:
                        result = manager.query(
                            namespace, query_text, top_k=int(data.get("top_k", 5)),
                            filters=data.get("filters"),
                            min_score=float(data.get("min_score", 0.0)))
                    self._send(200, result)
                elif self.path == "/upsert":
                    added = manager.upsert(
                        namespace, str(data["doc_id"]), str(data.get("source") or data["doc_id"]),
                        str(data["text"]), metadata=data.get("metadata"))
                    self._send(200, {"namespace": namespace, "chunks_added": added})
                else:
                    self._send(404, {"error": f"unknown path {self.path}"})
            except KeyError as exc:
                self._send(404, {"error": str(exc)})
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                self._send(400, {"error": str(exc)})

    return http.server.ThreadingHTTPServer((host, port), _Handler)

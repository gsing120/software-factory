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

import json
import math
import subprocess
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


def _features(tokens: list[str]) -> Counter:
    feats: Counter = Counter()
    for token in tokens:
        feats[token] += 2.0
        padded = f"#{token}#"
        for i in range(len(padded) - 2):
            feats["~" + padded[i:i + 3]] += 0.5
    return feats


class RecallIndex:
    """In-process hybrid semantic index over text chunks."""

    def __init__(self) -> None:
        self.chunks: list[dict[str, Any]] = []
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._postings: dict[str, list[int]] = defaultdict(list)
        self._token_sets: list[frozenset[str]] = []
        self._source_multipliers: list[float] = []

    def add(self, source: str, text: str) -> None:
        for chunk in _chunk_text(text):
            tokens = _tokens(chunk)
            if len(tokens) < 3:
                continue
            self.chunks.append({"source": source, "text": chunk, "tokens": tokens})

    def build(self) -> "RecallIndex":
        df: Counter = Counter()
        raw_vectors = []
        for chunk in self.chunks:
            feats = _features(chunk["tokens"])
            raw_vectors.append(feats)
            for feat in feats:
                df[feat] += 1
        total = max(len(self.chunks), 1)
        self._idf = {f: math.log(1 + total / (1 + count)) for f, count in df.items()}
        self._vectors = []
        self._postings = defaultdict(list)
        self._token_sets = []
        self._source_multipliers = []
        for idx, feats in enumerate(raw_vectors):
            vector = {f: (1 + math.log(c)) * self._idf.get(f, 0.0) for f, c in feats.items()}
            norm = math.sqrt(sum(v * v for v in vector.values())) or 1.0
            self._vectors.append({f: v / norm for f, v in vector.items()})
            self._token_sets.append(frozenset(self.chunks[idx]["tokens"]))
            source = self.chunks[idx]["source"]
            if source.startswith("contracts/") or source.startswith("docs/"):
                self._source_multipliers.append(1.25)
            elif source.startswith("tests/") or "/test_" in source:
                self._source_multipliers.append(0.55)
            else:
                self._source_multipliers.append(1.0)
            for feat in feats:
                self._postings[feat].append(idx)
        return self

    def query(
        self,
        text: str,
        *,
        top_k: int = 5,
        attention_ledger: Any | None = None,
        current_turn: int | None = None,
        decay_threshold: float = 0.0,
        record_hits: bool = False,
    ) -> dict[str, Any]:
        if decay_threshold < 0:
            raise ValueError("decay_threshold must be >= 0")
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
        qfeats = _features(expanded)
        idf = self._idf
        qvector = {f: (1 + math.log(c)) * idf.get(f, 0.5) for f, c in qfeats.items()}
        qnorm = math.sqrt(sum(v * v for v in qvector.values())) or 1.0
        q_items = [(f, v / qnorm) for f, v in qvector.items()]
        postings = self._postings
        candidates: set[int] = set()
        for token in set(expanded):
            hits_for_token = postings.get(token)
            if hits_for_token:
                candidates.update(hits_for_token)
        if not candidates:
            for feat in qfeats:
                hits_for_feat = postings.get(feat)
                if hits_for_feat:
                    candidates.update(hits_for_feat)
        vectors = self._vectors
        token_sets = self._token_sets
        multipliers = self._source_multipliers
        exact_weight = 0.35 / max(len(query_tokens), 1)
        if attention_ledger is None:
            scored = []
            for idx in candidates:
                vector = vectors[idx]
                v_get = vector.get
                cosine = 0.0
                for feat, weight in q_items:
                    val = v_get(feat)
                    if val is not None:
                        cosine += weight * val
                tset = token_sets[idx]
                exact_hits = 0
                for t in query_tokens:
                    if t in tset:
                        exact_hits += 1
                score = (cosine + exact_weight * exact_hits) * multipliers[idx]
                if score > 0:
                    scored.append((score, idx))
            scored.sort(key=lambda item: (-item[0], item[1]))
            hits = [
                {
                    "score": round(score, 4),
                    "source": self.chunks[idx]["source"],
                    "snippet": " ".join(self.chunks[idx]["text"].split())[:220],
                }
                for score, idx in scored[:top_k]
            ]
            return {
                "query": text,
                "hits": hits,
                "latency_ms": round((time.perf_counter() - start) * 1000, 3),
                "corpus_chunks": len(self.chunks),
            }

        chunks = self.chunks
        source_cache: dict[str, tuple[float, bool]] = {}
        dropped_stale = 0
        decayed_scored: list[tuple[float, int, float]] = []
        for idx in candidates:
            source = chunks[idx]["source"]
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
            vector = vectors[idx]
            v_get = vector.get
            cosine = 0.0
            for feat, weight in q_items:
                val = v_get(feat)
                if val is not None:
                    cosine += weight * val
            tset = token_sets[idx]
            exact_hits = 0
            for t in query_tokens:
                if t in tset:
                    exact_hits += 1
            relevance = (cosine + exact_weight * exact_hits) * multipliers[idx]
            if relevance > 0:
                score = relevance * (0.5 + attn_score)
                decayed_scored.append((score, idx, attn_score))
        decayed_scored.sort(key=lambda item: (-item[0], item[1]))
        hits = [
            {
                "score": round(score, 4),
                "source": chunks[idx]["source"],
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


def bench_recall(repo: Path, *, queries: list[str] | None = None, rounds: int = 25) -> dict[str, Any]:
    index = index_repo(repo)
    probes = queries or [
        "how does the factory heal itself",
        "prove a speedup with identical output",
        "watertight 3d solid from a pipe line",
        "never weaken a contract clause",
        "semantic search inside the agent runtime",
    ]
    latencies, results = [], []
    for probe in probes:
        runs = [index.query(probe, top_k=3) for _ in range(rounds)]
        latencies.extend(run["latency_ms"] for run in runs)
        results.append({"query": probe, "top": runs[0]["hits"][:1]})
    median_ms = round(statistics.median(latencies), 3)
    return {
        "corpus_chunks": len(index.chunks),
        "queries": len(probes),
        "rounds_per_query": rounds,
        "median_latency_ms": median_ms,
        "p95_latency_ms": round(sorted(latencies)[int(len(latencies) * 0.95) - 1], 3),
        "budget_ms": 10.0,
        "verdict": "win" if median_ms < 10.0 else "rejected",
        "results": results,
    }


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

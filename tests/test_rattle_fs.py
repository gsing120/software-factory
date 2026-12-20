from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path

from software_factory.rattle_fs import (
    ChunkStore,
    ConflictError,
    LeaseError,
    MergeConflictError,
    Mount,
    RattleFS,
    bench_sync,
    build_fs_receipt,
    checkout_worker,
    demo_fs,
    fs_is_win,
    merge_text,
    normalize_path,
    verify_fs_receipt,
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class ChunkStoreTests(unittest.TestCase):
    def test_dedupe_accounting(self) -> None:
        store = ChunkStore()
        digest_a, new_a = store.put(b"x" * 100)
        digest_b, new_b = store.put(b"x" * 100)
        self.assertEqual(digest_a, digest_b)
        self.assertTrue(new_a)
        self.assertFalse(new_b)
        stats = store.stats()
        self.assertEqual(stats["chunks"], 1)
        self.assertEqual(stats["dedupe_hits"], 1)
        self.assertEqual(stats["bytes_offered"], 200)
        self.assertEqual(stats["bytes_stored_new"], 100)
        self.assertEqual(stats["dedupe_ratio"], 0.5)
        self.assertEqual(store.get(digest_a), b"x" * 100)

    def test_disk_backed_roundtrip_and_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ChunkStore(Path(tmp) / "chunks")
            digest, _ = store.put(b"persistent bytes")
            reopened = ChunkStore(Path(tmp) / "chunks")
            self.assertTrue(reopened.has(digest))
            self.assertEqual(reopened.get(digest), b"persistent bytes")
            (Path(tmp) / "chunks" / digest).write_bytes(b"tampered!")
            cold = ChunkStore(Path(tmp) / "chunks")
            with self.assertRaises(Exception):
                cold.get(digest)


class VersioningTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fs = RattleFS(chunk_size=16)

    def test_write_read_history_rollback(self) -> None:
        v1 = self.fs.write("workspace/a.txt", "hello world, version one", author="neon")
        v2 = self.fs.write("workspace/a.txt", "hello world, version two!", author="helium")
        self.assertEqual((v1.version, v2.version, v2.parent_version), (1, 2, 1))
        self.assertEqual(self.fs.read_text("workspace/a.txt"), "hello world, version two!")
        self.assertEqual(self.fs.read_text("workspace/a.txt", version=1),
                         "hello world, version one")
        history = self.fs.history("workspace/a.txt")
        self.assertEqual([h["author"] for h in history], ["neon", "helium"])
        v3 = self.fs.rollback("workspace/a.txt", 1, author="neon")
        self.assertEqual(v3.version, 3)
        self.assertEqual(self.fs.read_text("workspace/a.txt"), "hello world, version one")
        self.assertEqual(len(self.fs.history("workspace/a.txt")), 3)

    def test_noop_write_and_delete_tombstone(self) -> None:
        self.fs.write("a.txt", "same")
        again = self.fs.write("a.txt", "same")
        self.assertEqual(again.version, 1)
        self.assertEqual(self.fs.current_seq, 1)
        self.fs.delete("a.txt")
        self.assertFalse(self.fs.exists("a.txt"))
        with self.assertRaises(FileNotFoundError):
            self.fs.read("a.txt")
        self.assertEqual(self.fs.read_text("a.txt", version=1), "same")
        self.assertEqual(self.fs.list_files(), [])

    def test_path_validation_default_deny(self) -> None:
        for bad in ("", "/etc/passwd", "../escape", "a/../../b", "a\\b", ".."):
            with self.assertRaises(ValueError, msg=bad):
                normalize_path(bad)
        self.assertEqual(normalize_path("./workspace//a.txt"), "workspace/a.txt")

    def test_dedupe_across_files_and_versions(self) -> None:
        block = b"A" * 16
        self.fs.write("one.bin", block * 4)
        self.fs.write("two.bin", block * 4)
        self.fs.write("one.bin", block * 3 + b"B" * 16)
        stats = self.fs.chunks.stats()
        self.assertEqual(stats["chunks"], 2)  # A-block and B-block only
        self.assertGreater(stats["dedupe_hits"], 0)

    def test_optimistic_concurrency_conflict(self) -> None:
        self.fs.write("doc.md", "v1")
        self.fs.write("doc.md", "v2 by neon", author="neon")
        with self.assertRaises(ConflictError) as ctx:
            self.fs.write("doc.md", "v2 by helium", author="helium", base_version=1)
        self.assertEqual(ctx.exception.current_version, 2)
        ok = self.fs.write("doc.md", "v3", base_version=2)
        self.assertEqual(ok.version, 3)


class MergeTests(unittest.TestCase):
    def test_merge_non_overlapping(self) -> None:
        merged, conflicts = merge_text(
            "one\ntwo\nthree\n", "ONE\ntwo\nthree\n", "one\ntwo\nTHREE\nfour\n"
        )
        self.assertEqual(conflicts, 0)
        self.assertEqual(merged, "ONE\ntwo\nTHREE\nfour\n")

    def test_merge_overlapping_conflicts(self) -> None:
        merged, conflicts = merge_text("one\ntwo\n", "one\nours\n", "one\ntheirs\n")
        self.assertEqual(conflicts, 1)
        self.assertIn("<<<<<<< ours", merged)
        self.assertIn(">>>>>>> theirs", merged)

    def test_merge_identical_and_one_sided(self) -> None:
        self.assertEqual(merge_text("a\n", "b\n", "b\n"), ("b\n", 0))
        self.assertEqual(merge_text("a\n", "a\n", "b\n"), ("b\n", 0))

    def test_merge_write_heals_divergence(self) -> None:
        fs = RattleFS(chunk_size=64)
        fs.write("plan.md", "alpha\nbeta\ngamma\n", author="neon")
        fs.write("plan.md", "ALPHA\nbeta\ngamma\n", author="neon")
        version = fs.merge_write("plan.md", 1, "alpha\nbeta\nGAMMA\n", author="helium")
        self.assertEqual(version.version, 3)
        self.assertEqual(fs.read_text("plan.md"), "ALPHA\nbeta\nGAMMA\n")

    def test_merge_write_conflict_raises_with_markers(self) -> None:
        fs = RattleFS(chunk_size=64)
        fs.write("plan.md", "alpha\nbeta\n")
        fs.write("plan.md", "alpha\nneon\n", author="neon")
        with self.assertRaises(MergeConflictError) as ctx:
            fs.merge_write("plan.md", 1, "alpha\nhelium\n", author="helium")
        self.assertEqual(ctx.exception.conflicts, 1)
        self.assertIn("<<<<<<<", ctx.exception.merged)


class FeedAndRangeTests(unittest.TestCase):
    def test_live_feed_prefix_and_poll_catchup(self) -> None:
        fs = RattleFS(chunk_size=64)
        seen: list[str] = []
        sub = fs.subscribe(lambda e: seen.append(f"{e.seq}:{e.kind}:{e.path}"),
                           prefix="workspace/")
        fs.write("workspace/a.txt", "a")
        fs.write("elsewhere/b.txt", "b")
        fs.delete("workspace/a.txt")
        self.assertEqual(seen, ["1:write:workspace/a.txt", "3:delete:workspace/a.txt"])
        self.assertTrue(fs.unsubscribe(sub))
        fs.write("workspace/c.txt", "c")
        self.assertEqual(len(seen), 2)
        catchup = fs.poll(since_seq=2)
        self.assertEqual([e["path"] for e in catchup],
                         ["workspace/a.txt", "workspace/c.txt"])

    def test_range_read_touches_only_needed_chunks(self) -> None:
        fs = RattleFS(chunk_size=100)
        data = bytes(range(256)) * 10  # 2560 bytes, 26 chunks
        fs.write("big.bin", data)
        probe = fs.read_range("big.bin", offset=1000, length=150)
        self.assertEqual(probe["data"], data[1000:1150])
        self.assertEqual(probe["chunks_touched"], 2)
        self.assertEqual(probe["chunks_total"], 26)
        self.assertEqual(probe["bytes_fetched"], 200)
        tail = fs.read_range("big.bin", offset=2550, length=500)
        self.assertEqual(tail["data"], data[2550:])
        with self.assertRaises(ValueError):
            fs.read_range("big.bin", offset=99999, length=1)

    def test_stream_yields_chunks(self) -> None:
        fs = RattleFS(chunk_size=10)
        fs.write("s.bin", b"0123456789" * 3)
        pieces = list(fs.stream("s.bin"))
        self.assertEqual([len(p) for p in pieces], [10, 10, 10])
        self.assertEqual(b"".join(pieces), b"0123456789" * 3)


class LeaseTests(unittest.TestCase):
    def test_exclusive_lease_blocks_and_expires(self) -> None:
        clock = FakeClock()
        fs = RattleFS(chunk_size=64, clock=clock)
        fs.write("workspace/doc.md", "v1", author="neon")
        lease = fs.acquire_lease("workspace/doc.md", "neon", ttl_seconds=30)
        with self.assertRaises(LeaseError):
            fs.write("workspace/doc.md", "clobber", author="helium")
        with self.assertRaises(LeaseError):
            fs.acquire_lease("workspace", "helium", ttl_seconds=30)
        fs.write("workspace/doc.md", "v2", author="neon")  # owner may write
        clock.advance(31)
        fs.write("workspace/doc.md", "v3 after expiry", author="helium")
        with self.assertRaises(LeaseError):
            fs.renew_lease(lease.lease_id)
        self.assertEqual(fs.reap_expired_leases(), 1)

    def test_shared_leases_coexist_and_release(self) -> None:
        fs = RattleFS()
        a = fs.acquire_lease("doc.md", "neon", mode="shared")
        b = fs.acquire_lease("doc.md", "helium", mode="shared")
        with self.assertRaises(LeaseError):
            fs.acquire_lease("doc.md", "carbon", mode="exclusive")
        self.assertTrue(fs.release_lease(a.lease_id))
        self.assertTrue(fs.release_lease(b.lease_id))
        fs.acquire_lease("doc.md", "carbon", mode="exclusive")
        self.assertEqual(len(fs.active_leases()), 1)


class SnapshotPersistenceTests(unittest.TestCase):
    def test_snapshot_restore_tree_hash(self) -> None:
        fs = RattleFS(chunk_size=64)
        fs.write("a.txt", "alpha")
        fs.write("dir/b.txt", "beta")
        snap = fs.snapshot("good")
        fs.write("a.txt", "changed")
        fs.write("c.txt", "extra")
        fs.delete("dir/b.txt")
        result = fs.restore("good", author="neon")
        self.assertTrue(result["matches_snapshot"])
        self.assertEqual(result["tree_sha256"], snap["tree_sha256"])
        self.assertEqual(fs.read_text("a.txt"), "alpha")
        self.assertEqual(fs.read_text("dir/b.txt"), "beta")
        self.assertFalse(fs.exists("c.txt"))
        self.assertGreater(len(fs.history("a.txt")), 2)  # history preserved

    def test_save_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs = RattleFS(chunk_size=32)
            fs.write("workspace/x.bin", b"x" * 200)
            fs.write("workspace/y.txt", "why")
            fs.snapshot("s1")
            saved = fs.save(Path(tmp) / "ws")
            loaded = RattleFS.load(Path(tmp) / "ws")
            self.assertEqual(loaded.tree_digest(), saved["tree_sha256"])
            self.assertEqual(loaded.read("workspace/x.bin"), b"x" * 200)
            self.assertEqual(len(loaded.history("workspace/x.bin")), 1)
            self.assertEqual(loaded.list_snapshots()[0]["name"], "s1")
            self.assertEqual(loaded.current_seq, fs.current_seq)


class MountWorkerTests(unittest.TestCase):
    def test_mount_pull_delta_and_push(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs = RattleFS(chunk_size=100)
            fs.write("workspace/a.bin", b"A" * 1000)
            fs.write("workspace/b.bin", b"B" * 1000)
            mount = Mount(fs, Path(tmp) / "mount", agent="laptop")
            first = mount.pull()
            self.assertEqual(first["bytes_transferred"], 200)  # dedupe: 2 unique chunks
            self.assertEqual(mount.local_tree_digest(), fs.tree_digest())
            second = mount.pull()
            self.assertEqual(second["bytes_transferred"], 0)
            # Small remote edit: one chunk changes.
            data = bytearray(fs.read("workspace/a.bin"))
            data[0:10] = b"Z" * 10
            fs.write("workspace/a.bin", bytes(data), author="cloud-agent")
            delta = mount.pull()
            self.assertEqual(delta["bytes_transferred"], 100)
            self.assertEqual(mount.local_tree_digest(), fs.tree_digest())
            # Local edit pushes back.
            (Path(tmp) / "mount" / "workspace" / "notes.txt").write_text(
                "from laptop", encoding="utf-8")
            pushed = mount.push()
            self.assertEqual(pushed["files_pushed"], ["workspace/notes.txt"])
            self.assertEqual(fs.read_text("workspace/notes.txt"), "from laptop")
            self.assertTrue(mount.sync()["converged"])

    def test_mount_push_merges_diverged_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fs = RattleFS(chunk_size=1024)
            fs.write("doc.md", "one\ntwo\nthree\n")
            mount = Mount(fs, Path(tmp) / "m", agent="laptop")
            mount.pull()
            fs.write("doc.md", "ONE\ntwo\nthree\n", author="cloud")
            (Path(tmp) / "m" / "doc.md").write_text("one\ntwo\nTHREE\n", encoding="utf-8")
            mount.push()
            self.assertEqual(fs.read_text("doc.md"), "ONE\ntwo\nTHREE\n")

    def test_ephemeral_worker_checkout_commit_discard(self) -> None:
        fs = RattleFS(chunk_size=1024)
        fs.write("workspace/task.md", "todo\n")
        with checkout_worker(fs, "worker-1", lease_paths=["workspace/task.md"]) as worker:
            self.assertTrue(worker.directory.exists())
            with self.assertRaises(LeaseError):
                fs.write("workspace/task.md", "clobber", author="other")
            target = worker.directory / "workspace" / "task.md"
            target.write_text("done\n", encoding="utf-8")
            result = worker.commit()
            self.assertEqual(result["files_pushed"], ["workspace/task.md"])
            checkout_dir = worker.directory
        self.assertFalse(checkout_dir.exists())
        self.assertEqual(fs.read_text("workspace/task.md"), "done\n")
        self.assertEqual(fs.active_leases(), [])


class ReceiptBenchTests(unittest.TestCase):
    def test_receipt_verify_and_tamper(self) -> None:
        receipt = build_fs_receipt({"tree": "abc"}, key="test-key")
        ok, errors = verify_fs_receipt(receipt, key="test-key")
        self.assertTrue(ok, errors)
        tampered = copy.deepcopy(receipt)
        tampered["payload"]["tree"] = "evil"
        ok, _ = verify_fs_receipt(tampered, key="test-key")
        self.assertFalse(ok)
        ok, _ = verify_fs_receipt(receipt, key="wrong-key")
        self.assertFalse(ok)

    def test_fs_is_win_mirror(self) -> None:
        self.assertTrue(fs_is_win(1000, 100, True, 1.0, True, True))
        self.assertFalse(fs_is_win(1000, 1000, True, 1.0, True, True))
        self.assertFalse(fs_is_win(1000, 100, False, 1.0, True, True))
        self.assertFalse(fs_is_win(1000, 100, True, 500.0, True, True))
        self.assertFalse(fs_is_win(1000, 100, True, 1.0, False, True))

    def test_bench_delta_beats_naive_identical_hash(self) -> None:
        result = bench_sync(files=8, file_bytes=128 * 1024, edited_files=2)
        self.assertEqual(result["verdict"], "win")
        self.assertTrue(result["hashes_identical"])
        self.assertLess(result["delta_bytes_transferred"],
                        result["naive_bytes_transferred"] // 4)
        self.assertLess(result["propagation_ms_max"], 500.0)
        self.assertEqual(result["range_read"]["chunks_touched"], 1)
        self.assertTrue(result["receipt_verified"])
        self.assertTrue(result["tamper_detected"])
        # Independent recomputation of the workspace digest shape.
        self.assertEqual(len(result["tree_sha256_workspace"]), 64)
        int(result["tree_sha256_workspace"], 16)

    def test_demo_and_inventory(self) -> None:
        demo = demo_fs()
        self.assertEqual(demo["bench_verdict"], "win")
        self.assertIn("step three", demo["plan_final"])
        self.assertIn("step four", demo["plan_final"])
        self.assertGreater(demo["feed_events"], 0)
        ok, errors = verify_fs_receipt(demo["receipt"])
        self.assertTrue(ok, errors)
        inventory = RattleFS().completeness_inventory()
        self.assertTrue(all(v for k, v in inventory.items() if k != "not_claimed"))
        self.assertTrue(inventory["not_claimed"])

    def test_gc_removes_unreferenced_only(self) -> None:
        fs = RattleFS(chunk_size=16)
        fs.write("keep.bin", b"K" * 16)
        orphan, _ = fs.chunks.put(b"orphan-chunk-123")
        result = fs.gc()
        self.assertEqual(result["chunks_removed"], 1)
        self.assertFalse(fs.chunks.has(orphan))
        self.assertEqual(fs.read("keep.bin"), b"K" * 16)
        self.assertEqual(hashlib.sha256(b"K" * 16).hexdigest(),
                         fs.stat("keep.bin")["chunks"][0])


if __name__ == "__main__":
    unittest.main()

"""Templates for ``oneshot``: which steps solve and prove a known kind of problem.

Every tool template ships three separate proofs: the tool's own unit tests, a
fixed example with a hand-written expected output, and an oracle that solves the
same problem a different, slower way on random data.
"""

from __future__ import annotations

import ast
import csv
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Sequence

from .oneshot import DEFAULT_ENV_ALLOW, TRACKED, Plan, PlanError, Step

__all__ = ["TEMPLATES", "import_closure", "plan_for", "select_tests", "split_test_module"]

MAX_AUTO_TESTS = 12
MAX_AUTO_SCANS = 4
_TIMED_TEST = re.compile(r"speedup|perf_counter|monotonic\(|latency|elapsed|_ms\b")
_NO_BYTECODE = {"PYTHONDONTWRITEBYTECODE": "1"}
_FACTORY_ENV = {"PYTHONPATH": "{factory}", **_NO_BYTECODE}
_FACTORY_CODE = "factory:software_factory/**/*.py"

# ---------------------------------------------------------------------------
# csv-dedupe
# ---------------------------------------------------------------------------

_CSV_TOOL = '''\
"""Remove duplicate rows from a CSV file. The input file is never changed."""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from typing import Iterable, Iterator, Sequence


class CsvError(ValueError):
    """The input cannot be deduplicated as asked."""


def dedupe(
    rows: Iterable[Sequence[str]], key: Sequence[str] = (), *, keep: str = "first",
    ignore_case: bool = False, trim: bool = False,
) -> Iterator[list[str]]:
    """Yield the header, then one row per distinct key, in input order."""
    source = enumerate(rows, start=1)
    header: list[str] = next((list(row) for _, row in source if row), [])
    if not header:
        raise CsvError("the file is empty")
    missing = [name for name in key if name not in header]
    if missing:
        raise CsvError(f"no such column: {', '.join(missing)} (columns are {', '.join(header)})")
    columns = [header.index(name) for name in key] or list(range(len(header)))

    def identity(row: Sequence[str]) -> tuple[str, ...]:
        cells = [row[i] for i in columns]
        if trim:
            cells = [cell.strip() for cell in cells]
        if ignore_case:
            cells = [cell.casefold() for cell in cells]
        return tuple(cells)

    def checked() -> Iterator[list[str]]:
        for number, row in source:
            if not row:
                continue
            if len(row) != len(header):
                raise CsvError(f"record {number} has {len(row)} fields, the header has {len(header)}")
            yield list(row)

    yield header
    if keep == "first":
        seen: set[tuple[str, ...]] = set()
        for row in checked():
            mark = identity(row)
            if mark not in seen:
                seen.add(mark)
                yield row
        return
    latest: dict[tuple[str, ...], list[str]] = {}
    for row in checked():
        mark = identity(row)
        latest.pop(mark, None)
        latest[mark] = row
    yield from latest.values()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV file, or - for standard input")
    parser.add_argument("-o", "--output", default="-", help="output file (default: standard output)")
    parser.add_argument("--key", default="", help="comma-separated columns that identify a row (default: all)")
    parser.add_argument("--keep", choices=("first", "last"), default="first")
    parser.add_argument("--ignore-case", action="store_true")
    parser.add_argument("--trim", action="store_true", help="ignore spaces around key values")
    parser.add_argument("--delimiter", default=",")
    parser.add_argument("--report", action="store_true", help="print row counts to standard error")
    args = parser.parse_args(argv)
    if len(args.delimiter) != 1:
        parser.error("--delimiter must be one character")

    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    counts = {"in": 0, "out": 0}
    temporary = ""
    try:
        source = (
            open(sys.stdin.fileno(), encoding="utf-8-sig", newline="", closefd=False) if args.input == "-"
            else open(args.input, encoding="utf-8-sig", newline="")
        )
        with source:
            if args.output == "-":
                target = open(sys.stdout.fileno(), "w", encoding="utf-8", newline="", closefd=False)
            else:
                folder = os.path.dirname(os.path.abspath(args.output))
                handle, temporary = tempfile.mkstemp(dir=folder, prefix=".csv-dedupe-")
                target = open(handle, "w", encoding="utf-8", newline="")

            def counted() -> Iterator[list[str]]:
                for row in csv.reader(source, delimiter=args.delimiter, strict=True):
                    counts["in"] += bool(row)
                    yield row

            with target:
                writer = csv.writer(target, delimiter=args.delimiter, lineterminator="\\n")
                key = [name for name in args.key.split(",") if name]
                for row in dedupe(counted(), key, keep=args.keep, ignore_case=args.ignore_case, trim=args.trim):
                    writer.writerow(row)
                    counts["out"] += 1
        if temporary:
            os.replace(temporary, args.output)
            temporary = ""
    except (CsvError, csv.Error, OSError, UnicodeDecodeError) as exc:
        print(f"csv_dedupe: {exc}", file=sys.stderr)
        return 2
    finally:
        if temporary:
            os.unlink(temporary)
    if args.report:
        kept, read = counts["out"] - 1, counts["in"] - 1
        print(f"rows read {read}, kept {kept}, duplicates removed {read - kept}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

_CSV_TESTS = '''\
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csv_dedupe import CsvError, dedupe

HEADER = ["id", "name"]


def run(*args, stdin=b""):
    return subprocess.run([sys.executable, str(ROOT / "csv_dedupe.py"), *args], input=stdin, capture_output=True)


class DedupeTests(unittest.TestCase):
    def rows(self, body, *args, **options):
        return list(dedupe([HEADER, *body], *args, **options))[1:]

    def test_whole_row_duplicates_go_and_order_stays(self):
        self.assertEqual(self.rows([["2", "b"], ["1", "a"], ["2", "b"]]), [["2", "b"], ["1", "a"]])

    def test_same_key_different_row_is_a_duplicate_only_by_key(self):
        body = [["1", "a"], ["1", "b"]]
        self.assertEqual(self.rows(body), body)
        self.assertEqual(self.rows(body, ["id"]), [["1", "a"]])

    def test_keep_last_keeps_the_last_row_and_its_position(self):
        body = [["1", "old"], ["2", "x"], ["1", "new"]]
        self.assertEqual(self.rows(body, ["id"], keep="last"), [["2", "x"], ["1", "new"]])

    def test_case_and_spaces_only_ignored_when_asked(self):
        body = [["1", "Ann"], ["1", " ann "]]
        self.assertEqual(len(self.rows(body)), 2)
        self.assertEqual(self.rows(body, ignore_case=True, trim=True), [["1", "Ann"]])

    def test_cells_do_not_run_together(self):
        self.assertEqual(len(self.rows([["ab", "c"], ["a", "bc"]])), 2)

    def test_unknown_column_and_empty_input_are_errors(self):
        with self.assertRaises(CsvError):
            self.rows([], ["nope"])
        with self.assertRaises(CsvError):
            list(dedupe([]))

    def test_short_row_is_an_error_not_a_guess(self):
        with self.assertRaisesRegex(CsvError, "record 2 has 1 fields"):
            self.rows([["1"]])


class CommandTests(unittest.TestCase):
    def test_quotes_commas_and_newlines_survive(self):
        data = b'id,note\\n1,"a, ""b""\\nc"\\n1,"a, ""b""\\nc"\\n'
        done = run("-", "--report", stdin=data)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout, b'id,note\\n1,"a, ""b""\\nc"\\n')
        self.assertIn(b"read 2, kept 1, duplicates removed 1", done.stderr)

    def test_byte_order_mark_does_not_hide_the_first_column(self):
        done = run("-", "--key", "id", stdin=b"\\xef\\xbb\\xbfid,name\\n1,a\\n1,b\\n")
        self.assertEqual(done.stdout, b"id,name\\n1,a\\n")

    def test_blank_lines_are_skipped(self):
        self.assertEqual(run("-", stdin=b"\\nid,name\\n\\n1,a\\n\\n").stdout, b"id,name\\n1,a\\n")

    def test_broken_quoting_is_an_error_not_a_guess(self):
        for data in (b'id\\n"open\\n', b'id\\n"a"b\\n'):
            self.assertEqual(run("-", stdin=data).returncode, 2, data)

    def test_output_file_is_written_and_input_is_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp, "in.csv"), Path(tmp, "out.csv")
            source.write_bytes(b"id\\n1\\n1\\n")
            self.assertEqual(run(str(source), "-o", str(target)).returncode, 0)
            self.assertEqual(target.read_bytes(), b"id\\n1\\n")
            self.assertEqual(source.read_bytes(), b"id\\n1\\n1\\n")

    def test_failure_leaves_the_old_output_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp, "in.csv"), Path(tmp, "out.csv")
            source.write_bytes(b"id,name\\n1\\n")
            target.write_bytes(b"keep me")
            self.assertEqual(run(str(source), "-o", str(target)).returncode, 2)
            self.assertEqual(target.read_bytes(), b"keep me")
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["in.csv", "out.csv"])

    def test_missing_file_is_a_clean_error(self):
        done = run("does-not-exist.csv")
        self.assertEqual(done.returncode, 2)
        self.assertNotIn(b"Traceback", done.stderr)


if __name__ == "__main__":
    unittest.main()
'''

_CSV_ORACLE = '''\
"""Compare csv_dedupe.py with a slow list-scan solution on random CSV files."""

import csv
import io
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csv_dedupe import dedupe

CELLS = ["", "a", "A", " a", "a ", "b", "a,b", 'say "hi"', "two\\nlines", "two\\nlinks", "caf\\u00e9", "cafe",
         "stra\\u00dfe", "STRASSE", "0", "00"]


def slow(rows, columns, keep, fold, trim):
    def same(left, right):
        for i in columns:
            x, y = left[i], right[i]
            if trim:
                x, y = x.strip(), y.strip()
            if fold:
                x, y = x.casefold(), y.casefold()
            if x != y:
                return False
        return True

    body = rows[1:] if keep == "first" else rows[:0:-1]
    kept = []
    for row in body:
        if not any(same(row, other) for other in kept):
            kept.append(row)
    return [rows[0], *(kept if keep == "first" else kept[::-1])]


def main():
    rng = random.Random(20261222)
    cases = 0
    for _ in range(400):
        width = rng.randint(1, 4)
        header = [f"c{i}" for i in range(width)]
        rows = [header] + [[rng.choice(CELLS) for _ in header] for _ in range(rng.randint(0, 40))]
        rows = [rows[0]] + [r for r in rows[1:] if r != [""]]
        columns = sorted(rng.sample(range(width), rng.randint(1, width)))
        keep, fold, trim = rng.choice(["first", "last"]), rng.random() < 0.5, rng.random() < 0.5
        want = slow(rows, columns, keep, fold, trim)
        got = list(dedupe(rows, [header[i] for i in columns], keep=keep, ignore_case=fold, trim=trim))
        if got != want:
            sys.exit(f"mismatch in case {cases}: {rows!r} columns={columns} keep={keep}")
        if list(dedupe(got, [header[i] for i in columns], keep=keep, ignore_case=fold, trim=trim)) != got:
            sys.exit(f"second pass changed the result in case {cases}")
        cases += 1

    rows = [["id", "text"]] + [[str(rng.randrange(200)), rng.choice(CELLS)] for _ in range(800)]
    text = io.StringIO()
    csv.writer(text).writerows(rows)
    done = subprocess.run([sys.executable, str(ROOT / "csv_dedupe.py"), "-"], input=text.getvalue().encode("utf-8"),
                          capture_output=True, check=True)
    got = list(csv.reader(io.StringIO(done.stdout.decode("utf-8"), newline="")))
    if got != slow(rows, [0, 1], "first", False, False):
        sys.exit("mismatch on the 800 row file")
    print(f"oracle agrees on {cases} random files and one 800 row file")


if __name__ == "__main__":
    main()
'''

_CSV_VERIFY_OUTPUT = '''\
"""Prove a cleaned CSV against its source without using the tool."""

import csv
import sys


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return [row for row in csv.reader(handle, strict=True) if row]


def main():
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))
    source, cleaned, key = read(sys.argv[1]), read(sys.argv[2]), [k for k in sys.argv[3].split(",") if k]
    if source[0] != cleaned[0]:
        sys.exit("the header changed")
    columns = [source[0].index(k) for k in key] or list(range(len(source[0])))
    first = {}
    for row in source[1:]:
        first.setdefault(tuple(row[i] for i in columns), row)
    if cleaned[1:] != list(first.values()):
        sys.exit("the cleaned file is not exactly the first row of every key, in order")
    print(f"verified: {len(source) - 1} rows in, {len(cleaned) - 1} unique rows out")


if __name__ == "__main__":
    main()
'''

_CSV_SAMPLE = """\
email,name,note
ann@example.com,Ann,first
bob@example.com,Bob,"likes, commas"
 ANN@example.com ,Ann again,dropped
cat@example.com,Cat,"two
lines"
bob@example.com,Bob,dropped too
"""

_CSV_EXPECTED = """\
email,name,note
ann@example.com,Ann,first
bob@example.com,Bob,"likes, commas"
cat@example.com,Cat,"two
lines"
"""

# ---------------------------------------------------------------------------
# dupe-files
# ---------------------------------------------------------------------------

_FILES_TOOL = '''\
"""List files with identical content. Nothing is ever changed or deleted."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from typing import Iterator, Sequence


def _files(root: str) -> Iterator[str]:
    def fail(error: OSError) -> None:
        raise error

    for folder, folders, names in os.walk(root, onerror=fail):
        folders.sort()
        for name in names:
            path = os.path.join(folder, name)
            if os.path.isfile(path) and not os.path.islink(path):
                yield path


def _digest(path: str) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def find_duplicates(root: str, min_size: int = 1) -> list[dict]:
    """Groups of identical files, biggest waste first; hard links count once."""
    by_size: dict[int, dict[tuple[int, int], str]] = defaultdict(dict)
    for path in sorted(_files(root)):
        info = os.stat(path)
        if info.st_size >= min_size:
            by_size[info.st_size].setdefault((info.st_dev, info.st_ino), path)
    groups = []
    for size, unique in by_size.items():
        if len(unique) < 2:
            continue
        by_digest: dict[str, list[str]] = defaultdict(list)
        for path in unique.values():
            by_digest[_digest(path)].append(os.path.relpath(path, root))
        groups += [
            {"size": size, "wasted": size * (len(paths) - 1), "files": sorted(paths)}
            for paths in by_digest.values() if len(paths) > 1
        ]
    return sorted(groups, key=lambda g: (-g["wasted"], g["files"]))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--min-size", type=int, default=1, help="ignore files smaller than this many bytes")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    if not os.path.isdir(args.folder):
        print(f"dupe_files: {args.folder} is not a folder", file=sys.stderr)
        return 2
    try:
        groups = find_duplicates(args.folder, args.min_size)
    except OSError as exc:
        print(f"dupe_files: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(groups, indent=1))
        return 0
    for group in groups:
        print(f"{group['wasted']} bytes wasted by {len(group['files'])} copies")
        for name in group["files"]:
            print(f"  {name}")
    print(f"{len(groups)} groups, {sum(g['wasted'] for g in groups)} bytes wasted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''

_FILES_TESTS = '''\
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dupe_files import find_duplicates


class DupeFilesTests(unittest.TestCase):
    def setUp(self):
        holder = tempfile.TemporaryDirectory()
        self.addCleanup(holder.cleanup)
        self.root = Path(holder.name)

    def put(self, name, data):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def names(self, **options):
        return [group["files"] for group in find_duplicates(str(self.root), **options)]

    def test_identical_files_are_grouped_across_folders(self):
        self.put("a.txt", b"same")
        self.put("deep/er/b.txt", b"same")
        self.assertEqual(self.names(), [["a.txt", os.path.join("deep", "er", "b.txt")]])

    def test_same_size_different_content_is_not_a_duplicate(self):
        self.put("a", b"abcd")
        self.put("b", b"abce")
        self.assertEqual(self.names(), [])

    def test_biggest_waste_comes_first(self):
        for name in "ab":
            self.put(name, b"x")
        for name in "cd":
            self.put(name, b"y" * 100)
        self.assertEqual(self.names(), [["c", "d"], ["a", "b"]])

    def test_links_are_not_copies(self):
        self.put("a", b"same")
        os.link(self.root / "a", self.root / "hard")
        os.symlink(self.root / "a", self.root / "soft")
        self.assertEqual(self.names(), [])

    def test_a_link_to_a_file_outside_is_not_a_copy(self):
        with tempfile.TemporaryDirectory() as other:
            Path(other, "a").write_bytes(b"same")
            self.put("a", b"same")
            os.symlink(Path(other, "a"), self.root / "soft")
            self.assertEqual(self.names(), [])

    def test_empty_files_are_ignored_unless_asked_for(self):
        self.put("a", b"")
        self.put("b", b"")
        self.assertEqual(self.names(), [])
        self.assertEqual(self.names(min_size=0), [["a", "b"]])

    def test_nothing_is_changed_and_a_bad_folder_is_a_clean_error(self):
        self.put("a", b"same")
        self.put("b", b"same")
        tool = [sys.executable, str(ROOT / "dupe_files.py")]
        self.assertEqual(subprocess.run([*tool, str(self.root)], capture_output=True).returncode, 0)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["a", "b"])
        bad = subprocess.run([*tool, str(self.root / "nope")], capture_output=True)
        self.assertEqual(bad.returncode, 2)
        self.assertNotIn(b"Traceback", bad.stderr)


if __name__ == "__main__":
    unittest.main()
'''

_FILES_ORACLE = '''\
"""Compare dupe_files.py with byte-by-byte comparison of every pair."""

import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dupe_files import find_duplicates


def main():
    rng = random.Random(20261222)
    trees = 40
    for case in range(trees):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for number in range(rng.randint(0, 25)):
                path = root / rng.choice(["", "x", "x/y", "z"]) / f"f{number}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bytes(rng.choice(b"ab") for _ in range(rng.randint(1, 4))))
            data = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            want = {frozenset(o for o in data if data[o] == data[n]) for n in data}
            got = {frozenset(g["files"]) for g in find_duplicates(tmp)}
            if got != {group for group in want if len(group) > 1}:
                sys.exit(f"mismatch in tree {case}")
    print(f"oracle agrees on {trees} random folder trees")


if __name__ == "__main__":
    main()
'''

_FILES_EXPECTED = """\
12 bytes wasted by 3 copies
  a.txt
  copy/a.txt
  copy/b.txt
1 groups, 12 bytes wasted
"""

# ---------------------------------------------------------------------------
# Shared project files
# ---------------------------------------------------------------------------

_AGENTS = """\
# AGENTS.md

`{tool}.py` is a single-file tool that uses only the Python standard library.

- Run the tests: `python3 -m unittest discover -s tests -v`
- Run the independent check: `python3 checks/oracle.py`
- Do not weaken a test or the oracle to make a change pass.
"""

_FACTORY_TOML = """\
[factory]
mode = "light"
runner = "mock"

[gates]
test_cmd = "python3 -m unittest discover -s tests -v"
ban_guard = true
"""

_GITIGNORE = "__pycache__/\n.factory/worktrees/\n.factory/state.json\nout/\n"


def _sf(*args: str) -> tuple[str, ...]:
    return ("{python}", "-m", "software_factory", *args)


def _tool_steps(tool: str, source: str, tests: str, oracle: str, sample: dict[str, str], golden: Sequence[str],
                min_tests: int, checks: dict[str, str] | None = None) -> list[Step]:
    """Scaffold a one-file tool, then prove it seven independent ways."""
    script = f"{tool}.py"
    made = {"PYTHONPATH": "", **_NO_BYTECODE}
    return [
        Step("write-tool", "scaffold", "Write the tool", files={script: source}),
        Step("write-tests", "scaffold", "Write its tests", files={f"tests/test_{tool}.py": tests}),
        Step("write-oracle", "scaffold", "Write the independent checker", files={"checks/oracle.py": oracle, **(checks or {})}),
        Step("write-sample", "scaffold", "Write the worked example", files=sample),
        Step("write-project", "scaffold", "Write project files", files={
            "AGENTS.md": _AGENTS.format(tool=tool), "factory.toml": _FACTORY_TOML, ".gitignore": _GITIGNORE}),
        Step("git-init", "run", "Start a local repository", ("write-project",), ("git", "init", "-q", "."),
             tools=("git",), cacheable=False, est_s=0.02),
        Step("unit-tests", "verify", "The tool passes its own tests", ("write-tool", "write-tests"),
             ("{python}", "-m", "unittest", "discover", "-s", "tests", "-v"),
             inputs=("*.py", "tests/*.py"), env=made, check={"min_tests": min_tests}, est_s=0.7),
        Step("oracle", "verify", "A second solution agrees", ("write-tool", "write-oracle"),
             ("{python}", "checks/oracle.py"), inputs=("*.py", "checks/*.py"), env=made,
             check={"stdout_has": ("oracle agrees",)}, est_s=0.5),
        Step("example", "verify", "The worked example matches exactly", ("write-tool", "write-sample"),
             ("{python}", script, *golden), inputs=("*.py", "sample/**"), env=made,
             check={"stdout_equals_file": "expected.txt"}, est_s=0.1),
        Step("compile", "verify", "Every file compiles without warnings", ("write-tool", "write-tests", "write-oracle"),
             ("{python}", "-W", "error", "-c",
              "import pathlib; [compile(p.read_bytes(), str(p), 'exec') for p in pathlib.Path().rglob('*.py')]"),
             inputs=("**/*.py",), env=made, est_s=0.1),
        Step("security-scan", "verify", "Shield finds nothing in the tool", ("write-tool",),
             _sf("shield", "scan", script), inputs=(script, _FACTORY_CODE), env=_FACTORY_ENV, est_s=0.3),
        Step("doctor", "verify", "The project is ready for the factory", ("write-project", "git-init"),
             _sf("doctor", "--repo", ".", "--json", "--fail-under", "80"),
             inputs=("AGENTS.md", "factory.toml", ".gitignore", ".factory/rules.toml", _FACTORY_CODE),
             env=_FACTORY_ENV, tools=("git", "gh"), est_s=0.3),
    ]


def _csv_plan(problem: str, options: dict[str, Any]) -> Plan:
    steps = _tool_steps(
        "csv_dedupe", _CSV_TOOL, _CSV_TESTS, _CSV_ORACLE,
        {"sample/contacts.csv": _CSV_SAMPLE, "expected.txt": _CSV_EXPECTED},
        ("sample/contacts.csv", "--key", "email", "--ignore-case", "--trim"), min_tests=14,
        checks={"checks/verify_output.py": _CSV_VERIFY_OUTPUT},
    )
    source, key, notes = _csv_request(problem, options)
    claim = "csv_dedupe.py removes duplicate rows and passed its tests, an independent oracle and a worked example."
    if source:
        joined = ",".join(key)
        steps += [
            Step("clean-file", "run", "Clean the real file", ("unit-tests", "oracle", "example"),
                 ("{python}", "csv_dedupe.py", source, "-o", "deduped.csv", "--key", joined, "--report"),
                 inputs=("csv_dedupe.py", f"abs:{source}"), outputs=("deduped.csv",), env=_NO_BYTECODE, est_s=0.2),
            Step("verify-file", "verify", "Prove the cleaned file against the original", ("clean-file", "write-oracle"),
                 ("{python}", "checks/verify_output.py", source, "deduped.csv", joined),
                 inputs=("checks/verify_output.py", "deduped.csv", f"abs:{source}"), env=_NO_BYTECODE,
                 check={"stdout_has": ("verified:",)}, est_s=0.2),
        ]
        claim = f"deduped.csv is {source} with one row per {joined or 'distinct row'}, checked against the original."
    return Plan(problem, "csv-dedupe", claim, True, tuple(steps), {"input": source, "key": list(key)}, "", tuple(notes))


def _csv_request(problem: str, options: dict[str, Any]) -> tuple[str, list[str], list[str]]:
    """Find the file and key columns, from the options or from the sentence."""
    notes: list[str] = []
    named = options.get("input_csv") or ""
    if not named:
        words = [w.strip("'\"") for w in re.findall(r"\S+\.csv\b", problem, re.IGNORECASE)]
        named = next((w for w in words if Path(w).is_file()), "")
        notes += [f"{w} was not found, so only the tool is built" for w in words if not named][:1]
    if not named:
        return "", [], notes
    path = Path(named).resolve()
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            header = next((row for row in csv.reader(handle) if row), [])
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise PlanError(f"cannot read {named}: {exc}") from exc
    key = list(options.get("key") or [])
    unknown = [name for name in key if name not in header]
    if unknown:
        raise PlanError(f"{named} has no column {', '.join(unknown)}; it has {', '.join(header)}")
    if not key:
        asked = re.search(r"\b(?:by|on)\s+([\w-]+(?:\s*(?:,|and)\s*[\w-]+)*)", problem, re.IGNORECASE)
        words = re.split(r"\s*(?:,|\band\b)\s*", asked.group(1)) if asked else []
        lookup = {name.casefold(): name for name in header}
        key = [lookup[w.casefold()] for w in words if w.casefold() in lookup]
        notes.append(f"rows count as duplicates when {', '.join(key) or 'every column'} match")
    return str(path), key, notes


def _files_plan(problem: str, options: dict[str, Any]) -> Plan:
    steps = _tool_steps(
        "dupe_files", _FILES_TOOL, _FILES_TESTS, _FILES_ORACLE,
        {"sample/a.txt": "hello\n", "sample/copy/a.txt": "hello\n", "sample/copy/b.txt": "hello\n",
         "sample/other.txt": "jello\n", "expected.txt": _FILES_EXPECTED},
        ("sample",), min_tests=7,
    )
    claim = "dupe_files.py lists identical files and passed its tests, an independent oracle and a worked example."
    return Plan(problem, "dupe-files", claim, True, tuple(steps))


# ---------------------------------------------------------------------------
# verify-change
# ---------------------------------------------------------------------------


def _module_files(repo: Path, dotted: str) -> list[Path]:
    """Files Python runs to import ``dotted`` from ``repo``."""
    found, parts = [], dotted.split(".")
    for count in range(1, len(parts) + 1):
        base = repo.joinpath(*parts[:count])
        for path in (base / "__init__.py", base.with_suffix(".py")):
            if path.is_file():
                found.append(path)
    return found


def import_closure(repo: Path, start: Path) -> tuple[set[Path], str]:
    """Repository files reachable from ``start`` by import, and why that may be incomplete.

    The second value is empty only when imports are the whole story.  Code that
    looks at its own location, or names the package in a string (a subprocess, a
    dynamic import), can read files no import statement mentions.
    """
    packages = {p.parent.name for p in repo.glob("*/__init__.py")} | {p.stem for p in repo.glob("*.py")}
    seen: set[Path] = set()
    queue, reason = [start], ""
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        rel = path.relative_to(repo).as_posix()
        try:
            tree = ast.parse(path.read_bytes())
        except (SyntaxError, ValueError):
            reason = reason or f"{rel} cannot be parsed"
            continue
        package = list(path.relative_to(repo).parts[:-1])
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                prefix = package[: len(package) - node.level + 1] if node.level else []
                base = ".".join([*prefix, *([node.module] if node.module else [])])
                names = [base, *(f"{base}.{alias.name}" for alias in node.names)]
            elif isinstance(node, ast.Name) and node.id in ("__file__", "__import__"):
                reason = reason or f"{rel} uses {node.id}"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in packages:
                reason = reason or f"{rel} names {node.value!r} in a string"
            for name in names:
                if name == "importlib" or name.startswith("importlib.import"):
                    reason = reason or f"{rel} imports dynamically"
                queue.extend(_module_files(repo, name))
    return seen, reason


def _test_inputs(repo: Path, test_file: Path) -> tuple[str, ...]:
    files, reason = import_closure(repo, test_file)
    if reason:
        return (f"repo:{TRACKED}",)
    return tuple(sorted(f"repo:{p.relative_to(repo).as_posix()}" for p in files))


def _changed_files(repo: Path) -> set[str]:
    listed = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames"],
        capture_output=True, check=False,
    )
    records = listed.stdout.decode("utf-8", "surrogateescape").split("\0") if listed.returncode == 0 else []
    return {record[3:] for record in records if len(record) > 3}


def select_tests(repo: Path, changed: set[str], limit: int = MAX_AUTO_TESTS) -> tuple[list[str], list[str]]:
    """Test modules that import a changed file, most specific first; and the ones left out."""
    reached = []
    for path in sorted((repo / "tests").glob("test_*.py")):
        files = {p.relative_to(repo).as_posix() for p in import_closure(repo, path)[0]}
        if files & changed:
            reached.append((path.relative_to(repo).as_posix() not in changed, len(files), path.stem))
    names = [name for _, _, name in sorted(reached)]
    return names[:limit], names[limit:]


def split_test_module(path: Path) -> list[str]:
    """``Class.method`` names, or nothing when splitting could lose a test."""
    tree = ast.parse(path.read_bytes())
    local = {node.name for node in tree.body if isinstance(node, ast.ClassDef)}
    found = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("load_tests", "setUpModule", "tearDownModule"):
            return []
        if not isinstance(node, ast.ClassDef):
            continue
        methods = [m.name for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test")]
        bases = {ast.unparse(base) for base in node.bases}
        if bases & local or (methods and not bases <= {"unittest.TestCase", "TestCase"}):
            return []
        found += [f"{node.name}.{name}" for name in methods]
    return found


def _change_plan(problem: str, options: dict[str, Any]) -> Plan:
    repo = Path(options.get("repo") or ".").resolve()
    if not repo.is_dir():
        raise PlanError(f"repo {str(repo)!r} is not a directory")
    notes: list[str] = []
    changed = _changed_files(repo)
    tests = [name.removeprefix("tests.").removesuffix(".py").removeprefix("tests/") for name in options.get("tests") or []]
    if not tests:
        tests, dropped = select_tests(repo, changed)
        notes.append(f"{len(tests)} test modules chosen because they import a changed file")
        if dropped:
            notes.append(f"NOT run, over the limit of {MAX_AUTO_TESTS}: {', '.join(dropped)}")
    scans = list(options.get("scan") or [])
    if not scans:
        code = sorted(c for c in changed if c.endswith(".py") and not c.startswith("tests/") and (repo / c).is_file())
        scans = code[:MAX_AUTO_SCANS]
        if code[MAX_AUTO_SCANS:]:
            notes.append(f"NOT scanned, over the limit of {MAX_AUTO_SCANS}: {', '.join(code[MAX_AUTO_SCANS:])}")

    config = ("repo:factory.toml", "repo:.factory/rules.toml", _FACTORY_CODE)
    common: dict[str, Any] = {"cwd": "repo", "env": {"PYTHONPATH": "{factory}"}}
    steps = [
        Step("doctor", "verify", "Repository readiness", argv=_sf("doctor", "--repo", ".", "--json", "--fail-under", "80"),
             inputs=(f"repo:{TRACKED}", _FACTORY_CODE), tools=("git", "gh", "agy"), est_s=0.3, **common),
        Step("rules", "verify", "Ban rules catch their own examples", argv=_sf("rules", "test", "--repo", "."),
             inputs=config, est_s=0.3, **common),
        Step("models", "verify", "Model routing loads", argv=_sf("models"), inputs=config, est_s=0.3, **common),
    ]
    for path in scans:
        target = repo / path
        if not target.resolve().is_relative_to(repo) or not target.exists():
            raise PlanError(f"scan path {path!r} is not inside the repository")
        lens = "shield" if target.is_dir() or path.endswith((".py", ".js", ".ts", ".tsx", ".html")) else "unslop"
        argv = _sf("shield", "scan", path) if lens == "shield" else _sf("unslop", path, "--fallback")
        reads = f"repo:{path.rstrip('/')}/**" if target.is_dir() else f"repo:{path}"
        steps.append(Step(f"{lens}:{re.sub(r'[^A-Za-z0-9_.-]', '-', path)}", "verify", f"{lens} scan of {path}",
                          argv=argv, inputs=(reads, *config), est_s=0.3, **common))
    for name in dict.fromkeys(tests):
        path = repo / "tests" / f"{name}.py"
        if not re.fullmatch(r"\w+", name) or not path.is_file():
            raise PlanError(f"no such test module: tests/{name}.py")
        parts = split_test_module(path) if options.get("split_tests") else []
        inputs = _test_inputs(repo, path)
        timed = bool(_TIMED_TEST.search(path.read_text(encoding="utf-8")))
        if timed:
            notes.append(f"tests.{name} asserts on timing, so it runs with nothing beside it")
        for part in parts or [""]:
            suffix = f".{part}" if part else ""
            steps.append(Step(f"test:{name}{suffix}", "verify", f"tests.{name}{suffix}",
                              argv=("{python}", "-m", "unittest", f"tests.{name}{suffix}"), inputs=inputs, cwd="repo",
                              env_allow=DEFAULT_ENV_ALLOW, tools=("git",), timeout_s=600.0, check={"min_tests": 1}, est_s=1.0, exclusive=timed))
    claim = f"{len(steps)} independent checks passed on {repo.name}, including {len(set(tests))} test modules. Untested code is not covered."
    params = {"tests": tests, "scan": scans, "split_tests": bool(options.get("split_tests"))}
    return Plan(problem, "verify-change", claim, True, tuple(steps), params, str(repo), tuple(notes))


# ---------------------------------------------------------------------------
# generic
# ---------------------------------------------------------------------------

_BRIEF_CHECK = '''\
"""Check that the brief still states the problem and has open acceptance checks."""

import json
import sys
from pathlib import Path

brief = json.loads(Path("brief.json").read_text(encoding="utf-8"))
if not brief["problem"].strip() or brief["solved"] is not False or not brief["acceptance"]:
    sys.exit("the brief is incomplete")
print(f"brief is complete: {len(brief['acceptance'])} acceptance checks are waiting for an owner")
'''


def _generic_plan(problem: str, options: dict[str, Any]) -> Plan:
    import json

    brief = {
        "problem": problem,
        "solved": False,
        "acceptance": [
            "a command that fails today because of the problem",
            "the same command passing after the change",
            "an independent check that does not share code with the solution",
        ],
        "next": "write the steps as a JSON spec and run: oneshot run spec.json",
    }
    steps = (
        Step("write-brief", "scaffold", "Record the problem", files={
            "brief.json": json.dumps(brief, indent=1, ensure_ascii=False) + "\n", "check_brief.py": _BRIEF_CHECK}),
        Step("check-brief", "verify", "The brief is complete", ("write-brief",), ("{python}", "check_brief.py"),
             inputs=("brief.json", "*.py"), env=_NO_BYTECODE, check={"stdout_has": ("brief is complete",)}, est_s=0.1),
    )
    return Plan(problem, "generic", "Triage only: no template matches this problem, so it is written down but NOT solved.",
                False, steps, {}, "", (f"templates that do solve something: {', '.join(n for n in TEMPLATES if n != 'generic')}",))


TEMPLATES: dict[str, tuple[str, Callable[[str, dict[str, Any]], Plan]]] = {
    "csv-dedupe": ("Build and prove a CSV deduplication tool; clean a real file with --input", _csv_plan),
    "dupe-files": ("Build and prove a tool that lists identical files", _files_plan),
    "verify-change": ("Run doctor, rules, routing, scans and the relevant tests on a repository", _change_plan),
    "generic": ("Write the problem down with acceptance checks (does not solve it)", _generic_plan),
}

_DUPLICATE = r"\b(?:de-?dup\w*|duplicat\w*|dupes?|identical|repeated|unique)\b"
_MATCHERS = (
    ("csv-dedupe", (r"\bcsv\b|\.csv\b|\bspreadsheet\b", rf"{_DUPLICATE}|\bcsv-dedupe\b")),
    ("dupe-files", (r"\b(?:files?|folders?|photos?|director(?:y|ies)|disk)\b", _DUPLICATE)),
    ("verify-change", (r"\b(?:verify|check|test|validate)\b", r"\b(?:changes?|diff|patch|repo(?:sitory)?|branch|commit)\b")),
)


def plan_for(problem: str, *, template: str = "", **options: Any) -> Plan:
    """Pick a template by its words and build a validated plan; the default is triage."""
    if not isinstance(problem, str) or not problem.strip():
        raise PlanError("describe the problem in a few words")
    text = " ".join(problem.split())
    if template and template not in TEMPLATES:
        raise PlanError(f"unknown template {template!r}; choose from {', '.join(TEMPLATES)}")
    if not template:
        template = next(
            (name for name, needs in _MATCHERS if all(re.search(n, text, re.IGNORECASE) for n in needs)), "generic"
        )
    return TEMPLATES[template][1](text, options).validate()

"""Backup and recovery (spec §12.4): a copy of what can't be recreated, off Neon and R2, and a
restore that is tested.

- **Database:** every table of one consistent snapshot, as gzipped `COPY` text in primary-key
  order, with each table's row count and SHA-256 in a manifest. The schema is the migrations'.
- **Files:** the raw store, except the large results a rerun rebuilds (`SKIP`). Anything new is
  copied unless it is listed there. A file that changed upstream keeps its old version.

Nothing here writes to Neon or R2. `restore` only writes to a database with no tables.
Docs: docs/RECOVERY.md. 0 API requests."""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import psycopg
from psycopg import sql
from sqlalchemy import MetaData, create_engine
from sqlalchemy.engine import make_url

DUMPS = "database"
FILES = "files"
OLD_FILES = "files-replaced"  # earlier versions of files that changed upstream
MANIFEST = "manifest.json"
KEEP_DUMPS = 8
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
ROOT = Path(__file__).resolve().parent.parent

# Large outputs of reruns: backtest draws and rows, training tables, dev reports (about 15 GB).
SKIP = ("backtest/", "features/", "national/refits/", "player_cards/reports/", "rates/",
        "scorers/reports/", "selection/", "shots/reports/")  # fmt: skip
KEEP = ("backtest/holdout/",)  # the read-once markers of each holdout opening


class BackupError(RuntimeError):
    pass


@dataclass(frozen=True)
class RemoteFile:
    key: str
    etag: str
    size: int
    modified: datetime


class FileSource(Protocol):
    def objects(self) -> Iterable[tuple[str, str, int, datetime]]: ...
    def get(self, key: str) -> bytes: ...


# --- files ------------------------------------------------------------------------------------


def wanted(key: str) -> bool:
    return key.startswith(KEEP) or not key.startswith(SKIP)


def _md5(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def matches(data: bytes, f: RemoteFile) -> bool:
    """The bytes are the remote file's. R2's ETag is the MD5, except for a multipart upload
    (it has a dash), where only the size can be compared."""
    return len(data) == f.size and ("-" in f.etag or _md5(data) == f.etag)


def remote_files(source: FileSource) -> list[RemoteFile]:
    files = [RemoteFile(k, e.strip('"'), n, t) for k, e, n, t in source.objects() if wanted(k)]
    folded: dict[str, str] = {}
    for f in files:
        if f.key.startswith("/") or ".." in f.key.split("/"):
            raise BackupError(f"unsafe file name: {f.key!r}")
        # a Mac's disk doesn't tell upper from lower case, so two such files would collide
        if folded.setdefault(f.key.casefold(), f.key) != f.key:
            raise BackupError(f"two files differ only in case: {f.key!r}")
    return files


def copy_files(source: FileSource, root: Path, stamp: str, workers: int = 32) -> dict[str, int]:
    """Bring `root/files` up to date. Never deletes: a file gone upstream stays, and one that
    changed upstream has its old version moved to `files-replaced/<stamp>`."""
    base, index_path = root / FILES, root / "files.json"
    index: dict[str, str] = json.loads(index_path.read_text()) if index_path.exists() else {}
    files = remote_files(source)

    def stale(f: RemoteFile) -> bool:
        path = base / f.key
        return index.get(f.key) != f.etag or not path.is_file() or path.stat().st_size != f.size

    def fetch(f: RemoteFile) -> tuple[RemoteFile, bool]:
        data = source.get(f.key)
        if not matches(data, f):
            # rewritten between the listing and the read: the next run picks it up
            return f, False
        path = base / f.key
        if path.is_file() and path.read_bytes() != data:
            old = root / OLD_FILES / stamp / f.key
            old.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(path, old)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        tmp.replace(path)
        return f, True

    todo = [f for f in files if stale(f)]
    copied = changed_during = 0
    try:
        with ThreadPoolExecutor(workers) as pool:
            for f, ok in pool.map(fetch, todo):
                copied += ok
                changed_during += not ok
                if ok:
                    index[f.key] = f.etag
    finally:  # an interrupted run resumes where it stopped
        root.mkdir(parents=True, exist_ok=True)
        _write_json(index_path, index)
    return {"files": len(files), "bytes": sum(f.size for f in files), "copied": copied,
            "changed_during_copy": changed_during}  # fmt: skip


def check_files(source: FileSource, root: Path, taken_at: datetime) -> dict[str, int]:
    """Every wanted remote file, re-read from this disk and compared with R2's checksum. A file
    written since the backup of `taken_at` is counted apart: capture never stops."""
    counts = {"files": 0, "missing": 0, "wrong": 0, "newer": 0}
    for f in remote_files(source):
        if f.modified >= taken_at:
            counts["newer"] += 1
            continue
        counts["files"] += 1
        path = root / FILES / f.key
        if not path.is_file():
            counts["missing"] += 1
        elif not matches(path.read_bytes(), f):
            counts["wrong"] += 1
    return counts


# --- database ---------------------------------------------------------------------------------


def _dsn(url: str) -> str:
    u = make_url(url)
    if u.get_backend_name() != "postgresql":
        raise BackupError(f"not a Postgres database: {u.get_backend_name()}")
    return u.set(drivername="postgresql").render_as_string(hide_password=False)


@contextlib.contextmanager
def _snapshot(url: str) -> Iterator[psycopg.Connection[Any]]:
    """One read-only transaction, so every table is as of the same moment."""
    with psycopg.connect(_dsn(url)) as conn:
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        conn.read_only = True
        conn.execute("SET TIME ZONE 'UTC'")
        yield conn
        conn.rollback()


def _tables(conn: psycopg.Connection[Any]) -> list[str]:
    rows = conn.execute(
        "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
    )
    return [r[0] for r in rows]


def _columns(conn: psycopg.Connection[Any], table: str) -> list[str]:
    rows = conn.execute(
        "SELECT attname FROM pg_attribute WHERE attrelid = %s::regclass AND attnum > 0 "
        "AND NOT attisdropped AND attgenerated = '' ORDER BY attnum",
        (f'public."{table}"',),
    )
    return [r[0] for r in rows]


def _key(conn: psycopg.Connection[Any], table: str) -> list[sql.Composable]:
    """The primary key, as an ORDER BY that doesn't depend on the server's language."""
    rows = conn.execute(
        "SELECT a.attname, a.attcollation <> 0 FROM pg_index i "
        "CROSS JOIN LATERAL unnest(i.indkey::int[]) WITH ORDINALITY AS k(attnum, pos) "
        "JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum "
        "WHERE i.indrelid = %s::regclass AND i.indisprimary ORDER BY k.pos",
        (f'public."{table}"',),
    ).fetchall()
    if not rows:
        raise BackupError(f"{table} has no primary key")
    return [
        sql.SQL('{} COLLATE "C"' if text else "{}").format(sql.Identifier(c)) for c, text in rows
    ]


def _read_table(
    conn: psycopg.Connection[Any], table: str, columns: list[str], out: Any = None
) -> dict[str, Any]:
    """Stream a table in key order into `out` (if given): its rows and SHA-256."""
    query = sql.SQL("COPY (SELECT {} FROM public.{} ORDER BY {}) TO STDOUT").format(
        sql.SQL(", ").join(map(sql.Identifier, columns)),
        sql.Identifier(table),
        sql.SQL(", ").join(_key(conn, table)),
    )
    digest, rows = hashlib.sha256(), 0
    with conn.cursor() as cur, cur.copy(query) as copy:
        for chunk in copy:
            data = bytes(chunk)
            digest.update(data)
            rows += data.count(b"\n")  # COPY text escapes a newline inside a value
            if out is not None:
                out.write(data)
    return {"columns": columns, "rows": rows, "sha256": digest.hexdigest()}


def dump(url: str, root: Path, stamp: str) -> Path:
    """Every table of the database under `root/database/<stamp>`, complete or not there."""
    final = root / DUMPS / stamp
    part = final.with_name(stamp + ".part")
    part.mkdir(parents=True)
    try:
        with _snapshot(url) as conn:
            version = conn.execute("SELECT version_num FROM alembic_version").fetchone()
            if version is None:
                raise BackupError("the database has no migration version")
            tables: dict[str, Any] = {}
            for table in _tables(conn):
                with gzip.open(part / f"{table}.copy.gz", "wb", compresslevel=6) as out:
                    tables[table] = _read_table(conn, table, _columns(conn, table), out)
        _write_json(part / MANIFEST, {"taken_at": stamp, "migration": version[0], "tables": tables})
    except BaseException:
        shutil.rmtree(part)
        raise
    part.rename(final)
    return final


def dumps(root: Path) -> list[Path]:
    """Complete dumps, oldest first."""
    return sorted(p.parent for p in (root / DUMPS).glob(f"*Z/{MANIFEST}"))


def prune(root: Path, keep: int = KEEP_DUMPS) -> list[str]:
    """Delete all but the newest `keep` complete dumps, and nothing else."""
    old = dumps(root)[:-keep]
    for path in old:
        shutil.rmtree(path)
    return [p.name for p in old]


def restore(dump_dir: Path, url: str, allow_remote: bool = False) -> dict[str, Any]:
    """Rebuild the database in an empty one and compare every table with the manifest. Refuses
    a database with any table, and (unless `allow_remote`) one that isn't on this machine."""
    manifest: dict[str, Any] = json.loads((dump_dir / MANIFEST).read_text())
    if make_url(url).host not in LOCAL_HOSTS and not allow_remote:
        raise BackupError("the target isn't on this machine (allow_remote to restore there)")
    with _snapshot(url) as conn:
        if found := _tables(conn):
            raise BackupError(f"the target already has {len(found)} tables; it must be empty")
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", manifest["migration"]],
        cwd=ROOT, env={**os.environ, "DATABASE_URL": url}, check=True, capture_output=True,
    )  # fmt: skip

    meta = MetaData()
    engine = create_engine(url)
    meta.reflect(engine)
    engine.dispose()
    order = [t.name for t in meta.sorted_tables if t.name != "alembic_version"]
    if set(order) | {"alembic_version"} != set(manifest["tables"]):
        raise BackupError("the migrations' tables aren't the dump's")

    with psycopg.connect(_dsn(url)) as conn:
        conn.execute("SET TIME ZONE 'UTC'")
        # rows a migration seeded: the schema was made above, in an empty database
        conn.execute(sql.SQL("TRUNCATE {} CASCADE").format(
            sql.SQL(", ").join(sql.Identifier("public", t) for t in order)))  # fmt: skip
        for table in order:  # parents before children, so foreign keys are checked
            names = sql.SQL(", ").join(map(sql.Identifier, manifest["tables"][table]["columns"]))
            into = sql.SQL("COPY public.{} ({}) FROM STDIN").format(sql.Identifier(table), names)
            with (
                gzip.open(dump_dir / f"{table}.copy.gz", "rb") as src,
                conn.cursor() as cur,
                cur.copy(into) as copy,
            ):
                while data := src.read(1 << 20):
                    copy.write(data)
        _reset_sequences(conn, order)

    differ = []
    with _snapshot(url) as conn:
        for table, want in manifest["tables"].items():
            got = _read_table(conn, table, want["columns"])
            if (got["rows"], got["sha256"]) != (want["rows"], want["sha256"]):
                differ.append(table)
    return {"dump": manifest["taken_at"], "tables": len(manifest["tables"]),
            "rows": sum(t["rows"] for t in manifest["tables"].values()),
            "differ": differ}  # fmt: skip


def _reset_sequences(conn: psycopg.Connection[Any], tables: list[str]) -> None:
    """The next id after the restored ones; otherwise the first new row would collide."""
    for table in tables:
        for column in _columns(conn, table):
            row = conn.execute(
                "SELECT pg_get_serial_sequence(%s, %s)", (f'public."{table}"', column)
            ).fetchone()
            if row and row[0]:
                conn.execute(
                    sql.SQL(
                        "SELECT setval({}, coalesce(max({c}), 1), max({c}) IS NOT NULL) "
                        "FROM public.{t}"
                    ).format(sql.Literal(row[0]), c=sql.Identifier(column), t=sql.Identifier(table))
                )


@contextlib.contextmanager
def throwaway_postgres(port: int = 55432, image: str = "postgres:16") -> Iterator[str]:
    """An empty Postgres in Docker, on this machine only, removed afterwards."""
    name = f"adatta-restore-test-{os.getpid()}"
    subprocess.run(
        ["docker", "run", "--rm", "-d", "--pull", "never", "--name", name,
         "-e", "POSTGRES_HOST_AUTH_METHOD=trust", "-p", f"127.0.0.1:{port}:5432", image],
        check=True, capture_output=True,
    )  # fmt: skip
    try:
        url = f"postgresql+psycopg://postgres@127.0.0.1:{port}/postgres"
        for attempt in range(60):
            try:
                psycopg.connect(_dsn(url), connect_timeout=3).close()
                break
            except psycopg.OperationalError:
                if attempt == 59:
                    raise
                time.sleep(1)
        yield url
    finally:
        subprocess.run(["docker", "rm", "-f", "-v", name], capture_output=True)


# --- the run ----------------------------------------------------------------------------------


STAMP = "%Y%m%dT%H%M%SZ"


def new_stamp() -> str:
    return datetime.now(UTC).strftime(STAMP)


def stamp_time(stamp: str) -> datetime:
    return datetime.strptime(stamp, STAMP).replace(tzinfo=UTC)


def _write_json(path: Path, value: Any) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True))
    tmp.replace(path)


def run(url: str, source: FileSource, root: Path) -> dict[str, Any]:
    """One backup: the database, then the files (rows never point at a file not yet copied)."""
    root.mkdir(parents=True, exist_ok=True)
    root.chmod(0o700)
    stamp = new_stamp()
    path = dump(url, root, stamp)
    tables = json.loads((path / MANIFEST).read_text())["tables"]
    report = {
        "taken_at": stamp,
        "tables": len(tables),
        "rows": sum(t["rows"] for t in tables.values()),
        "database_bytes": sum(p.stat().st_size for p in path.iterdir()),
        "files": copy_files(source, root, stamp),
        "pruned": prune(root),
    }
    _write_json(root / "last.json", report)
    return report

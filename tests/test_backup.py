"""Backup (spec §12.4; adatta/backup.py): which files are copied, that a changed file keeps its
old version, that a bad copy is caught, and what a restore refuses."""

import hashlib
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from adatta import backup

WRITTEN = datetime(2026, 12, 1, tzinfo=UTC)
TAKEN = WRITTEN + timedelta(days=1)


class FakeStore:
    def __init__(self, **files: bytes) -> None:
        self.files = {k.replace("__", "/"): v for k, v in files.items()}
        self.written: dict[str, datetime] = {}

    def objects(self) -> Iterator[tuple[str, str, int, datetime]]:
        for k, v in self.files.items():
            yield k, f'"{hashlib.md5(v).hexdigest()}"', len(v), self.written.get(k, WRITTEN)

    def get(self, key: str) -> bytes:
        return self.files[key]


def test_rerun_results_are_skipped_and_everything_else_is_copied() -> None:
    assert not backup.wanted("backtest/abc/draws.npz")
    assert not backup.wanted("features/x.parquet")
    assert backup.wanted("backtest/holdout/opened_p6a.json")  # a read-once marker
    assert backup.wanted("api_football/odds/2026-12-07/a.json.gz")
    assert backup.wanted("serving/p6a_shadow/malta/20261207.json")
    assert backup.wanted("something_new/a.json")


def test_files_are_copied_once_and_a_changed_one_keeps_its_old_version(tmp_path: Path) -> None:
    store = FakeStore(serving__a=b"one", api__b=b"two", backtest__c=b"big")
    first = backup.copy_files(store, tmp_path, "s1")
    assert (first["files"], first["copied"]) == (2, 2)
    assert backup.copy_files(store, tmp_path, "s2")["copied"] == 0

    store.files["serving/a"] = b"new"
    del store.files["api/b"]  # gone upstream
    assert backup.copy_files(store, tmp_path, "s3")["copied"] == 1
    assert (tmp_path / "files/serving/a").read_bytes() == b"new"
    assert (tmp_path / "files-replaced/s3/serving/a").read_bytes() == b"one"
    assert (tmp_path / "files/api/b").read_bytes() == b"two"
    assert backup.check_files(store, tmp_path, TAKEN) == {
        "files": 1, "missing": 0, "wrong": 0, "newer": 0,
    }  # fmt: skip


def test_a_damaged_or_missing_copy_is_found(tmp_path: Path) -> None:
    store = FakeStore(serving__a=b"one", serving__b=b"two")
    backup.copy_files(store, tmp_path, "s1")
    (tmp_path / "files/serving/a").write_bytes(b"0ne")  # same size
    (tmp_path / "files/serving/b").unlink()
    store.files["serving/c"] = b"captured after the backup"
    store.written["serving/c"] = TAKEN + timedelta(minutes=1)
    assert backup.check_files(store, tmp_path, TAKEN) == {
        "files": 2, "missing": 1, "wrong": 1, "newer": 1,
    }  # fmt: skip


def test_a_file_that_changes_while_it_is_read_is_left_for_the_next_run(tmp_path: Path) -> None:
    store = FakeStore(serving__a=b"one")
    listed = list(store.objects())
    store.objects = lambda: iter(listed)  # type: ignore[method-assign]
    store.files["serving/a"] = b"two"
    assert backup.copy_files(store, tmp_path, "s1")["changed_during_copy"] == 1
    assert not (tmp_path / "files/serving/a").exists()


@pytest.mark.parametrize("key", ["serving/../../x", "/x"])
def test_unsafe_names_are_refused(key: str, tmp_path: Path) -> None:
    store = FakeStore()
    store.files[key] = b"x"
    with pytest.raises(backup.BackupError, match="unsafe"):
        backup.copy_files(store, tmp_path, "s1")


def test_prune_keeps_the_newest_complete_dumps_and_touches_nothing_else(tmp_path: Path) -> None:
    base = tmp_path / backup.DUMPS
    for i in range(1, 5):
        (base / f"2026120{i}T000000Z").mkdir(parents=True)
        (base / f"2026120{i}T000000Z" / backup.MANIFEST).write_text("{}")
    (base / "20261205T000000Z.part").mkdir()  # an interrupted dump
    (base / "notes").mkdir()
    assert backup.prune(tmp_path, keep=2) == ["20261201T000000Z", "20261202T000000Z"]
    assert sorted(p.name for p in base.iterdir()) == [
        "20261203T000000Z", "20261204T000000Z", "20261205T000000Z.part", "notes",
    ]  # fmt: skip
    assert backup.prune(tmp_path, keep=2) == []


def test_restore_refuses_another_machine_before_connecting(tmp_path: Path) -> None:
    (tmp_path / backup.MANIFEST).write_text('{"migration": "x", "tables": {}}')
    with pytest.raises(backup.BackupError, match="isn't on this machine"):
        backup.restore(tmp_path, "postgresql+psycopg://u@db.example.test/neondb")


def test_only_postgres_is_dumped(tmp_path: Path) -> None:
    with pytest.raises(backup.BackupError, match="not a Postgres"):
        backup.dump("sqlite:///x.sqlite", tmp_path, "20261207T000000Z")

"""The ``entries`` schema — DDL, column lists and the version-aware migrator.

``history`` imports this module and this module names nothing in ``history``.
The ``from app.transcripts import vector_store`` imports below stay inside
their function bodies: ``vector_store`` imports ``history`` at module top, so
hoisting either makes ``schema -> vector_store -> history -> schema`` an
ImportError at start-up.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA_VERSION = 7
ADD_COLUMN_FROM_VERSION = 5
UNKNOWN_TS = 0
STORED_TS_MAX = 253402300799000

ENTRY_SOURCES = ("dictation", "file", "meeting")
DEFAULT_SOURCE = "dictation"
SOURCE_NAME_MAX = 200
MEETING_SIDES = ("you", "others")

ENTRY_COLUMNS = (
    "id",
    "ts",
    "language",
    "raw_text",
    "cleaned_text",
    "duration_ms",
    "audio_duration_seconds",
    "word_count",
    "model_name",
    "tokens_used",
    "source",
    "source_name",
    "starred",
)

ENTRY_READ_COLUMNS = tuple(c for c in ENTRY_COLUMNS if c != "raw_text")


def columns_sql(columns: Sequence[str], alias: str = "") -> str:
    """The column list for a SELECT or INSERT, optionally table-qualified.

    The result is interpolated into SQL, so every name is checked against
    ``ENTRY_COLUMNS`` and ``alias`` must be an identifier; anything else raises.
    """
    unknown = [name for name in columns if name not in ENTRY_COLUMNS]
    if unknown:
        raise ValueError(f"Not columns of the entries table: {unknown}")
    if alias and not alias.isidentifier():
        raise ValueError(f"Not a table alias: {alias!r}")
    qualifier = f"{alias}." if alias else ""
    return ", ".join(f"{qualifier}{name}" for name in columns)


_DDL_V1 = """
CREATE TABLE IF NOT EXISTS entries (
  id TEXT PRIMARY KEY,
  ts INTEGER NOT NULL,
  language TEXT NOT NULL,
  raw_text TEXT NOT NULL,
  cleaned_text TEXT NOT NULL,
  duration_ms INTEGER NOT NULL CHECK (duration_ms >= 0),
  audio_duration_seconds REAL,
  word_count INTEGER,
  model_name TEXT,
  tokens_used INTEGER
);
"""

_SOURCES_SQL = ", ".join(f"'{source}'" for source in ENTRY_SOURCES)

_V6_ADDED_COLUMNS = (
    (
        "source",
        f"TEXT NOT NULL DEFAULT '{DEFAULT_SOURCE}' CHECK (source IN ({_SOURCES_SQL}))",
    ),
    (
        "source_name",
        "TEXT CHECK (source_name IS NULL OR "
        f"(typeof(source_name) = 'text' AND length(source_name) <= {SOURCE_NAME_MAX}))",
    ),
    ("starred", "INTEGER NOT NULL DEFAULT 0 CHECK (starred IN (0, 1))"),
)

_DDL_REBUILT_ENTRIES = """
CREATE TABLE entries_rebuilt (
  id TEXT PRIMARY KEY NOT NULL CHECK (typeof(id) = 'text'),
  ts INTEGER NOT NULL CHECK (typeof(ts) = 'integer' AND ts BETWEEN 0 AND @MAXTS@),
  language TEXT NOT NULL CHECK (typeof(language) = 'text'),
  raw_text TEXT NOT NULL CHECK (typeof(raw_text) = 'text'),
  cleaned_text TEXT NOT NULL CHECK (typeof(cleaned_text) = 'text'),
  duration_ms INTEGER NOT NULL CHECK (typeof(duration_ms) = 'integer' AND duration_ms >= 0),
  audio_duration_seconds REAL CHECK (
    audio_duration_seconds IS NULL OR typeof(audio_duration_seconds) IN ('integer', 'real')
  ),
  word_count INTEGER CHECK (word_count IS NULL OR typeof(word_count) = 'integer'),
  model_name TEXT CHECK (model_name IS NULL OR typeof(model_name) = 'text'),
  tokens_used INTEGER CHECK (tokens_used IS NULL OR typeof(tokens_used) = 'integer'),
  @ADDED@
)
""".replace("@MAXTS@", str(STORED_TS_MAX)).replace(
    "@ADDED@", ",\n  ".join(f"{name} {definition}" for name, definition in _V6_ADDED_COLUMNS)
)

_REPAIRED_TS_SQL = (
    "CASE WHEN typeof(ts) IN ('integer', 'real') AND ts BETWEEN 0 AND @MAXTS@ "
    "THEN CAST(ts AS INTEGER) ELSE @UNKNOWN@ END"
).replace("@MAXTS@", str(STORED_TS_MAX)).replace("@UNKNOWN@", str(UNKNOWN_TS))

_REPAIRED_ID_SQL = "CASE WHEN typeof(id) = 'text' THEN id ELSE 'recovered-' || rowid END"


def _repaired_text_sql(column: str) -> str:
    return f"CASE WHEN typeof({column}) = 'text' THEN {column} ELSE '' END"


def _repaired_nullable_sql(column: str, allowed: str) -> str:
    return (
        f"CASE WHEN {column} IS NULL OR typeof({column}) IN ({allowed}) "
        f"THEN {column} ELSE NULL END"
    )


def _repaired_numeric_sql(column: str) -> str:
    return (
        f"CASE WHEN typeof({column}) = 'integer' THEN {column} "
        f"WHEN typeof({column}) = 'real' THEN CAST({column} AS INTEGER) ELSE NULL END"
    )


_MISSING_COLUMN_SQL = {
    "id": "'recovered-' || rowid",
    "ts": str(UNKNOWN_TS),
    "language": "''",
    "raw_text": "''",
    "cleaned_text": "''",
    "duration_ms": "0",
    "audio_duration_seconds": "NULL",
    "word_count": "NULL",
    "model_name": "NULL",
    "tokens_used": "NULL",
    "source": f"'{DEFAULT_SOURCE}'",
    "source_name": "NULL",
    "starred": "0",
}


_REPAIRED_COLUMN_SQL = {
    "id": _REPAIRED_ID_SQL,
    "ts": _REPAIRED_TS_SQL,
    "language": _repaired_text_sql("language"),
    "raw_text": _repaired_text_sql("raw_text"),
    "cleaned_text": _repaired_text_sql("cleaned_text"),
    "duration_ms": (
        "CASE WHEN typeof(duration_ms) IN ('integer', 'real') AND duration_ms >= 0 "
        "THEN CAST(duration_ms AS INTEGER) ELSE 0 END"
    ),
    "audio_duration_seconds": _repaired_nullable_sql(
        "audio_duration_seconds", "'integer', 'real'"
    ),
    "word_count": _repaired_numeric_sql("word_count"),
    "model_name": _repaired_nullable_sql("model_name", "'text'"),
    "tokens_used": _repaired_numeric_sql("tokens_used"),
    "source": f"CASE WHEN source IN ({_SOURCES_SQL}) THEN source ELSE '{DEFAULT_SOURCE}' END",
    "source_name": (
        "CASE WHEN typeof(source_name) = 'text' "
        f"THEN substr(source_name, 1, {SOURCE_NAME_MAX}) ELSE NULL END"
    ),
    "starred": (
        "CASE WHEN typeof(starred) IN ('integer', 'real') AND starred IN (0, 1) "
        "THEN CAST(starred AS INTEGER) ELSE 0 END"
    ),
}

_REPLACE_TS_INDEX_WITH_TS_ID_INDEX = """
CREATE INDEX IF NOT EXISTS entries_ts_id_idx ON entries(ts DESC, id DESC);
DROP INDEX IF EXISTS entries_ts_idx;
"""

_DDL_V2 = """
CREATE VIRTUAL TABLE IF NOT EXISTS entry_fts USING fts5(
  cleaned_text,
  content='entries', content_rowid='rowid',
  tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
  INSERT INTO entry_fts(rowid, cleaned_text) VALUES (new.rowid, new.cleaned_text);
END;
CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
  INSERT INTO entry_fts(entry_fts, rowid, cleaned_text)
  VALUES('delete', old.rowid, old.cleaned_text);
END;
CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE OF cleaned_text ON entries BEGIN
  INSERT INTO entry_fts(entry_fts, rowid, cleaned_text)
  VALUES('delete', old.rowid, old.cleaned_text);
  INSERT INTO entry_fts(rowid, cleaned_text) VALUES (new.rowid, new.cleaned_text);
END;
"""


_SIDES_SQL = ", ".join(f"'{side}'" for side in MEETING_SIDES)

_DDL_V7 = f"""
CREATE TABLE IF NOT EXISTS meeting_turns (
  entry_id TEXT NOT NULL REFERENCES entries(id) ON DELETE CASCADE,
  position INTEGER NOT NULL,
  side TEXT NOT NULL CHECK (side IN ({_SIDES_SQL})),
  start_seconds REAL NOT NULL,
  end_seconds REAL NOT NULL,
  text TEXT NOT NULL,
  PRIMARY KEY (entry_id, position)
) WITHOUT ROWID;
"""


def _init_schema(conn: sqlite3.Connection) -> None:
    """Version-aware migrator. Run on every connection open (ADR 053).

    Below v5, and on a fresh database: ``_rebuild_entries_locked``, the rest of the DDL,
    then ``user_version`` LAST. From v5 to the current version: a backup copy, then what is
    missing. At v5 and above: the idempotent DDL, rebuilding FTS; an open that starts at the
    current version removes the backups.
    """
    from app.transcripts import vector_store

    conn.executescript(_DDL_V1)
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current < ADD_COLUMN_FROM_VERSION:
        if not _rebuild_entries_locked(conn):
            return
        conn.executescript(vector_store._DDL_V3)
        conn.executescript(_DDL_V7)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    else:
        if current < SCHEMA_VERSION:
            _back_up_store(conn, current)
        if current == ADD_COLUMN_FROM_VERSION and not _add_v6_columns_locked(conn):
            return
        conn.executescript(_DDL_V7)
        conn.executescript(_REPLACE_TS_INDEX_WITH_TS_ID_INDEX)
        conn.executescript(_DDL_V2)
        entries_rows = conn.execute("SELECT count(*) FROM entries").fetchone()[0]
        needs_rebuild = False
        try:
            fts_rows = conn.execute("SELECT count(*) FROM entry_fts_docsize").fetchone()[0]
            needs_rebuild = entries_rows != fts_rows
        except sqlite3.OperationalError as e:
            log.warning("FTS shadow probe unavailable (%s) — rebuilding", e)
            needs_rebuild = True
        if not needs_rebuild and entries_rows > 0:
            try:
                conn.execute("INSERT INTO entry_fts(entry_fts) VALUES('integrity-check')")
            except sqlite3.OperationalError as e:
                log.warning("FTS integrity probe failed (%s) — rebuilding", e)
                needs_rebuild = True
        if needs_rebuild:
            conn.execute("INSERT INTO entry_fts(entry_fts) VALUES('rebuild')")

        conn.executescript(vector_store._DDL_V3)
        if current < SCHEMA_VERSION:
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        else:
            _remove_store_backups(conn)


def migration_backup_path(store_file: Path, version: int) -> Path:
    """Where the copy of ``store_file`` taken before it was changed from ``version`` lives."""
    return store_file.with_name(f"{store_file.stem}.v{version}.bak")


def migration_backup_paths(store_file: Path) -> list[Path]:
    """Every place a copy taken before a change of ``store_file`` can live."""
    return [
        migration_backup_path(store_file, version)
        for version in range(ADD_COLUMN_FROM_VERSION, SCHEMA_VERSION)
    ]


def _store_file(conn: sqlite3.Connection) -> Path | None:
    main = next((row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main"), "")
    return Path(main) if main else None


def _back_up_store(conn: sqlite3.Connection, version: int) -> None:
    """Copy the open store to ``migration_backup_path`` through SQLite's backup API.

    An in-memory store has nothing to copy. A failed copy is logged and removed,
    and the migration goes ahead: the change it guards is one transaction.
    """
    store = _store_file(conn)
    if store is None:
        return
    backup = migration_backup_path(store, version)
    try:
        backup.unlink(missing_ok=True)
        target = sqlite3.connect(backup)
        try:
            conn.backup(target)
        finally:
            target.close()
    except (OSError, sqlite3.Error):
        log.exception("Could not copy the history store to %s before migrating it", backup)
        backup.unlink(missing_ok=True)


def _remove_store_backups(conn: sqlite3.Connection) -> None:
    store = _store_file(conn)
    if store is None:
        return
    for backup in migration_backup_paths(store):
        try:
            backup.unlink(missing_ok=True)
        except OSError as e:
            log.warning("Could not remove the pre-migration history copy: %s", e)


def _add_v6_columns_locked(conn: sqlite3.Connection) -> bool:
    """Add the v6 columns to a v5 ``entries`` in one transaction, no table rebuild.

    Drops ``entries_au`` so ``_DDL_V2`` recreates it narrowed to ``cleaned_text``.
    Returns whether it landed and **never raises**: a failure leaves the store at v5.
    """
    try:
        stored = {row[1] for row in conn.execute("PRAGMA table_info(entries)")}
        conn.execute("BEGIN")
        for name, definition in _V6_ADDED_COLUMNS:
            if name not in stored:
                conn.execute(f"ALTER TABLE entries ADD COLUMN {name} {definition}")
        conn.execute("DROP TRIGGER IF EXISTS entries_au")
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        conn.execute("COMMIT")
    except sqlite3.Error:
        log.exception("Adding the v6 history columns failed; leaving the store at v5")
        return False
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
    return True


def _rebuild_entries_locked(conn: sqlite3.Connection) -> bool:
    """Rebuild ``entries`` so every stored row is one the app can read and order.

    Runs below v5 and on a fresh database, straight into the current shape. Returns
    whether the rebuild landed and **never raises**: a store it cannot repair keeps
    the table and version it has.
    """
    from app.transcripts import vector_store

    try:
        stored = {row[1] for row in conn.execute("PRAGMA table_info(entries)")}
    except sqlite3.Error:
        log.exception("Could not read the entries table; leaving the store at its version")
        return False

    if not {"raw_text", "cleaned_text"} & stored:
        log.warning("entries holds no transcript column, so there is nothing here to repair")
        return False

    column_list = columns_sql(ENTRY_COLUMNS)
    select_list = ", ".join(
        _REPAIRED_COLUMN_SQL[name] if name in stored else _MISSING_COLUMN_SQL[name]
        for name in ENTRY_COLUMNS
    )
    previous_foreign_keys = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        conn.execute("BEGIN")
        stored_rows = conn.execute("SELECT count(*) FROM entries").fetchone()[0]
        for trigger in ("entries_ai", "entries_ad", "entries_au", "entries_ad_vec"):
            conn.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        conn.execute("DROP TABLE IF EXISTS entries_rebuilt")
        conn.execute(_DDL_REBUILT_ENTRIES)
        copied = conn.execute(
            f"INSERT OR IGNORE INTO entries_rebuilt (rowid, {column_list}) "
            f"SELECT rowid, {select_list} FROM entries"
        ).rowcount
        if copied == 0 < stored_rows:
            raise sqlite3.IntegrityError(
                f"the rebuilt table would hold none of the {stored_rows} stored rows"
            )
        conn.execute("DROP TABLE entries")
        conn.execute("ALTER TABLE entries_rebuilt RENAME TO entries")
        conn.execute("COMMIT")
    except sqlite3.Error:
        log.exception("Rebuilding the history table failed; leaving the store at its version")
        return False
    finally:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        conn.execute(
            f"PRAGMA foreign_keys = {'ON' if previous_foreign_keys else 'OFF'}"
        )

    if copied != stored_rows:
        log.warning(
            "History rebuild carried %d of the %d stored rows; %d could not be written "
            "into a table that requires a distinct id",
            copied,
            stored_rows,
            stored_rows - copied,
        )

    try:
        conn.executescript(_REPLACE_TS_INDEX_WITH_TS_ID_INDEX)
        conn.executescript(_DDL_V2)
        conn.execute("INSERT INTO entry_fts(entry_fts) VALUES('rebuild')")
        embeddings_exist = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'entry_embeddings'"
        ).fetchone()
        if embeddings_exist:
            conn.execute(
                "DELETE FROM entry_embeddings WHERE entry_id NOT IN (SELECT id FROM entries)"
            )
        vector_store.recreate_delete_trigger_locked(conn)
    except sqlite3.Error:
        log.exception(
            "The history table was rebuilt but its indexes were not; the next open repeats this"
        )
        return False
    return True

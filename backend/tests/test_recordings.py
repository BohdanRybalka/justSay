"""A finished meeting's audio is kept beside the history until its entry is deleted.

The files are real: a two-channel WAV is encoded by the bundled FFmpeg and read back.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.main
from app.audio import scratch_router
from app.config import settings
from app.core.types import ProviderMode
from app.main import app as fastapi_app
from app.pipeline.jobs import JobQueue
from app.stt.base import TranscriptionResult
from app.transcripts import history, recordings, relocation, schema, vector_store
from tests.conftest import write_meeting_wav


@pytest.fixture
def store(tmp_path) -> Path:
    directory = tmp_path / "store"
    history.bootstrap(directory)
    return directory


def _wav(tmp_path: Path, seconds: float = 4.0) -> Path:
    scratch = tmp_path / "tmp"
    scratch.mkdir(exist_ok=True)
    return write_meeting_wav(
        scratch / "meeting_0123456789ab.wav", seconds, you=((0.0, 1.0),), others=((2.0, 4.0),)
    )


def _meeting_entry() -> str:
    return history.save_entry("You: a\nOthers: b", duration_ms=1, source="meeting").id


def _kept(tmp_path: Path, seconds: float = 4.0) -> str:
    entry_id = _meeting_entry()
    recordings.take_over(entry_id, _wav(tmp_path, seconds))
    recordings.compress(entry_id, threading.Event())
    return entry_id


def _names(history_dir: Path) -> list[str]:
    directory = history_dir / "recordings"
    return sorted(p.name for p in directory.iterdir()) if directory.is_dir() else []


def _opus_names(*entry_ids: str) -> list[str]:
    return sorted(f"{e}_{side}.opus" for e in entry_ids for side in ("you", "others"))


def _open_side(entry_id: str) -> str:
    return f"{entry_id}_others.opus"


def _loudness_by_second(path: Path) -> list[float]:
    with av.open(str(path)) as container:
        rate = container.streams.audio[0].rate
        samples = np.concatenate(
            [frame.to_ndarray().reshape(-1) for frame in container.decode(audio=0)]
        )
    seconds = [samples[i : i + rate] for i in range(0, len(samples) - rate // 2, rate)]
    return [float(np.sqrt(np.mean(np.square(second[1000:-1000])))) for second in seconds]


class _EncodingHeld:
    """Pauses the encoder after it has opened the WAV, as a long meeting would."""

    def __init__(self, monkeypatch) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        real = recordings.encode_opus_channels

        def held(source, targets, stopped):
            def asked() -> bool:
                self.started.set()
                assert self.release.wait(10)
                return stopped()

            return real(source, targets, asked)

        monkeypatch.setattr(recordings, "encode_opus_channels", held)


def _compress_in_thread(entry_id: str, stopped: threading.Event) -> threading.Thread:
    worker = threading.Thread(target=recordings.compress, args=(entry_id, stopped))
    worker.start()
    return worker


def test_each_side_is_kept_in_its_own_file_at_full_length(store, tmp_path):
    entry_id = _kept(tmp_path)

    assert _names(store) == _opus_names(entry_id)
    assert not (tmp_path / "tmp" / "meeting_0123456789ab.wav").exists()
    you = _loudness_by_second(store / "recordings" / f"{entry_id}_you.opus")
    others = _loudness_by_second(store / "recordings" / f"{entry_id}_others.opus")
    assert [level > 0.02 for level in you] == [True, False, False, False]
    assert [level > 0.02 for level in others] == [False, False, True, True]


@pytest.mark.parametrize("fault", ["encode", "short"])
def test_a_failed_compression_keeps_the_wav(store, tmp_path, monkeypatch, fault):
    entry_id = _meeting_entry()
    recordings.take_over(entry_id, _wav(tmp_path))
    if fault == "encode":
        monkeypatch.setattr(
            recordings, "encode_opus_channels", MagicMock(side_effect=OSError("disk full"))
        )
    else:
        monkeypatch.setattr(recordings, "decoded_seconds", lambda path: 1.0)

    with pytest.raises((OSError, ValueError)):
        recordings.compress(entry_id, threading.Event())

    assert _names(store) == [f"{entry_id}.wav"]
    monkeypatch.undo()


def test_a_stopped_compression_leaves_the_wav_for_the_next_run(store, tmp_path, monkeypatch):
    entry_id = _meeting_entry()
    recordings.take_over(entry_id, _wav(tmp_path))
    held = _EncodingHeld(monkeypatch)
    stopped = threading.Event()
    worker = _compress_in_thread(entry_id, stopped)
    assert held.started.wait(10)
    stopped.set()
    held.release.set()
    worker.join(10)

    assert _names(store) == [f"{entry_id}.wav"]
    (store / "recordings" / f"{entry_id}_you.opus.part").write_bytes(b"cut")
    assert recordings.unfinished_entries() == [entry_id]
    assert _names(store) == [f"{entry_id}.wav"]


def test_deleting_an_entry_deletes_its_recording_and_no_other(store, tmp_path):
    gone, stays = _kept(tmp_path), _kept(tmp_path)

    with TestClient(fastapi_app) as client:
        history.bootstrap(store)
        assert client.delete(f"/history/{gone}").status_code == 200
        assert _names(store) == _opus_names(stays)

        foreign = store / "recordings" / "my notes.txt"
        foreign.write_text("mine")
        assert client.delete("/history").json() == {"deleted": 1}
        assert _names(store) == ["my notes.txt"]


def _refusing(real, *names: str):
    """``os.replace`` that refuses to rename the files called ``names``, as an open file does."""

    def replace(source, target):
        if Path(source).name in names:
            raise PermissionError("in use")
        return real(source, target)

    return replace


def test_one_file_in_use_refuses_the_whole_delete(store, tmp_path, monkeypatch):
    entry_id, other = _kept(tmp_path), _kept(tmp_path)
    with TestClient(fastapi_app) as client:
        history.bootstrap(store)
        with monkeypatch.context() as patched:
            last = _opus_names(entry_id, other)[-1]
            patched.setattr(
                recordings.os,
                "replace",
                _refusing(recordings.os.replace, last, _open_side(entry_id)),
            )
            refused = client.delete(f"/history/{entry_id}")
            refused_all = client.delete("/history")

    assert (refused.status_code, refused_all.status_code) == (503, 503)
    assert refused.json()["detail"] == recordings.IN_USE_MESSAGE
    assert history.has_entry(entry_id) and history.has_entry(other)
    assert _names(store) == _opus_names(entry_id, other)


def test_a_delete_the_store_refuses_puts_the_recording_back(store, tmp_path, monkeypatch):
    entry_id = _kept(tmp_path)
    monkeypatch.setattr(
        history, "delete_entry", MagicMock(side_effect=sqlite3.OperationalError("locked"))
    )

    with pytest.raises(sqlite3.OperationalError):
        recordings.delete_entry(entry_id)

    assert _names(store) == _opus_names(entry_id)


def test_the_next_launch_settles_a_delete_cut_short(store, tmp_path):
    stays, gone = _kept(tmp_path), _kept(tmp_path)
    _hide_files(store)
    history.delete_entry(gone)

    assert recordings.unfinished_entries() == []

    assert _names(store) == _opus_names(stays)


@pytest.mark.parametrize("move", [relocation.relocate, None], ids=["move", "merge"])
def test_a_delete_cut_short_before_a_move_still_gives_the_recording_back(
    store, tmp_path, move
):
    entry_id = _kept(tmp_path)
    _hide_files(store)
    target = tmp_path / "new"

    if move is not None:
        move(target)
    else:
        with history._lock:
            history._close_conn_locked()
        relocation.consolidate_into(store, target)
        history.bootstrap(target)
    recordings.unfinished_entries()

    assert history.has_entry(entry_id)
    assert _names(target) == _opus_names(entry_id)


def test_deleting_an_entry_takes_what_an_earlier_delete_left(store, tmp_path):
    entry_id = _kept(tmp_path)
    _hide_files(store)

    assert recordings.delete_entry(entry_id) is True

    assert _names(store) == []


def _hide_files(history_dir: Path) -> None:
    for path in list((history_dir / "recordings").iterdir()):
        path.rename(path.with_name(path.name + ".deleted"))


def test_a_wav_that_outlived_its_entry_is_deleted_not_compressed(store, tmp_path):
    entry_id = _meeting_entry()
    recordings.take_over(entry_id, _wav(tmp_path))
    history.delete_entry(entry_id)

    recordings.compress(entry_id, threading.Event())

    assert _names(store) == []


def test_deleting_after_the_last_block_still_leaves_nothing(store, tmp_path, monkeypatch):
    entry_id = _meeting_entry()
    recordings.take_over(entry_id, _wav(tmp_path))
    real = recordings.decoded_seconds

    def deleted_meanwhile(path):
        if history.has_entry(entry_id):
            recordings.delete_entry(entry_id)
        return real(path)

    monkeypatch.setattr(recordings, "decoded_seconds", deleted_meanwhile)
    monkeypatch.setattr(recordings, "discard_scratch_file", _discard_all_but_the_first_wav())

    recordings.compress(entry_id, threading.Event())

    assert not [name for name in _names(store) if name.endswith(".opus")]


def _discard_all_but_the_first_wav():
    """A discard that fails once on the WAV, as when a scanner still holds it."""
    held = iter([True])

    def discard(path: Path) -> None:
        if path.suffix == ".wav" and next(held, False):
            return
        path.unlink(missing_ok=True)

    return discard


@pytest.mark.parametrize("another_disk", [False, True])
def test_a_recording_that_cannot_arrive_stays_where_it_was(
    store, tmp_path, monkeypatch, another_disk
):
    entry_id, wav = _meeting_entry(), _wav(tmp_path)
    arriving = f"{entry_id}.wav.part"
    with monkeypatch.context() as patched:
        refused = (wav.name,) if another_disk else (wav.name, arriving)
        patched.setattr(recordings.os, "replace", _refusing(recordings.os.replace, *refused))
        if another_disk:
            recordings.take_over(entry_id, wav)
        else:
            with pytest.raises(OSError):
                recordings.take_over(entry_id, wav)

    assert wav.exists() is not another_disk
    assert _names(store) == ([f"{entry_id}.wav"] if another_disk else [])


def test_deleting_during_compression_leaves_nothing(store, tmp_path, monkeypatch):
    entry_id = _meeting_entry()
    recordings.take_over(entry_id, _wav(tmp_path))
    held = _EncodingHeld(monkeypatch)
    worker = _compress_in_thread(entry_id, threading.Event())
    assert held.started.wait(10)

    assert recordings.delete_entry(entry_id) is True
    held.release.set()
    worker.join(10)

    assert _names(store) == []


def test_a_recording_whose_entry_is_already_deleted_is_not_kept(store, tmp_path):
    entry_id = _meeting_entry()
    history.delete_entry(entry_id)
    wav = _wav(tmp_path)

    recordings.take_over(entry_id, wav)

    assert not wav.exists()
    assert _names(store) == []


def test_moving_the_history_moves_the_recordings(store, tmp_path):
    entry_id = _kept(tmp_path)

    outcome, _ = relocation.relocate(tmp_path / "new")

    assert outcome is relocation.RelocateOutcome.MOVED
    assert _names(tmp_path / "new") == _opus_names(entry_id)
    assert list(store.iterdir()) == []


def test_moving_the_history_during_compression_finishes_in_the_new_folder(
    store, tmp_path, monkeypatch
):
    entry_id = _meeting_entry()
    recordings.take_over(entry_id, _wav(tmp_path))
    held = _EncodingHeld(monkeypatch)
    worker = _compress_in_thread(entry_id, threading.Event())
    assert held.started.wait(10)

    outcome, _ = relocation.relocate(tmp_path / "new")
    held.release.set()
    worker.join(20)

    assert outcome is relocation.RelocateOutcome.MOVED
    assert _names(tmp_path / "new") == _opus_names(entry_id)
    assert _names(store) == []


@pytest.mark.parametrize("fault", ["recordings", "history"])
def test_a_failed_move_leaves_the_recordings_where_they_were(
    store, tmp_path, monkeypatch, fault
):
    entry_id = _kept(tmp_path)
    real_copy = relocation.shutil.copy2

    def failing_copy(source, target):
        is_history = Path(source).name == "history.db"
        if is_history == (fault == "history"):
            raise OSError("disk full")
        return real_copy(source, target)

    monkeypatch.setattr(relocation.shutil, "copy2", failing_copy)

    outcome, _ = relocation.relocate(tmp_path / "new")

    assert outcome is relocation.RelocateOutcome.FAILED
    assert _names(store) == _opus_names(entry_id)
    assert _names(tmp_path / "new") == []
    assert history.has_entry(entry_id)


def test_merging_a_history_brings_its_recordings_and_turns(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    history.bootstrap(source)
    entry_id = history.save_entry(
        "hi", duration_ms=1, source="meeting", turns=[history.MeetingTurn("you", 0.0, 1.0, "hi")]
    ).id
    recordings.take_over(entry_id, _wav(tmp_path))
    recordings.compress(entry_id, threading.Event())
    with history._lock:
        history._close_conn_locked()

    outcome, _ = relocation.consolidate_into(source, target)

    assert outcome is relocation.ConsolidateOutcome.CONSOLIDATED
    assert _names(target) == _opus_names(entry_id)
    assert _names(source) == []
    history.bootstrap(target)
    assert _turns() == [(entry_id, 0, "you", 0.0, 1.0, "hi")]


def test_a_failed_merge_leaves_the_recordings_with_their_history(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    history.bootstrap(source)
    entry_id = _kept(tmp_path)
    with history._lock:
        history._close_conn_locked()
    monkeypatch.setattr(schema, "_init_schema", MagicMock(side_effect=sqlite3.Error("damaged")))

    outcome, _ = relocation.consolidate_into(source, target)

    assert outcome is relocation.ConsolidateOutcome.FAILED
    assert _names(source) == _opus_names(entry_id)
    assert _names(target) == []


def test_merging_a_store_without_transcripts_leaves_its_recordings_there(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    history.bootstrap(source)
    entry_id = _kept(tmp_path)
    with history._lock:
        history._close_conn_locked()
    (source / "history.db").unlink()
    foreign = sqlite3.connect(source / "history.db")
    foreign.execute("CREATE TABLE entries (id TEXT)")
    foreign.close()

    outcome, _ = relocation.consolidate_into(source, target)

    assert outcome is relocation.ConsolidateOutcome.FAILED
    assert _names(source) == _opus_names(entry_id)
    assert _names(target) == []


def _turns() -> list[tuple]:
    with history._lock:
        rows = history._ensure_conn_locked().execute("SELECT * FROM meeting_turns").fetchall()
    return [tuple(row) for row in rows]


def test_a_v6_store_is_copied_then_gains_the_turns_table(store):
    kept = _meeting_entry()
    with history._lock:
        conn = history._ensure_conn_locked()
        conn.execute("DROP TABLE meeting_turns")
        conn.execute("PRAGMA user_version = 6")
        history._close_conn_locked()

    history.bootstrap(store)

    copy = sqlite3.connect(store / "history.v6.bak")
    try:
        assert copy.execute("PRAGMA user_version").fetchone()[0] == 6
        assert copy.execute("SELECT id FROM entries").fetchall() == [(kept,)]
    finally:
        copy.close()
    assert _turns() == []
    with history._lock:
        version = history._ensure_conn_locked().execute("PRAGMA user_version").fetchone()[0]
    assert version == schema.SCHEMA_VERSION
    history.bootstrap(store)
    assert not (store / "history.v6.bak").exists()


async def _transcribe_a_meeting(tmp_path, monkeypatch, wav: Path) -> JobQueue:
    monkeypatch.setattr(vector_store, "run_background_indexer", AsyncMock())
    monkeypatch.setattr(settings.stt, "mode", ProviderMode.LOCAL)
    stt = MagicMock(model_name="mock/local", is_local=True, longest_piece_seconds=600.0)
    stt.transcribe = AsyncMock(
        side_effect=[TranscriptionResult(text="hello"), TranscriptionResult(text="good day")]
    )
    queue = JobQueue(tmp_path / "tmp")
    with (
        patch("app.pipeline.service.get_provider", return_value=stt),
        patch("app.pipeline.service.analyze_vad", return_value=None),
        patch("app.stt.local_setup.await_local_ready", new=AsyncMock()),
    ):
        job_id = queue.add_meeting(wav)
        await asyncio.gather(queue._jobs[job_id].task)
    return queue


@pytest.mark.usefixtures("energy_decides_speech")
async def test_a_transcribed_meeting_keeps_its_audio_and_its_turns(store, tmp_path, monkeypatch):
    wav = _wav(tmp_path)

    queue = await _transcribe_a_meeting(tmp_path, monkeypatch, wav)

    [view] = queue.views()
    assert view.stage == "done"
    assert _names(store) == _opus_names(view.entry_id)
    assert not wav.exists()
    turns = _turns()
    assert [(entry, side, text) for entry, _, side, _, _, text in turns] == [
        (view.entry_id, "you", "hello"),
        (view.entry_id, "others", "good day"),
    ]
    assert turns[0][3] == pytest.approx(0.0, abs=0.3)
    assert turns[1][3] == pytest.approx(2.0, abs=0.5)
    assert turns[1][4] == pytest.approx(4.0, abs=0.3)
    recordings.delete_entry(view.entry_id)
    assert _turns() == []


@pytest.mark.usefixtures("energy_decides_speech")
async def test_a_recording_that_cannot_be_moved_survives_its_card_and_clear(
    store, tmp_path, monkeypatch
):
    wav = _wav(tmp_path)
    monkeypatch.setattr(recordings, "take_over", MagicMock(side_effect=OSError("disk full")))

    queue = await _transcribe_a_meeting(tmp_path, monkeypatch, wav)
    [view] = queue.views()
    queue.cancel_or_dismiss(view.id)

    assert view.stage == "done"
    assert scratch_router._reap_scratch_files(wav.parent, queue.kept_recording_names()) == 0
    assert wav.exists()


def test_the_next_launch_finishes_a_recording_left_as_wav(tmp_path):
    history.bootstrap(tmp_path)
    entry_id = _meeting_entry()
    recordings.take_over(entry_id, _wav(tmp_path))

    with patch.object(
        app.main.settings.audio, "temp_dir", tmp_path / "tmp"
    ), TestClient(fastapi_app) as client:
        deadline = threading.Event()
        for _ in range(500):
            if _names(tmp_path) == _opus_names(entry_id):
                break
            deadline.wait(0.02)
        assert client.get("/jobs").json() == []

    assert _names(tmp_path) == _opus_names(entry_id)

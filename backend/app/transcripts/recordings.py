"""The audio of finished meetings, kept in ``recordings`` beside the history file.

A file is named after its entry, and that name is the only link between them. A meeting's WAV
is moved here once its text is saved, then compressed to one Opus file per side; the WAV goes
only after those files decoded back to its length, so a WAV found here is work to finish.
``lock`` is taken before ``history``'s own, never the other way round. An encoder holds its WAV
open, so whoever deletes that WAV abandons it instead and the encoder removes it.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import threading
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from pathlib import Path

from app.core.audio_formats import decoded_seconds, encode_opus_channels
from app.core.errors import ResourceUnavailableError
from app.core.scratch import discard_scratch_file
from app.transcripts import history, schema

log = logging.getLogger(__name__)

RECORDINGS_DIRNAME = "recordings"
UNFINISHED_SUFFIX = ".part"
DELETED_SUFFIX = ".deleted"
LENGTH_TOLERANCE_SECONDS = 0.1
BOTH_SIDES = "both"
IN_USE_MESSAGE = "A meeting recording is open in another app. Close it and delete again"

_FILE_NAME = re.compile(
    r"(?P<entry>[0-9a-f]{12})"
    rf"(?:\.wav|_(?:{'|'.join((*schema.MEETING_SIDES, BOTH_SIDES))})\.opus)"
    r"(?P<unfinished>\.part)?(?P<deleted>\.deleted)?"
)

lock = threading.RLock()
_encoding: set[Path] = set()
_abandoned: set[Path] = set()


def recordings_dir() -> Path:
    return history.history_path().parent / RECORDINGS_DIRNAME


def _original(directory: Path, entry_id: str) -> Path:
    return directory / f"{entry_id}.wav"


def _files(directory: Path) -> list[tuple[Path, re.Match[str]]]:
    if not directory.is_dir():
        return []
    named = ((path, _FILE_NAME.fullmatch(path.name)) for path in directory.iterdir())
    return [(path, name) for path, name in named if name is not None]


def take_over(entry_id: str, recording: Path) -> None:
    """Move a saved meeting's WAV in beside the history; delete it if its entry is gone already.

    Raises ``OSError`` with ``recording`` still where it was.
    """
    with lock:
        if not history.has_entry(entry_id):
            discard_scratch_file(recording)
            return
        target = _original(recordings_dir(), entry_id)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(recording, target)
        except OSError:
            _copy_whole(recording, target)
            discard_scratch_file(recording)


def _copy_whole(source: Path, target: Path) -> None:
    """Copy under an unfinished name and rename, so ``target`` is whole or not there."""
    arriving = target.with_name(target.name + UNFINISHED_SUFFIX)
    try:
        shutil.copy2(source, arriving)
        os.replace(arriving, target)
    except OSError:
        discard_scratch_file(arriving)
        raise


def unfinished_entries() -> list[str]:
    """Entries whose WAV a past run did not finish compressing; call before any work starts.

    Clears unfinished files first, and settles a delete that was cut short: its files come back
    if the entry is still there and go if it is not.
    """
    with lock:
        for path, name in _files(recordings_dir()):
            if name["deleted"] and history.has_entry(name["entry"]):
                _put_back(path, path.with_name(path.name.removesuffix(DELETED_SUFFIX)))
            elif name["deleted"] or name["unfinished"]:
                discard_scratch_file(path)
        return [name["entry"] for path, name in _files(recordings_dir()) if path.suffix == ".wav"]


def compress(entry_id: str, stopped: threading.Event) -> None:
    """Replace an entry's WAV with one Opus file per channel; the WAV stays if that fails.

    Does nothing without a WAV, and only deletes one whose entry is gone. Starts again when the
    history moved meanwhile, and leaves the WAV for the next run once ``stopped`` is set.
    """
    while not stopped.is_set():
        with lock:
            original = _original(recordings_dir(), entry_id)
            if not original.exists():
                return
            if not history.has_entry(entry_id):
                discard_scratch_file(original)
                return
            _encoding.add(original)
        parts: dict[Path, Path] = {}
        encoded = False
        try:
            encoded = _encode(original, parts, stopped)
        finally:
            with lock:
                _encoding.discard(original)
                abandoned = original in _abandoned
                _abandoned.discard(original)
                if encoded and not abandoned:
                    for part, target in parts.items():
                        os.replace(part, target)
                for part in parts:
                    discard_scratch_file(part)
                if encoded or abandoned:
                    discard_scratch_file(original)
        if not abandoned:
            return


def _encode(original: Path, parts: dict[Path, Path], stopped: threading.Event) -> bool:
    """Fill ``parts`` with the unfinished file of each target and write them; ``False`` if cut."""
    import soundfile as sf

    info = sf.info(str(original))
    sides = schema.MEETING_SIDES if info.channels == len(schema.MEETING_SIDES) else (BOTH_SIDES,)
    for side in sides:
        target = original.with_name(f"{original.stem}_{side}.opus")
        parts[target.with_name(target.name + UNFINISHED_SUFFIX)] = target
    if not encode_opus_channels(
        original, list(parts), lambda: stopped.is_set() or original in _abandoned
    ):
        return False
    for part in parts:
        seconds = decoded_seconds(part)
        if abs(seconds - info.duration) > LENGTH_TOLERANCE_SECONDS:
            raise ValueError(f"{part.name} holds {seconds:.2f}s of {info.duration:.2f}s")
    return True


def delete_entry(entry_id: str) -> bool:
    """Delete an entry with its recording: both go, or a refusal leaves both."""
    with lock, _deleted_files(entry_id):
        return history.delete_entry(entry_id)


def clear_history() -> int:
    """Delete every entry and every recording, or none; answers how many entries there were."""
    with lock, _deleted_files():
        return history.clear_all()


@contextmanager
def _deleted_files(entry_id: str | None = None) -> Generator[None, None, None]:
    """Delete one entry's files, or all, once the body succeeds; put them back if it raises.

    Caller MUST hold ``lock``. They are renamed first, which a file open elsewhere refuses on
    Windows, so nothing is lost when one of them cannot go.
    """
    set_aside: dict[Path, Path] = {}
    encoded_now: set[Path] = set()
    left_before: list[Path] = []
    try:
        for path, name in _files(recordings_dir()):
            if entry_id not in (None, name["entry"]):
                continue
            if name["deleted"]:
                left_before.append(path)
                continue
            if _belongs_to_encoder(path, name):
                encoded_now.add(_original(path.parent, name["entry"]))
                continue
            hidden = path.with_name(path.name + DELETED_SUFFIX)
            try:
                os.replace(path, hidden)
            except OSError as e:
                raise ResourceUnavailableError(IN_USE_MESSAGE, diagnostic=str(e)) from e
            set_aside[hidden] = path
        yield
    except BaseException:
        for hidden, path in set_aside.items():
            _put_back(hidden, path)
        raise
    _abandoned.update(encoded_now)
    discard([*set_aside, *left_before])


def _put_back(hidden: Path, path: Path) -> None:
    try:
        os.replace(hidden, path)
    except OSError:
        log.exception("Could not restore %s; the next launch tries again", path)


def _belongs_to_encoder(path: Path, name: re.Match[str]) -> bool:
    """Whether ``path`` is a WAV being encoded or an unfinished file made from it."""
    original = _original(path.parent, name["entry"])
    return original in _encoding and (path == original or bool(name["unfinished"]))


def copy_all(old_dir: Path, new_dir: Path, copied: list[Path]) -> None:
    """Copy the recordings kept beside one history folder to another; caller MUST hold ``lock``.

    Adds each file it made to ``copied``, so a caller whose move fails can discard them. Files of
    a delete that was cut short go too, since only the next launch can tell if they must return.
    """
    for source, name in _files(old_dir / RECORDINGS_DIRNAME):
        target = new_dir / RECORDINGS_DIRNAME / source.name
        if name["unfinished"] or target.exists():
            continue
        target.parent.mkdir(exist_ok=True)
        _copy_whole(source, target)
        copied.append(target)


def discard(paths: Iterable[Path]) -> None:
    for path in paths:
        discard_scratch_file(path)


def remove_all(history_dir: Path) -> None:
    """Remove the recordings a move left in ``history_dir``; caller MUST hold ``lock``."""
    directory = history_dir / RECORDINGS_DIRNAME
    for path, name in _files(directory):
        if _belongs_to_encoder(path, name):
            _abandoned.add(_original(directory, name["entry"]))
            continue
        try:
            path.unlink(missing_ok=True)
        except OSError as e:
            log.warning("Recordings moved but %s could not be removed: %s", path, e)
    try:
        directory.rmdir()
    except OSError:
        log.debug("The old recordings folder %s stays", directory)

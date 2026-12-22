import asyncio
import logging
import os
import sys
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import NoReturn, TypeVar

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from app import __version__
from app.config import settings
from app.core import tasks
from app.core.frozen_build import is_frozen_build
from app.core.logging_config import setup_logging

setup_logging()
log = logging.getLogger(__name__)

SHUTDOWN_CONNECTION_DRAIN_SECONDS = 2.0

StepResult = TypeVar("StepResult")

try:
    from app.api.auth_middleware import LaunchTokenMiddleware
    from app.api.error_handler import register_error_handlers
    from app.api.router import router as api_router
    from app.audio.router import router as audio_router
    from app.audio.scratch_router import router as scratch_router
    from app.pipeline.jobs_router import router as jobs_router
    from app.pipeline.router import router as pipeline_router
    from app.preferences.router import router as settings_router
    from app.stt.router import router as stt_router
    from app.transcripts.history_router import router as history_router
    from app.transcripts.insights_router import router as insights_router
    from app.transcripts.words_router import router as words_router
except Exception as e:
    log.critical(
        "Routes, middleware and exception handlers failed to import — sidecar "
        "will exit: %s",
        e,
        exc_info=True,
    )
    raise


async def _warm_gpu_probe_cache() -> None:
    """Off-thread, exception-swallowing warm-up of gpu_probe's process-lifetime
    cache."""
    from app.core.gpu_probe import probe_gpu

    try:
        await asyncio.to_thread(probe_gpu)
    except Exception:
        log.warning("GPU probe warm-up failed -- will be probed lazily on first use", exc_info=True)


def _run_optional_step(
    phase: str, step_name: str, step: Callable[[], StepResult]
) -> StepResult | None:
    """Run a lifespan step the app is still useful without, in either half.

    A failure is logged at WARNING under ``phase`` and the lifespan carries on;
    what the step returned comes back, or ``None`` when it raised.
    """
    try:
        return step()
    except Exception:
        log.warning(
            "Backend %s: %s failed -- continuing without it", phase, step_name, exc_info=True
        )
        return None


async def _keep_the_dictation_being_recorded(app: FastAPI) -> None:
    """Write a dictation still recording at shutdown to disk as a failed dictation to try again.

    Its language is unknown, since the caller names it only when it stops, so it is detected.
    """
    recorder = app.state.recorder
    if not recorder.is_recording:
        return
    try:
        audio = await recorder.stop()
        app.state.jobs.keep_failed_dictation(audio, language="auto", mode=settings.stt.mode)
    except Exception:
        log.warning(
            "Backend shutdown: keeping the dictation being recorded failed -- it is lost",
            exc_info=True,
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    from app.preferences.user_settings import (
        get_user_settings,
        repair_scratch_output_dir,
        sync_to_runtime,
    )
    from app.transcripts import history

    log.info("Backend startup: version=%s", __version__)
    settings.audio.temp_dir.mkdir(parents=True, exist_ok=True)

    repaired_dir = _run_optional_step(
        "startup", "repairing the history location", repair_scratch_output_dir
    )
    us = get_user_settings()
    history_dir = repaired_dir if repaired_dir is not None else Path(us.output_dir)

    def _open_history_store() -> Path:
        history.bootstrap(history_dir)
        return history_dir

    opened_dir = _run_optional_step("startup", "opening the history store", _open_history_store)
    log.info(
        "History store: %s (%s)",
        history.history_path().parent,
        "open" if opened_dir is not None else "not open -- opens on the first request for it",
    )
    sync_to_runtime(us)
    from app.stt.local_setup import maybe_prewarm_local_at_startup
    _run_optional_step(
        "startup",
        "prewarming the local model",
        lambda: maybe_prewarm_local_at_startup(settings.stt),
    )
    tasks.spawn_background_task(_warm_gpu_probe_cache(), name="gpu-probe-warmup")
    from app.transcripts import vector_store
    tasks.spawn_background_task(vector_store.run_background_indexer(), name="vector-store-indexer")
    from app.audio.meeting_recorder import MeetingRecorder, leftover_recordings
    from app.audio.recorder import MicrophoneRecorder
    app.state.recorder = MicrophoneRecorder(settings.audio)
    meeting_recorder = _run_optional_step(
        "startup",
        "building the meeting recorder",
        lambda: MeetingRecorder(settings.audio),
    )
    if meeting_recorder is not None:
        app.state.meeting_recorder = meeting_recorder
    from app.pipeline.jobs import JobQueue, leftover_dictations, remove_leftover_files
    _run_optional_step(
        "startup",
        "removing files of jobs cut short by the last quit",
        lambda: remove_leftover_files(settings.audio.temp_dir),
    )
    app.state.jobs = JobQueue(settings.audio.temp_dir)
    _run_optional_step(
        "startup",
        "listing meetings the last run did not turn into text",
        lambda: app.state.jobs.add_leftover_meetings(leftover_recordings(settings.audio.temp_dir)),
    )
    _run_optional_step(
        "startup",
        "listing dictations the last run did not turn into text",
        lambda: app.state.jobs.add_leftover_dictations(
            leftover_dictations(settings.audio.temp_dir)
        ),
    )
    from app.transcripts import recordings
    unfinished = _run_optional_step(
        "startup",
        "finding recordings the last run did not compress",
        recordings.unfinished_entries,
    )
    if unfinished:
        app.state.jobs.finish_recordings(unfinished)
    from app.audio.meeting_recovery import interrupted_meetings, rebuild_interrupted_meetings
    interrupted = _run_optional_step(
        "startup",
        "finding meetings the last run cut off",
        lambda: interrupted_meetings(settings.audio.temp_dir),
    )
    if interrupted:
        tasks.spawn_background_task(
            rebuild_interrupted_meetings(
                settings.audio, interrupted, app.state.jobs.add_cut_off_meetings
            ),
            name="meeting-recovery",
        )
    yield
    await _keep_the_dictation_being_recorded(app)
    log.info("Backend shutdown: draining background tasks")
    from app.stt.local_setup import peek_active_load
    try:
        await tasks.cancel_all(extra=[peek_active_load()])
    finally:
        log.info("Backend shutdown: releasing model caches")
        from app.embeddings import clear_cache as clear_embeddings
        from app.stt.routing import clear_cache as clear_stt
        release_steps: list[tuple[str, Callable[[], object]]] = [
            ("releasing the STT cache", clear_stt),
            ("releasing the embeddings cache", clear_embeddings),
            ("releasing the audio recorder", lambda: app.state.recorder.cleanup()),
        ]
        if hasattr(app.state, "meeting_recorder"):
            release_steps.append(
                ("releasing the meeting recorder", lambda: app.state.meeting_recorder.cleanup())
            )
        for step_name, step in release_steps:
            _run_optional_step("shutdown", step_name, step)


app = FastAPI(
    title="JustSay Backend",
    version=__version__,
    lifespan=lifespan,
)

register_error_handlers(app)

app.add_middleware(LaunchTokenMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "tauri://localhost",
        "https://tauri.localhost",
        "http://tauri.localhost",
        "http://localhost",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_hosts)

app.include_router(api_router)
app.include_router(settings_router)
app.include_router(scratch_router)
app.include_router(history_router)
app.include_router(insights_router)
app.include_router(words_router)
app.include_router(stt_router, prefix="/stt", tags=["STT"])
app.include_router(audio_router, prefix="/audio", tags=["Audio"])
app.include_router(pipeline_router, prefix="/pipeline", tags=["Pipeline"])
app.include_router(jobs_router, prefix="/jobs", tags=["Jobs"])


def _report_selftest(check: Callable[[], tuple[bool, str]]) -> NoReturn:
    """Print a selftest's verdict and exit 0 on pass, 1 on fail.

    Never returns: the release step reads the exit code.
    """
    ok, message = check()
    print("OK" if ok else f"FAIL: {message}")
    sys.exit(0 if ok else 1)


def _lead_own_process_group() -> None:
    """Make the frozen macOS sidecar the leader of its own process group.

    The shell ends that group, which reaches the local engine and the audio tap.
    """
    if sys.platform == "darwin" and is_frozen_build():
        os.setpgid(0, 0)


def _cli() -> None:
    """Entrypoint used by the PyInstaller-frozen sidecar.

    Accepts ``--host`` and ``--port`` so the Tauri shell can pin the bind address
    without depending on the dev-mode `python -m uvicorn` invocation.
    """
    import argparse

    import uvicorn

    _lead_own_process_group()
    parser = argparse.ArgumentParser(prog="justsay-backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=settings.port)
    parser.add_argument("--log-level", default="warning")
    parser.add_argument(
        "--selftest-sqlite-vec",
        action="store_true",
        help=(
            "Verify the bundled SQLite is new enough for row-value history "
            "paging, that its planner seeks the composite index for a cursored "
            "page rather than walking it, and that the sqlite-vec extension "
            "loads and a KNN query works — against the actual frozen sidecar "
            "binary, then exit. Every check runs and all failures are reported. "
            "Used by release.yml as a permanent CI gate — see ADR 001."
        ),
    )
    parser.add_argument(
        "--selftest-ten-vad",
        action="store_true",
        help=(
            "Verify the neural silence gate is live in this build — that the "
            "TEN VAD library resolves, loads through ctypes, and returns a "
            "verdict on a synthetic probe clip — against the actual frozen "
            "sidecar binary, then exit. Every VAD failure path fails open to "
            "the energy guard, so a bundled-but-unloadable library is silent "
            "at runtime; this is what makes it loud. Used by release.yml as a "
            "permanent CI gate on both platform legs — see ADR 070."
        ),
    )
    parser.add_argument(
        "--selftest-psutil",
        action="store_true",
        help=(
            "Verify psutil is live in this build — that it imports, reads this "
            "process's resident set size, and came from this bundle — then exit "
            "(ADR 088)."
        ),
    )
    parser.add_argument(
        "--selftest-ffmpeg",
        action="store_true",
        help=(
            "Verify FFmpeg (PyAV) is live in this build — that an AAC M4A made "
            "on the spot decodes to a 16 kHz mono WAV, the path every M4A, AAC "
            "and WebM file takes to be cut into pieces — then exit."
        ),
    )
    args = parser.parse_args()

    if args.selftest_ffmpeg:
        from app.core.audio_formats import ffmpeg_selftest

        _report_selftest(ffmpeg_selftest)

    if args.selftest_ten_vad:
        from app.audio import vad

        _report_selftest(vad.selftest)

    if args.selftest_sqlite_vec:
        from app.transcripts import vector_store

        _report_selftest(vector_store.selftest)

    if args.selftest_psutil:
        from app.stt.local_setup import psutil_selftest

        _report_selftest(psutil_selftest)

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level,
        timeout_graceful_shutdown=SHUTDOWN_CONNECTION_DRAIN_SECONDS,
    )


if __name__ == "__main__":
    _cli()

"""FastAPI server exposing transcription as an SSE event stream.

POST /transcribe with an audio file (multipart/form-data field `file`; WAV,
or any format soundfile/libsndfile can read — mp3, flac, ogg, m4a, …) returns
`text/event-stream`. Each event's data is a JSON dict tagged by `type`:
`start` / `end` note events (same shape as `muscriptor.main._event_to_dict`),
`progress` chunk anchors (`{completed, total}`), and a final
`transcription_complete` event carrying the base64-encoded .mid file (`data`)
plus the detected `beat_grid`
(`{bpm, beats_per_bar, first_downbeat, onset_delay, beat_subdivision, steady,
beats}`, or null if no beats were found). `steady` says whether the tracked
`beats` fit the constant `bpm`; when not, the MIDI follows them with a tempo
map. `onset_delay` is how late the streamed note times are against those
beats: the MIDI has it taken out already, an SSE consumer has to subtract it.

The transcription runs as a server-side job that outlives the connection: the
response carries its id in the `X-Job-Id` header, and a client whose stream
dropped (a proxy timeout, a laptop that went to sleep) picks it up again with
GET /transcribe/{job_id}/events?from=N, N being the number of events it already
has. That stream ends with `transcription_cancelled` if the job was stopped, and
either stream with `transcription_failed` (`detail`) if the model raised. A job
nobody is listening to is cancelled after `orphan_grace_s`; POST
/transcribe/{job_id}/cancel stops one right away. Finished jobs are kept for an
hour. When a stream sits idle it carries `: keepalive` comment lines.

POST /export takes JSON instead: the streamed notes, that `beat_grid`, and
`options` (`muscriptor.utils.midi.ExportOptions`: tempo/meter/downbeat
corrections, quantization, gap filling), and returns the .mid written with
them. It runs no model, so the UI can re-export as the user changes options.

POST /transcribe/midi takes the same upload but blocks until transcription
completes and returns the raw `audio/midi` bytes directly (no SSE, no
base64), with a `Content-Disposition: attachment` header. Audio longer than
15 minutes is rejected with 413.

POST /sheets takes a MIDI upload instead of audio (a quantized one from
/export, with `quantized=true`) and returns every file
`muscriptor.utils.sheets.write_sheets` engraves from it — MusicXML, the full
score, one PDF per instrument — as a single uncompressed zip. It needs
MuseScore 4+ on the server, and answers 503 when there is none.
"""

import asyncio
import base64
import dataclasses
import io
import json
import logging
import os
import tempfile
import threading
import time
import uuid
import wave
import zipfile
from pathlib import Path
from typing import Annotated, AsyncIterator, Callable, Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from muscriptor.events import NoteEndEvent, NoteStartEvent, ProgressEvent
from muscriptor.soundfonts import SF3_URL
from muscriptor.tokenizer.mt3 import MT3_FULL_PLUS_GROUP_NAMES
from muscriptor.transcription_model import TranscriptionModel
from muscriptor.utils.audio import _read_non_wav_file, _read_wav_file
from muscriptor.utils.beats import BeatDetectionError, BeatGrid, TempoDetection
from muscriptor.utils.download import download_if_necessary
from muscriptor.utils.midi import ExportOptions
from muscriptor.utils.sheets import (
    MuseScoreError,
    MuseScoreNotFoundError,
    write_sheets,
)


def _make_release_once(lock: threading.Lock):
    """Return a callable that releases `lock` at most once.

    Safe to call from multiple cleanup paths (generator finally + response
    background task), possibly from different threads, without risking a
    double-release RuntimeError.
    """
    guard = threading.Lock()
    released = False

    def release():
        nonlocal released
        with guard:
            if released:
                return
            released = True
        lock.release()

    return release


# Longest audio /transcribe and /transcribe/midi accept. Memory grows with the
# length of the audio: replicas handling hour-long uploads reached 55-60 GB and
# starved their node.
_MAX_TRANSCRIBE_DURATION_S = 15 * 60


def _check_duration(wav: torch.Tensor, sr: int) -> None:
    """Reject audio over _MAX_TRANSCRIBE_DURATION_S with a 413."""
    duration_s = wav.shape[-1] / sr
    if duration_s > _MAX_TRANSCRIBE_DURATION_S:
        raise HTTPException(
            status_code=413,
            detail=(
                f"audio file is {duration_s / 60:.1f} minutes long; "
                f"the limit is {_MAX_TRANSCRIBE_DURATION_S // 60:.0f} minutes"
            ),
        )


logger = logging.getLogger(__name__)

# How long a /transcribe job nobody is listening to keeps running before it is
# cancelled. Long enough to ride out a dropped connection or a short sleep,
# short enough that a closed tab doesn't hold the transcription lock for the
# rest of a long file.
DEFAULT_ORPHAN_GRACE_S = 300.0
# A job's own response starts listening a moment after its worker starts, so
# even a grace of 0 ("stop as soon as the client is gone") waits this long.
_MIN_ORPHAN_GRACE_S = 2.0
# How long a finished job's events stay available to a client that comes back.
_JOB_RETENTION_S = 60 * 60
_MAX_RETAINED_JOBS = 8
# An idle event stream says so this often, so that proxies with an idle timeout
# keep it open and a dead connection is noticed.
_KEEPALIVE_S = 15.0


class TranscriptionJob:
    """One /transcribe run: its events so far, and who is listening.

    The worker thread appends the SSE payloads as it produces them; any number
    of streams (the original response, later resumes) read them back from
    whatever position they are at. Nothing here is tied to a connection, which
    is the point: the notes survive the stream that was carrying them.
    """

    def __init__(self, client_id: str | None, cancel: threading.Event):
        self.id = uuid.uuid4().hex
        self.client_id = client_id
        self.cancel = cancel
        # None while running, then "complete", "cancelled" or "failed".
        self.outcome: str | None = None
        self.finished_at: float | None = None
        self._payloads: list[str] = []
        self._changed = threading.Condition()
        self._listeners = 0
        self._unheard_since = time.monotonic()

    def append(self, payload: str) -> None:
        with self._changed:
            self._payloads.append(payload)
            self._changed.notify_all()

    def finish(self, outcome: str) -> None:
        with self._changed:
            self.outcome = outcome
            self.finished_at = time.monotonic()
            self._changed.notify_all()

    def wait(self, position: int, timeout: float) -> tuple[list[str], str | None]:
        """The payloads from `position` on, waiting up to `timeout` for one (or
        for the job to end), and the job's outcome."""
        with self._changed:
            if len(self._payloads) <= position and self.outcome is None:
                self._changed.wait(timeout)
            return self._payloads[position:], self.outcome

    def attach(self) -> None:
        with self._changed:
            self._listeners += 1

    def detach(self) -> None:
        with self._changed:
            self._listeners -= 1
            self._unheard_since = time.monotonic()

    def unheard_for(self) -> float:
        """Seconds since the last listener left; 0 while there is one."""
        with self._changed:
            if self._listeners > 0:
                return 0.0
            return time.monotonic() - self._unheard_since


SHEETS_ZIP_NAME = "sheets.zip"


def engrave_to_zip(midi_bytes: bytes, quantized: bool = False) -> bytes:
    """Engrave `midi_bytes` and pack everything written into one zip.

    Runs `write_sheets` into a scratch directory that is thrown away once the
    archive is built, so the server keeps nothing on disk between requests.
    Member names are the bare filenames — the directory layout documented under
    "Sheet music" in the README, flattened by one level.

    Stored, not deflated: the client unpacks this archive in the browser to
    offer the files one at a time, and all but the MusicXML are PDFs, which
    carry compression of their own.
    """
    with tempfile.TemporaryDirectory(prefix="muscriptor-sheets-") as tmp:
        written = write_sheets(midi_bytes, Path(tmp), quantized=quantized)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as archive:
            for path in written:
                archive.write(path, arcname=path.name)
        return buf.getvalue()


class ExportNote(BaseModel):
    """A note as /transcribe streamed it: times not yet moved by `onset_delay`."""

    instrument: str
    pitch: int = Field(ge=0, le=127)
    start: float
    end: float


class ExportGrid(BaseModel):
    """The `beat_grid` /transcribe sent, passed back as it came."""

    bpm: float = Field(gt=0)
    beats_per_bar: int | None = None
    first_downbeat: float = 0.0
    onset_delay: float = 0.0
    beat_subdivision: int | None = None
    steady: bool = True
    beats: list[float] | None = None


class ExportSettings(BaseModel):
    """`ExportOptions`, with the bounds a client could get wrong."""

    bpm: float | None = Field(default=None, ge=20, le=400)
    beats_per_bar: int | None = Field(default=None, ge=1, le=32)
    first_downbeat: float | None = None
    tempo_map: bool | None = None
    beat_scale: Literal[0.25, 0.5, 1, 2, 4] = 1
    quantize: bool = False
    subdivision: int | None = Field(default=None, ge=1, le=32)
    strength: float = Field(default=1.0, ge=0, le=1)
    fill_gaps: float = Field(default=0.0, ge=0, le=16)
    trim_leading_bars: bool = False


class ExportRequest(BaseModel):
    notes: list[ExportNote]
    beat_grid: ExportGrid | None = None
    options: ExportSettings = ExportSettings()


def export_events(notes: list[ExportNote]) -> list[NoteStartEvent | NoteEndEvent]:
    """`notes` as the event stream `events_to_midi_bytes` reassembles them from."""
    events: list[NoteStartEvent | NoteEndEvent] = []
    for index, note in enumerate(notes):
        start = NoteStartEvent(
            pitch=note.pitch,
            start_time=note.start,
            index=index,
            instrument=note.instrument,
        )
        events += [start, NoteEndEvent(end_time=note.end, start_event=start)]
    return events


def event_to_dict(ev: NoteStartEvent | NoteEndEvent) -> dict:
    if isinstance(ev, NoteStartEvent):
        return {"type": "start", **dataclasses.asdict(ev)}
    return {
        "type": "end",
        "end_time": ev.end_time,
        "start_event_index": ev.start_event_index,
    }


def create_app(
    model: TranscriptionModel,
    web_dir: str | Path | None = None,
    orphan_grace_s: float = DEFAULT_ORPHAN_GRACE_S,
) -> FastAPI:
    app = FastAPI(title="muscriptor")

    orphan_grace = max(orphan_grace_s, _MIN_ORPHAN_GRACE_S)
    # /transcribe jobs by id: the running one and the recently finished.
    jobs: dict[str, TranscriptionJob] = {}
    jobs_guard = threading.Lock()

    def register_job(job: TranscriptionJob) -> None:
        """Add `job`, forgetting finished ones that are old or over the cap."""
        now = time.monotonic()
        with jobs_guard:
            finished = sorted(
                (j for j in jobs.values() if j.finished_at is not None),
                key=lambda j: j.finished_at,
            )
            keep = max(0, _MAX_RETAINED_JOBS - 1)
            for index, old in enumerate(finished):
                expired = now - old.finished_at > _JOB_RETENTION_S
                if expired or index < len(finished) - keep:
                    del jobs[old.id]
            jobs[job.id] = job

    def find_job(job_id: str) -> TranscriptionJob:
        with jobs_guard:
            job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="no such transcription job")
        return job

    async def job_stream(
        job: TranscriptionJob, position: int, announce_cancel: bool
    ) -> AsyncIterator[str]:
        """`job`'s events from `position` on as SSE, until it ends.

        Being a listener is what keeps an unfinished job alive (see
        `orphan_grace_s`), so that is released however this stops — including
        the client going away mid-stream, which cancels this generator.
        """
        job.attach()
        try:
            while True:
                payloads, outcome = await asyncio.to_thread(
                    job.wait, position, _KEEPALIVE_S
                )
                for payload in payloads:
                    yield f"data: {payload}\n\n"
                position += len(payloads)
                if outcome is not None:
                    # Events appended between the wait and the job ending.
                    rest, _ = job.wait(position, 0)
                    for payload in rest:
                        yield f"data: {payload}\n\n"
                    if outcome == "cancelled" and announce_cancel:
                        payload = json.dumps({"type": "transcription_cancelled"})
                        yield f"data: {payload}\n\n"
                    return
                if not payloads:
                    yield ": keepalive\n\n"
        finally:
            job.detach()

    transcribe_lock = threading.Lock()
    # State of the run currently holding the lock (or the last one to have held
    # it), guarded by `cancel_guard`: its cancel event and the id of the client
    # that started it. A new /transcribe from the SAME client (a resubmit in
    # the same browser tab) sets the cancel event so the in-flight run stops at
    # its next event boundary instead of transcribing to completion for a client
    # that has moved on. A request from a DIFFERENT client never preempts — it
    # waits for the lock like any other contender, so two independent browser
    # windows don't kill each other's transcription. This scoping must be done
    # here rather than by watching the socket: browser aborts don't always reach
    # us (e.g. port forwards / proxies keep the upstream connection open after
    # the browser aborts), so a same-tab resubmit can't be detected as a
    # disconnect.
    cancel_guard = threading.Lock()
    current_cancel: threading.Event | None = None
    current_client: str | None = None
    # Bound on how long a same-client resubmit waits for the run it just
    # cancelled to unwind and release the lock. That run stops within one
    # chunk boundary, so this only needs to cover that latency — unlike
    # genuine cross-client contention, which now fails instantly instead of
    # sitting on the connection (see below).
    preempt_wait_s = 5.0

    async def acquire_transcribe_lock(
        client_id: str | None, cancellable: bool
    ) -> tuple[threading.Event | None, Callable[[], None]]:
        """Acquire the single-transcription lock, preempting only a run started
        by this same `client_id` (a resubmit): that run is signalled to stop
        and this call waits up to `preempt_wait_s` for it to release the lock.
        A different client — or an anonymous API caller with no id — never
        preempts and is never preempted; it gets an immediate 503 instead of
        waiting, so a caller retrying against another machine (e.g. behind a
        load balancer like Traefik) doesn't have to hold the connection open.

        Returns `(cancel, release)`: `cancel` is the new run's cancel event
        (`None` when `cancellable` is False, e.g. the blocking /transcribe/midi
        render, which can't be stopped mid-flight); `release` frees the lock at
        most once, from whichever cleanup path runs first.
        """
        nonlocal current_cancel, current_client
        deadline: float | None = None
        while True:
            with cancel_guard:
                # Re-check each iteration so that even a same-client run which
                # became "current" while we were already waiting (a resubmit
                # that beat us to the lock) gets cancelled too — the newest
                # request from a given client always wins.
                preempting = (
                    current_cancel is not None
                    and client_id is not None
                    and current_client == client_id
                )
                if preempting:
                    current_cancel.set()
            if not preempting:
                acquired = await asyncio.to_thread(transcribe_lock.acquire, False)
                if not acquired:
                    raise HTTPException(
                        status_code=503,
                        detail="server busy: another transcription is in progress",
                    )
                break
            if deadline is None:
                deadline = time.monotonic() + preempt_wait_s
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HTTPException(
                    status_code=503,
                    detail="server busy: another transcription is in progress",
                )
            acquired = await asyncio.to_thread(
                transcribe_lock.acquire, True, min(0.1, remaining)
            )
            if acquired:
                break
        cancel = threading.Event() if cancellable else None
        with cancel_guard:
            current_cancel = cancel
            current_client = client_id
        return cancel, _make_release_once(transcribe_lock)

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/instruments")
    async def list_instruments():
        return {"instruments": list(MT3_FULL_PLUS_GROUP_NAMES.keys())}

    @app.get("/soundfonts/MuseScore_General.sf3")
    async def soundfont() -> FileResponse:
        """Compressed soundfont for the web UI's in-browser synthesizer.

        Fetched from SF3_URL on first request (in a worker thread, so the
        event loop keeps serving) and cached locally.
        """
        path = await asyncio.to_thread(download_if_necessary, SF3_URL)
        return FileResponse(path, media_type="application/octet-stream")

    @app.post("/transcribe")
    async def transcribe(
        file: Annotated[UploadFile, File()],
        instruments: Annotated[list[str], Form(default_factory=list)],
        # "true" fails loudly on tempo detection errors, "false" doesn't even try
        detect_tempo: Annotated[TempoDetection, Form()] = "best-effort",
        x_client_id: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        data = await file.read()
        # PCM WAV goes through the stdlib reader (keeps WAV decoding byte-for-byte
        # identical to the CLI); anything that isn't a readable WAV (mp3, flac,
        # ogg, m4a, …) falls back to soundfile/libsndfile. A genuinely
        # undecodable upload (corrupt/truncated file, or a format libsndfile
        # can't read) is the client's fault, so report it as a 400 rather than
        # letting it surface as a 500.
        try:
            wav, sr = _read_wav_file(io.BytesIO(data))
        except (wave.Error, EOFError):
            try:
                wav, sr = _read_non_wav_file(io.BytesIO(data))
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"could not decode audio file '{file.filename}': {e}",
                ) from e

        _check_duration(wav, sr)

        unknown = [n for n in instruments if n not in MT3_FULL_PLUS_GROUP_NAMES]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"unknown instrument name(s): {', '.join(unknown)}",
            )

        # Acquire the single-transcription lock, preempting only a resubmit from
        # this same client (see acquire_transcribe_lock). The job's worker
        # thread holds it for as long as it transcribes and releases it when it
        # stops, whether or not anyone is still connected.
        cancel, release_lock = await acquire_transcribe_lock(
            x_client_id, cancellable=True
        )
        job = TranscriptionJob(x_client_id, cancel)

        def run():
            outcome = "failed"
            try:
                events: list[NoteStartEvent | NoteEndEvent] = []

                def stopped() -> bool:
                    # A newer request from the same client preempted this run,
                    # it was cancelled outright, or nobody has been listening
                    # for too long.
                    unheard_s = job.unheard_for()
                    if not cancel.is_set() and unheard_s > orphan_grace:
                        logger.info(
                            "job %s: nobody listening for %.0f s, cancelling",
                            job.id,
                            unheard_s,
                        )
                        cancel.set()
                    return cancel.is_set()

                # batch_size=1 so each chunk's notes stream out as soon as it is
                # generated, instead of waiting for a whole batch of chunks.
                # no_eos_is_ok=True so one runaway chunk that never emits EOS only
                # warns (and keeps its notes) instead of aborting the whole stream.
                for ev in model.transcribe(
                    (wav, sr),
                    instruments=instruments or None,
                    batch_size=1,
                    no_eos_is_ok=True,
                ):
                    # Stop generating (closing the model.transcribe generator)
                    # and release the lock via the finally, at most one chunk
                    # after the signal.
                    if stopped():
                        outcome = "cancelled"
                        return
                    if isinstance(ev, ProgressEvent):
                        # Coarse chunk-completion anchor — forward it but keep it
                        # out of the note list the MIDI file is built from.
                        job.append(
                            json.dumps(
                                {
                                    "type": "progress",
                                    "completed": ev.completed,
                                    "total": ev.total,
                                }
                            )
                        )
                        continue
                    events.append(ev)
                    job.append(json.dumps(event_to_dict(ev)))
                # All notes streamed — build the MIDI file in memory (reusing the
                # exact `muscriptor transcribe` logic) and send it as a final event
                # with the bytes base64-encoded.
                if stopped():
                    outcome = "cancelled"
                    return
                # Detect tempo/meter only now: it costs a few seconds of CPU and
                # nothing before this point needs it, so the notes stream first.
                grid = model.detect_beat_grid_for((wav, sr), detect_tempo)
                # Measure the onset lag up here rather than leaving it to the MIDI
                # writing, since the UI has to be told the very same number to move
                # the notes it already drew.
                if grid:
                    grid = grid.with_onset_delay(
                        [
                            ev.start_time
                            for ev in events
                            if isinstance(ev, NoteStartEvent)
                        ]
                    )
                midi_bytes = model.events_to_midi_bytes(iter(events), beat_grid=grid)
                midi_b64 = base64.b64encode(midi_bytes).decode("ascii")
                # The grid rides along so the UI can draw bar lines instead of a
                # fixed seconds grid; null when no tempo was detected.
                job.append(
                    json.dumps(
                        {
                            "type": "transcription_complete",
                            "data": midi_b64,
                            # Only the fields the UI draws with; `grid.beats` is an
                            # ndarray and not JSON-serializable anyway.
                            "beat_grid": {
                                "bpm": grid.bpm,
                                "beats_per_bar": grid.beats_per_bar,
                                "first_downbeat": grid.first_downbeat,
                                # Seconds the streamed note times sit late against
                                # the beats; the MIDI already has it taken out, the
                                # UI has to subtract it from the notes it drew.
                                "onset_delay": grid.onset_delay,
                                # What /export quantizes to unless told otherwise.
                                "beat_subdivision": grid.beat_subdivision,
                                "steady": grid.steady,
                                # For the UI to draw bar lines that follow them, and
                                # to send back to /export.
                                "beats": None
                                if grid.beats is None
                                else [round(float(b), 3) for b in grid.beats],
                            }
                            if grid
                            else None,
                        }
                    )
                )
                outcome = "complete"
            except Exception as e:
                # Nobody is waiting on this thread to hear it raise: say so in
                # the stream, which keeps the notes that came before it usable.
                logger.exception("job %s: transcription failed", job.id)
                job.append(
                    json.dumps({"type": "transcription_failed", "detail": str(e)})
                )
            finally:
                job.finish(outcome)
                release_lock()

        register_job(job)
        try:
            threading.Thread(
                target=run, name=f"transcribe-{job.id[:8]}", daemon=True
            ).start()
        except BaseException:
            job.finish("failed")
            release_lock()
            raise

        return StreamingResponse(
            # A cancelled run's own stream just ends, as it always has; it is
            # the client coming back for a job that needs telling it stopped.
            job_stream(job, 0, announce_cancel=False),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
                "X-Job-Id": job.id,
            },
        )

    @app.get("/transcribe/{job_id}/events")
    async def transcribe_events(
        job_id: str,
        from_: Annotated[int, Query(alias="from", ge=0)] = 0,
    ) -> StreamingResponse:
        """Pick a /transcribe job's event stream up again from event `from`.

        For a client whose stream dropped: the job kept running, and this
        replays what it missed and carries on live. 404 once the job is
        forgotten (an hour after it ended, or a server restart).
        """
        job = find_job(job_id)
        return StreamingResponse(
            job_stream(job, from_, announce_cancel=True),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/transcribe/{job_id}/cancel")
    async def transcribe_cancel(job_id: str) -> dict:
        """Stop a /transcribe job that is still running (a no-op otherwise)."""
        job = find_job(job_id)
        job.cancel.set()
        return {"status": "ok"}

    @app.post("/transcribe/midi")
    async def transcribe_midi(
        file: Annotated[UploadFile, File()],
        instruments: Annotated[list[str], Form(default_factory=list)],
        # "true" fails loudly on tempo detection errors, "false" doesn't even try
        detect_tempo: Annotated[TempoDetection, Form()] = "best-effort",
        x_client_id: Annotated[str | None, Header()] = None,
    ) -> Response:
        """Transcribe an audio file and return the .mid file directly.

        Unlike /transcribe, this blocks until transcription finishes and
        returns the raw MIDI bytes (no SSE, no base64) with a
        Content-Disposition header, so a plain HTTP client can save the
        response straight to disk.
        """
        data = await file.read()
        try:
            wav, sr = _read_wav_file(io.BytesIO(data))
        except (wave.Error, EOFError):
            try:
                wav, sr = _read_non_wav_file(io.BytesIO(data))
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"could not decode audio file '{file.filename}': {e}",
                ) from e

        _check_duration(wav, sr)

        unknown = [n for n in instruments if n not in MT3_FULL_PLUS_GROUP_NAMES]
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"unknown instrument name(s): {', '.join(unknown)}",
            )

        # Same mutual exclusion as /transcribe, via the shared helper. This run
        # is not cancellable (it doesn't stream, so there's nothing to stop
        # mid-flight); cancellable=False records that, so nothing tries to
        # preempt a blocking MIDI render. A non-browser API caller sends no
        # client id and so neither preempts nor is preempted — it just waits for
        # the lock like any other contender.
        _cancel, release_lock = await acquire_transcribe_lock(
            x_client_id, cancellable=False
        )
        try:
            midi_bytes, _ = await asyncio.to_thread(
                model.transcribe_and_postprocess,
                (wav, sr),
                instruments=instruments or None,
                detect_tempo=detect_tempo,
            )
        except BeatDetectionError as e:
            # Only reachable with detect_tempo=true, where the caller wants an error
            # if tempo detection fails.
            raise HTTPException(status_code=422, detail=str(e)) from e
        finally:
            release_lock()

        return Response(
            content=midi_bytes,
            media_type="audio/midi",
            headers={"Content-Disposition": 'attachment; filename="result.mid"'},
        )

    @app.post("/export")
    async def export(request: ExportRequest) -> Response:
        """Write the notes /transcribe streamed as MIDI, with export options.

        No model and no lock: this only rebuilds the file, so it is cheap
        enough to call on every download.
        """
        unknown = sorted(
            {n.instrument for n in request.notes} - MT3_FULL_PLUS_GROUP_NAMES.keys()
        )
        if unknown:
            raise HTTPException(
                status_code=400,
                detail=f"unknown instrument name(s): {', '.join(unknown)}",
            )
        grid = None
        if request.beat_grid is not None:
            fields = request.beat_grid.model_dump()
            beats = fields.pop("beats")
            grid = BeatGrid(
                **fields, beats=None if beats is None else np.asarray(beats)
            )
        midi_bytes = await asyncio.to_thread(
            model.events_to_midi_bytes,
            iter(export_events(request.notes)),
            beat_grid=grid,
            export=ExportOptions(**request.options.model_dump()),
        )
        return Response(content=midi_bytes, media_type="audio/midi")

    @app.post("/auralize")
    async def auralize(
        midi: Annotated[UploadFile, File()],
        audio: Annotated[UploadFile | None, File()] = None,
        mode: Annotated[str, Form()] = "mix",
    ):
        """Render a transcription as WAV.

        mode="mix": stereo, original audio (L) + FluidSynth synthesis (R);
        requires the `audio` upload. mode="synth": mono, just the synthesis.
        """
        from muscriptor.utils.auralization import auralize as do_auralize
        from muscriptor.utils.auralization import synthesize

        if mode not in ("mix", "synth"):
            raise HTTPException(status_code=400, detail=f"unknown mode: {mode!r}")
        if mode == "mix" and audio is None:
            raise HTTPException(
                status_code=400, detail="mode='mix' requires an audio file"
            )

        midi_data = await midi.read()
        tmp_paths: list[str] = []

        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp_midi:
            tmp_midi.write(midi_data)
            midi_tmp = tmp_midi.name
            tmp_paths.append(midi_tmp)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_out:
            out_tmp = tmp_out.name
            tmp_paths.append(out_tmp)

        try:
            if mode == "synth":
                synthesize(midi_path=midi_tmp, output_path=out_tmp)
            else:
                audio_data = await audio.read()
                suffix = Path(audio.filename or "audio.wav").suffix.lower() or ".wav"
                with tempfile.NamedTemporaryFile(
                    suffix=suffix, delete=False
                ) as tmp_audio:
                    tmp_audio.write(audio_data)
                    tmp_paths.append(tmp_audio.name)
                do_auralize(
                    midi_path=midi_tmp,
                    original_audio_path=tmp_audio.name,
                    output_path=out_tmp,
                )
            with open(out_tmp, "rb") as f:
                wav_bytes = f.read()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            for p in tmp_paths:
                if os.path.exists(p):
                    os.unlink(p)

        return Response(content=wav_bytes, media_type="audio/wav")

    @app.post("/sheets")
    async def sheets(
        midi: Annotated[UploadFile, File()],
        quantized: Annotated[bool, Form()] = False,
    ) -> Response:
        """Engrave a MIDI file as sheet music, returned as one zip.

        The whole set is rendered in one go — MuseScore is slow enough that a
        round trip per file would be worse — so the caller gets every PDF, the
        MusicXML and the MIDI in a single uncompressed archive and picks from it
        locally. Requires MuseScore 4+ on the server (503 without it).

        `quantized` says the upload is already snapped to a beat grid — a
        quantized MIDI from /export — which is what the notation should be
        engraved from. Without it the engraving keeps the timing jitter, so this
        does not quantize anything itself.
        """
        midi_bytes = await midi.read()

        try:
            zip_bytes = await asyncio.to_thread(engrave_to_zip, midi_bytes, quantized)
        except MuseScoreNotFoundError as e:
            # A deployment problem, not a bad request: the same 503 the UI
            # already knows how to report, with the install hint as its detail.
            raise HTTPException(status_code=503, detail=str(e)) from e
        except MuseScoreError as e:
            # MuseScore ran but wrote nothing usable — most often because the
            # upload wasn't a MIDI file it could import.
            raise HTTPException(status_code=500, detail=str(e)) from e

        return Response(
            content=zip_bytes,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{SHEETS_ZIP_NAME}"'
            },
        )

    if web_dir is not None:
        web_path = Path(web_dir)
        if web_path.is_dir():
            app.mount("/", StaticFiles(directory=web_path, html=True), name="web")

    return app

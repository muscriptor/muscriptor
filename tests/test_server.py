"""Hermetic tests for the FastAPI transcription server.

Uses a fake transcriber so no weights / audio decoding is required.
"""

import base64
import contextlib
import io
import json
import threading
import time
import wave
import zipfile
from pathlib import Path
from unittest.mock import create_autospec

import httpx
import numpy as np
import pytest
import uvicorn
from mido import MidiFile
from fastapi.testclient import TestClient

import muscriptor.server as server_module
from muscriptor.events import NoteEndEvent, NoteStartEvent, ProgressEvent
from muscriptor.server import create_app, event_to_dict
from muscriptor.transcription_model import TranscriptionModel
from muscriptor.utils.beats import BeatGrid
from muscriptor.utils.midi import ExportOptions
from muscriptor.utils.sheets import MuseScoreError, MuseScoreNotFoundError

FAKE_MIDI = b"FAKE_MIDI_BYTES"


def make_model(events=(), midi=FAKE_MIDI):
    """A mock standing in for TranscriptionModel.

    Autospec'd against the real class so the mock fakes isinstance and keeps
    method signatures in sync with what the server calls — but no weights or
    audio decoding are loaded.
    """
    model = create_autospec(TranscriptionModel, instance=True)
    model.transcribe.return_value = list(events)
    model.events_to_midi_bytes.return_value = midi
    model.transcribe_and_postprocess.return_value = (midi, None)
    # No tempo by default; tests that care set a real BeatGrid.
    model.detect_beat_grid_for.return_value = None
    return model


def _wav_bytes(tmp_path: Path) -> bytes:
    """Write a tiny silent WAV so the upload payload is a real file."""
    p = tmp_path / "silent.wav"
    with wave.open(str(p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)
    return p.read_bytes()


def _flac_bytes(sample_rate: int = 22050, n_frames: int = 1600) -> bytes:
    """Encode a tiny silent mono FLAC in memory via soundfile (non-WAV path)."""
    import io

    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(n_frames, dtype="float32"), sample_rate, format="FLAC")
    return buf.getvalue()


def _parse_sse(body: str) -> list[dict]:
    """Parse SSE `data: <json>` lines into a list of dicts."""
    out: list[dict] = []
    for chunk in body.split("\n\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        assert chunk.startswith("data: "), f"unexpected SSE chunk: {chunk!r}"
        out.append(json.loads(chunk[len("data: ") :]))
    return out


def test_event_to_dict_start_and_end():
    start = NoteStartEvent(pitch=60, start_time=0.5, index=0, instrument="piano")
    end = NoteEndEvent(end_time=1.5, start_event=start)
    assert event_to_dict(start) == {
        "type": "start",
        "pitch": 60,
        "start_time": 0.5,
        "index": 0,
        "instrument": "piano",
    }
    assert event_to_dict(end) == {
        "type": "end",
        "end_time": 1.5,
        "start_event_index": 0,
    }


def test_transcribe_streams_sse_events(tmp_path):
    s0 = NoteStartEvent(pitch=60, start_time=0.0, index=0, instrument="piano")
    s1 = NoteStartEvent(pitch=64, start_time=0.1, index=1, instrument="guitar")
    events = [
        s0,
        NoteEndEvent(end_time=0.5, start_event=s0),
        s1,
        NoteEndEvent(end_time=0.6, start_event=s1),
    ]
    model = make_model(events)
    client = TestClient(create_app(model))

    payload = _wav_bytes(tmp_path)
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", payload, "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    parsed = _parse_sse(resp.text)
    # Note events, then a trailing base64-encoded MIDI event.
    assert parsed[:-1] == [event_to_dict(e) for e in events]
    assert parsed[-1] == {
        "type": "transcription_complete",
        "data": base64.b64encode(FAKE_MIDI).decode("ascii"),
        # FAKE_MIDI is not real MIDI and there is no grid, so nothing to snap.
        "beat_grid": None,
    }
    assert model.transcribe.call_count == 1


def test_transcribe_sends_beat_grid(tmp_path):
    """The detected grid rides along with the final MIDI event, for the UI's bar lines."""
    model = make_model()
    model.detect_beat_grid_for.return_value = BeatGrid(
        bpm=123.5,
        beats_per_bar=4,
        first_downbeat=0.75,
        beats=np.array([0.75, 1.24]),
    )
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    assert _parse_sse(resp.text)[-1]["beat_grid"] == {
        "bpm": 123.5,
        "beats_per_bar": 4,
        "first_downbeat": 0.75,
        # Two beats and a handful of notes are far too little to measure a lag
        # from, so the UI is told to shift its notes by nothing.
        "onset_delay": 0.0,
        "beat_subdivision": None,
        "steady": True,
        # The tracked beats, for bar lines that follow a wandering tempo.
        "beats": [0.75, 1.24],
    }


def test_transcribe_forwards_progress(tmp_path):
    s0 = NoteStartEvent(pitch=60, start_time=0.0, index=0, instrument="piano")
    events = [
        ProgressEvent(completed=0, total=2),
        s0,
        NoteEndEvent(end_time=0.5, start_event=s0),
        ProgressEvent(completed=1, total=2),
        ProgressEvent(completed=2, total=2),
    ]
    model = make_model(events)
    client = TestClient(create_app(model))

    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    parsed = _parse_sse(resp.text)

    # Progress events surface as their own SSE type, interleaved with notes.
    assert {"type": "progress", "completed": 0, "total": 2} in parsed
    assert {"type": "progress", "completed": 2, "total": 2} in parsed
    # ...but are kept out of the note list the MIDI file is built from.
    (built,) = model.events_to_midi_bytes.call_args.args
    assert all(not isinstance(e, ProgressEvent) for e in built)


def test_transcribe_empty_stream(tmp_path):
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    # No notes, but the trailing MIDI event is still emitted.
    assert _parse_sse(resp.text) == [
        {
            "type": "transcription_complete",
            "data": base64.b64encode(FAKE_MIDI).decode("ascii"),
            "beat_grid": None,
        }
    ]


def test_transcribe_missing_file():
    client = TestClient(create_app(make_model()))
    resp = client.post("/transcribe")
    assert resp.status_code == 422


def test_transcribe_passes_tensor_not_path(tmp_path):
    """Server must hand the model an in-memory (tensor, sr) tuple — no disk."""
    import torch

    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    audio = model.transcribe.call_args.args[0]
    assert isinstance(audio, tuple)
    tensor, sr = audio
    assert isinstance(tensor, torch.Tensor)
    assert sr == 16000
    assert tensor.shape[-1] == 1600  # samples we wrote


def test_transcribe_rejects_invalid_wav():
    # An undecodable upload is the client's fault: the endpoint reports 400.
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe",
        files={"file": ("garbage.wav", b"not a wav at all", "audio/wav")},
    )
    assert resp.status_code == 400


def test_transcribe_accepts_non_wav_audio():
    """A non-WAV upload (FLAC) decodes via soundfile and reaches the model."""
    import torch

    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("clip.flac", _flac_bytes(sample_rate=22050), "audio/flac")},
    )
    assert resp.status_code == 200
    audio = model.transcribe.call_args.args[0]
    assert isinstance(audio, tuple)
    tensor, sr = audio
    assert isinstance(tensor, torch.Tensor)
    # Decoded by soundfile, not resampled by the server — sample rate preserved.
    assert sr == 22050
    assert tensor.shape[-1] == 1600


def test_transcribe_rejects_undecodable_file():
    """Bytes that are neither WAV nor anything libsndfile reads → 400."""
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe",
        files={"file": ("mystery.mp3", b"\x00\x01 not audio \x02\x03", "audio/mpeg")},
    )
    assert resp.status_code == 400


def test_transcribe_passes_instruments(tmp_path):
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
        data={"instruments": ["violin", "drums"]},
    )
    assert resp.status_code == 200
    assert model.transcribe.call_args.kwargs["instruments"] == ["violin", "drums"]


def test_transcribe_midi_returns_bytes_with_headers(tmp_path):
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe/midi",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/midi"
    assert resp.headers["content-disposition"] == 'attachment; filename="result.mid"'
    assert resp.content == FAKE_MIDI


def test_transcribe_midi_passes_tensor_and_instruments(tmp_path):
    import torch

    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/transcribe/midi",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
        data={"instruments": ["violin", "drums"]},
    )
    assert resp.status_code == 200
    (audio,) = model.transcribe_and_postprocess.call_args.args
    assert model.transcribe_and_postprocess.call_args.kwargs["instruments"] == [
        "violin",
        "drums",
    ]
    tensor, sr = audio
    assert isinstance(tensor, torch.Tensor)
    assert sr == 16000
    assert tensor.shape[-1] == 1600


def test_transcribe_midi_rejects_invalid_wav():
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe/midi",
        files={"file": ("garbage.wav", b"not a wav at all", "audio/wav")},
    )
    assert resp.status_code == 400


def test_transcribe_midi_rejects_unknown_instrument(tmp_path):
    client = TestClient(create_app(make_model()), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe/midi",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
        data={"instruments": ["not_a_real_instrument"]},
    )
    assert resp.status_code == 400


def test_transcribe_midi_rejects_audio_over_duration_limit(tmp_path, monkeypatch):
    """Audio longer than the 15-minute cap is rejected with 413, before the
    model is ever touched."""
    monkeypatch.setattr(server_module, "_MAX_TRANSCRIBE_DURATION_S", 0.05)
    model = make_model()
    client = TestClient(create_app(model), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe/midi",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 413
    model.transcribe_and_postprocess.assert_not_called()


def test_transcribe_rejects_audio_over_duration_limit(tmp_path, monkeypatch):
    """/transcribe has the same cap, checked before taking the lock or touching
    the model."""
    monkeypatch.setattr(server_module, "_MAX_TRANSCRIBE_DURATION_S", 0.05)
    model = make_model()
    client = TestClient(create_app(model), raise_server_exceptions=False)
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")},
    )
    assert resp.status_code == 413
    assert "the limit is" in resp.json()["detail"]
    model.transcribe.assert_not_called()


def _blocking_transcribe_model(first_reached: threading.Event, gate: threading.Event):
    """A mock whose first `transcribe()` call streams one note, then blocks on
    `gate` (signalling via `first_reached` once it's blocked) while still holding
    the lock; later calls stream both notes without blocking. Lets a test force
    two /transcribe requests to overlap deterministically."""
    s0 = NoteStartEvent(pitch=60, start_time=0.0, index=0, instrument="piano")
    e0 = NoteEndEvent(end_time=0.5, start_event=s0)
    call_lock = threading.Lock()
    calls = [0]

    def side_effect(*args, **kwargs):
        with call_lock:
            calls[0] += 1
            first = calls[0] == 1
        yield s0
        if first:
            first_reached.set()
            assert gate.wait(timeout=10), "gate never opened"
        yield e0

    model = create_autospec(TranscriptionModel, instance=True)
    model.transcribe.side_effect = side_effect
    model.events_to_midi_bytes.return_value = FAKE_MIDI
    model.detect_beat_grid_for.return_value = None
    return model, s0


def _post_transcribe(app, payload, client_id, out, name):
    # A fresh TestClient per thread (httpx.Client isn't for concurrent use); the
    # underlying app — and its lock — is shared, which is what we're exercising.
    client = TestClient(app)
    resp = client.post(
        "/transcribe",
        files={"file": ("silent.wav", payload, "audio/wav")},
        headers={"X-Client-Id": client_id},
    )
    out[name] = _parse_sse(resp.text)


def test_concurrent_different_clients_do_not_preempt(tmp_path):
    """The reported bug: a second window (different client id) must NOT stop the
    transcription already in progress. It also must not wait around for the
    lock: it gets an immediate 503 (so a caller retrying against another
    machine, e.g. behind Traefik, doesn't sit on the connection)."""
    first_reached = threading.Event()
    gate = threading.Event()
    model, s0 = _blocking_transcribe_model(first_reached, gate)
    app = create_app(model)
    payload = _wav_bytes(tmp_path)
    out: dict[str, list] = {}

    a = threading.Thread(
        target=_post_transcribe, args=(app, payload, "tab-A", out, "A")
    )
    a.start()
    assert first_reached.wait(timeout=5)  # A holds the lock, mid-stream

    # B, a different client, is refused immediately rather than queued.
    client_b = TestClient(app)
    started = time.monotonic()
    resp_b = client_b.post(
        "/transcribe",
        files={"file": ("silent.wav", payload, "audio/wav")},
        headers={"X-Client-Id": "tab-B"},
    )
    assert time.monotonic() - started < 2.0  # no ~60s (or even multi-second) wait
    assert resp_b.status_code == 503

    gate.set()
    a.join(timeout=10)

    # A ran to completion (ends with the assembled MIDI event) — not preempted.
    assert out["A"][0] == event_to_dict(s0)
    assert out["A"][-1] == {
        "type": "transcription_complete",
        "data": base64.b64encode(FAKE_MIDI).decode("ascii"),
        # FAKE_MIDI is not real MIDI and there is no grid, so nothing to snap.
        "beat_grid": None,
    }

    # Once A has released the lock, B's retry (as the frontend would send)
    # succeeds normally.
    resp_b_retry = client_b.post(
        "/transcribe",
        files={"file": ("silent.wav", payload, "audio/wav")},
        headers={"X-Client-Id": "tab-B"},
    )
    assert _parse_sse(resp_b_retry.text)[-1]["type"] == "transcription_complete"
    assert model.transcribe.call_count == 2


def test_concurrent_same_client_preempts(tmp_path):
    """A resubmit from the SAME client id still preempts the in-flight run so a
    stale stream stops instead of finishing."""
    first_reached = threading.Event()
    gate = threading.Event()
    model, s0 = _blocking_transcribe_model(first_reached, gate)
    app = create_app(model)
    payload = _wav_bytes(tmp_path)
    out: dict[str, list] = {}

    a = threading.Thread(
        target=_post_transcribe, args=(app, payload, "same-tab", out, "A")
    )
    a.start()
    assert first_reached.wait(timeout=5)

    b = threading.Thread(
        target=_post_transcribe, args=(app, payload, "same-tab", out, "B")
    )
    b.start()
    # Let B reach the lock and signal A's cancel (same id → preempt) before A
    # resumes past the gate.
    time.sleep(0.5)
    gate.set()
    a.join(timeout=10)
    b.join(timeout=10)

    # A was preempted: it streamed its first note but never the trailing MIDI.
    assert out["A"] == [event_to_dict(s0)]
    # B (the resubmit) ran to completion.
    assert out["B"][-1]["type"] == "transcription_complete"
    assert model.transcribe.call_count == 2


# ---- resuming a dropped stream ---------------------------------------------
# These run against a real uvicorn on a loopback port: TestClient hands back a
# response only once the app has finished it, so it cannot drop one mid-stream.


@contextlib.contextmanager
def _live_server(app):
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        assert time.monotonic() < deadline, "server never started"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10) as client:
            yield client
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def _upload(tmp_path) -> dict:
    return {"file": ("silent.wav", _wav_bytes(tmp_path), "audio/wav")}


def _read_events(lines, count: int) -> list[dict]:
    """The next `count` SSE events off `lines`, a streamed response's
    `iter_lines()`."""
    out: list[dict] = []
    for line in lines:
        if line.startswith("data: "):
            out.append(json.loads(line[len("data: ") :]))
            if len(out) == count:
                break
    return out


def _events(resp) -> list[dict]:
    """Every SSE event of a finished response, keepalive comments aside."""
    return [
        json.loads(line[len("data: ") :])
        for line in resp.text.splitlines()
        if line.startswith("data: ")
    ]


def test_job_survives_a_dropped_stream_and_resumes(tmp_path):
    """The stream going away must not cost the notes: the job runs on, and a
    client that comes back with its job id and position gets the rest."""
    first_reached = threading.Event()
    gate = threading.Event()
    model, s0 = _blocking_transcribe_model(first_reached, gate)

    with _live_server(create_app(model)) as client:
        with client.stream("POST", "/transcribe", files=_upload(tmp_path)) as resp:
            assert resp.status_code == 200
            job_id = resp.headers["x-job-id"]
            assert _read_events(resp.iter_lines(), 1) == [event_to_dict(s0)]
            assert first_reached.wait(timeout=5)
            # Leaving the block closes the connection mid-transcription.

        gate.set()
        resumed = _events(client.get(f"/transcribe/{job_id}/events?from=1"))
        assert [e["type"] for e in resumed] == ["end", "transcription_complete"]

        # From the start, a finished job replays everything.
        replayed = _events(client.get(f"/transcribe/{job_id}/events"))
        assert replayed[0] == event_to_dict(s0)
        assert replayed[1:] == resumed
    # Still one run: resuming read the job back, it did not start another.
    assert model.transcribe.call_count == 1


def test_resume_follows_a_job_that_is_still_running(tmp_path):
    """Resuming mid-run replays what was missed, then carries on live."""
    first_reached = threading.Event()
    gate = threading.Event()
    model, s0 = _blocking_transcribe_model(first_reached, gate)

    with _live_server(create_app(model)) as client:
        with client.stream("POST", "/transcribe", files=_upload(tmp_path)) as resp:
            job_id = resp.headers["x-job-id"]
            assert first_reached.wait(timeout=5)

        with client.stream("GET", f"/transcribe/{job_id}/events") as resumed:
            lines = resumed.iter_lines()
            assert _read_events(lines, 1) == [event_to_dict(s0)]
            gate.set()  # only now does the job produce the rest
            rest = _read_events(lines, 2)
        assert [e["type"] for e in rest] == ["end", "transcription_complete"]


def test_resume_unknown_job_is_404():
    client = TestClient(create_app(make_model()))
    assert client.get("/transcribe/nope/events").status_code == 404
    assert client.post("/transcribe/nope/cancel").status_code == 404


def test_cancel_stops_the_job_and_a_resume_is_told(tmp_path):
    first_reached = threading.Event()
    gate = threading.Event()
    model, s0 = _blocking_transcribe_model(first_reached, gate)

    with _live_server(create_app(model)) as client:
        with client.stream("POST", "/transcribe", files=_upload(tmp_path)) as resp:
            job_id = resp.headers["x-job-id"]
            assert first_reached.wait(timeout=5)
            cancelled = client.post(f"/transcribe/{job_id}/cancel")
            assert cancelled.json() == {"status": "ok"}
            gate.set()
            # The cancelled run's own stream just ends, with what it had.
            resp.read()
            assert _events(resp) == [event_to_dict(s0)]

        # Coming back for it: the notes are still there, and it says it stopped.
        resumed = _events(client.get(f"/transcribe/{job_id}/events"))
        assert resumed == [event_to_dict(s0), {"type": "transcription_cancelled"}]

        # The lock was released: another transcription can run.
        again = client.post("/transcribe", files=_upload(tmp_path))
        assert _events(again)[-1]["type"] == "transcription_complete"


def test_job_nobody_listens_to_is_cancelled_after_the_grace(tmp_path, monkeypatch):
    """A closed tab must not hold the transcription lock for the rest of the file."""
    monkeypatch.setattr(server_module, "_MIN_ORPHAN_GRACE_S", 0.0)
    first_reached = threading.Event()
    gate = threading.Event()
    model, s0 = _blocking_transcribe_model(first_reached, gate)

    with _live_server(create_app(model, orphan_grace_s=0.3)) as client:
        with client.stream("POST", "/transcribe", files=_upload(tmp_path)) as resp:
            job_id = resp.headers["x-job-id"]
            assert _read_events(resp.iter_lines(), 1) == [event_to_dict(s0)]
            assert first_reached.wait(timeout=5)

        time.sleep(1.5)  # nobody listening for longer than the grace
        gate.set()
        # The job sees it at its next event. Give it that before listening
        # again, which is what would keep it alive.
        time.sleep(0.5)
        resumed = _events(client.get(f"/transcribe/{job_id}/events"))
        assert resumed == [event_to_dict(s0), {"type": "transcription_cancelled"}]


@pytest.mark.parametrize("grace", [0.0, 0.3])
def test_listened_to_job_is_not_cancelled_by_the_grace(tmp_path, monkeypatch, grace):
    """The grace counts time with no listener, not time since the job started
    — even a grace of 0, which only means "stop once the client is gone"."""
    monkeypatch.setattr(server_module, "_MIN_ORPHAN_GRACE_S", 0.2)
    first_reached = threading.Event()
    gate = threading.Event()
    model, s0 = _blocking_transcribe_model(first_reached, gate)

    with _live_server(create_app(model, orphan_grace_s=grace)) as client:
        with client.stream("POST", "/transcribe", files=_upload(tmp_path)) as resp:
            assert first_reached.wait(timeout=5)
            time.sleep(1.0)
            gate.set()
            resp.read()
            assert _events(resp)[-1]["type"] == "transcription_complete"


def test_model_failure_is_reported_in_the_stream(tmp_path):
    """A run that raises keeps the notes it had streamed, and says why it stopped."""
    s0 = NoteStartEvent(pitch=60, start_time=0.0, index=0, instrument="piano")

    def side_effect(*args, **kwargs):
        yield s0
        raise RuntimeError("out of memory")

    model = make_model()
    model.transcribe.side_effect = side_effect
    client = TestClient(create_app(model))

    resp = client.post("/transcribe", files=_upload(tmp_path))
    assert _parse_sse(resp.text) == [
        event_to_dict(s0),
        {"type": "transcription_failed", "detail": "out of memory"},
    ]
    # And the lock is free for the next one.
    model.transcribe.side_effect = None
    model.transcribe.return_value = []
    again = client.post("/transcribe", files=_upload(tmp_path))
    assert _parse_sse(again.text)[-1]["type"] == "transcription_complete"


def test_idle_stream_sends_keepalives(tmp_path, monkeypatch):
    """Comment lines while nothing is happening, so proxies keep the stream open."""
    monkeypatch.setattr(server_module, "_KEEPALIVE_S", 0.05)
    first_reached = threading.Event()
    gate = threading.Event()
    model, _ = _blocking_transcribe_model(first_reached, gate)

    with _live_server(create_app(model)) as client:
        with client.stream("POST", "/transcribe", files=_upload(tmp_path)) as resp:
            for line in resp.iter_lines():
                if line.startswith(": keepalive"):
                    break
            else:
                raise AssertionError("stream ended without a keepalive")
            gate.set()


# ---- /sheets ------------------------------------------------------------
# MuseScore is never invoked here: `write_sheets` is replaced with a stub that
# writes the same shape of output, so these run on machines without it.

FAKE_PDF = b"%PDF-1.4 fake"


def _fake_write_sheets(midi_bytes, out_dir, musescore=None, quantized=False):
    """Stand-in for write_sheets: the real file set, with dummy contents."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, payload in (
        ("score.mid", midi_bytes),
        ("score.musicxml", b"<score-partwise/>"),
        ("full_score.pdf", FAKE_PDF),
        ("01_electric_guitar.pdf", FAKE_PDF),
        ("01_electric_guitar_tab.pdf", FAKE_PDF),
    ):
        path = out_dir / name
        path.write_bytes(payload)
        written.append(path)
    return written


def _sheets_client(monkeypatch, write_sheets=_fake_write_sheets, **kwargs):
    monkeypatch.setattr(server_module, "write_sheets", write_sheets)
    return TestClient(create_app(make_model()), **kwargs)


def test_sheets_returns_every_engraved_file(monkeypatch):
    client = _sheets_client(monkeypatch)
    resp = client.post("/sheets", files={"midi": ("in.mid", FAKE_MIDI, "audio/midi")})

    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert resp.headers["content-disposition"] == 'attachment; filename="sheets.zip"'

    with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
        # Flattened to bare filenames, in the order write_sheets emits them —
        # the frontend lists them as they come out of the archive.
        assert archive.namelist() == [
            "score.mid",
            "score.musicxml",
            "full_score.pdf",
            "01_electric_guitar.pdf",
            "01_electric_guitar_tab.pdf",
        ]
        assert archive.read("score.mid") == FAKE_MIDI
        assert archive.read("full_score.pdf") == FAKE_PDF


def test_sheets_zip_is_stored_not_deflated(monkeypatch):
    """The browser unpacks this archive itself; every member must be stored."""
    client = _sheets_client(monkeypatch)
    resp = client.post("/sheets", files={"midi": ("in.mid", FAKE_MIDI, "audio/midi")})
    with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
        assert [i.compress_type for i in archive.infolist()] == [
            zipfile.ZIP_STORED
        ] * len(archive.infolist())


def test_sheets_passes_the_uploaded_midi_through(monkeypatch):
    seen = {}

    def spy(midi_bytes, out_dir, musescore=None, quantized=False):
        seen["midi"] = midi_bytes
        seen["quantized"] = quantized
        return _fake_write_sheets(midi_bytes, out_dir)

    client = _sheets_client(monkeypatch, write_sheets=spy)
    resp = client.post("/sheets", files={"midi": ("in.mid", b"MThd...", "audio/midi")})
    assert resp.status_code == 200
    assert seen["midi"] == b"MThd..."
    # Nothing said the upload was on a grid, so the engraving must not assume it.
    assert seen["quantized"] is False


def test_sheets_forwards_the_quantized_flag(monkeypatch):
    """It decides the triplet search, so a wrong value shows up in the notation."""
    seen = {}

    def spy(midi_bytes, out_dir, musescore=None, quantized=False):
        seen["quantized"] = quantized
        return _fake_write_sheets(midi_bytes, out_dir)

    client = _sheets_client(monkeypatch, write_sheets=spy)
    resp = client.post(
        "/sheets",
        files={"midi": ("in.mid", b"MThd...", "audio/midi")},
        data={"quantized": "true"},
    )
    assert resp.status_code == 200
    assert seen["quantized"] is True


def test_sheets_leaves_nothing_on_disk(monkeypatch):
    """The scratch directory write_sheets rendered into is gone afterwards."""
    dirs = []

    def spy(midi_bytes, out_dir, musescore=None, quantized=False):
        dirs.append(out_dir)
        return _fake_write_sheets(midi_bytes, out_dir)

    client = _sheets_client(monkeypatch, write_sheets=spy)
    assert (
        client.post(
            "/sheets", files={"midi": ("in.mid", FAKE_MIDI, "audio/midi")}
        ).status_code
        == 200
    )
    assert not dirs[0].exists()


def test_sheets_without_musescore_is_503(monkeypatch):
    """A server with no MuseScore is a deployment problem, not a bad request —
    and the install hint has to reach the client."""

    def missing(midi_bytes, out_dir, musescore=None, quantized=False):
        raise MuseScoreNotFoundError("MuseScore was not found. Downloads: ...")

    client = _sheets_client(monkeypatch, write_sheets=missing)
    resp = client.post("/sheets", files={"midi": ("in.mid", FAKE_MIDI, "audio/midi")})
    assert resp.status_code == 503
    assert "MuseScore was not found" in resp.json()["detail"]


def test_sheets_reports_a_musescore_failure(monkeypatch):
    def broken(midi_bytes, out_dir, musescore=None, quantized=False):
        raise MuseScoreError("MuseScore failed to import the MIDI file.")

    client = _sheets_client(
        monkeypatch, write_sheets=broken, raise_server_exceptions=False
    )
    resp = client.post("/sheets", files={"midi": ("in.mid", b"not midi", "audio/midi")})
    assert resp.status_code == 500
    assert "import the MIDI file" in resp.json()["detail"]


def test_sheets_missing_file(monkeypatch):
    client = _sheets_client(monkeypatch)
    assert client.post("/sheets").status_code == 422


def test_sheets_engraves_concurrently(monkeypatch):
    """Engraving is not serialized: it costs a handful of short MuseScore
    processes and none of the GPU, so a second caller runs straight away
    instead of waiting for — or being refused because of — the first."""
    first_reached = threading.Event()
    gate = threading.Event()
    calls = []

    def blocks_the_first_caller(midi_bytes, out_dir, musescore=None, quantized=False):
        calls.append(1)
        if len(calls) == 1:
            first_reached.set()
            assert gate.wait(timeout=10), "gate never opened"
        return _fake_write_sheets(midi_bytes, out_dir)

    monkeypatch.setattr(server_module, "write_sheets", blocks_the_first_caller)
    app = create_app(make_model())
    files = {"midi": ("in.mid", FAKE_MIDI, "audio/midi")}
    out = {}

    def post_first():
        out["first"] = TestClient(app).post("/sheets", files=files).status_code

    a = threading.Thread(target=post_first)
    a.start()
    assert first_reached.wait(timeout=5)

    # The first engrave is still inside MuseScore at this point.
    started = time.monotonic()
    assert TestClient(app).post("/sheets", files=files).status_code == 200
    assert time.monotonic() - started < 5.0, "second engrave waited on the first"

    gate.set()
    a.join(timeout=10)
    assert out["first"] == 200


# --- /export ----------------------------------------------------------------

_EXPORT_NOTES = [
    {"instrument": "acoustic_piano", "pitch": 60, "start": 0.5, "end": 1.0},
    {"instrument": "drums", "pitch": 36, "start": 0.75, "end": 0.76},
]


def test_export_rebuilds_the_events_and_returns_midi():
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post("/export", json={"notes": _EXPORT_NOTES})
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "audio/midi"
    assert resp.content == FAKE_MIDI

    (events,), kwargs = model.events_to_midi_bytes.call_args
    events = list(events)
    starts = [e for e in events if isinstance(e, NoteStartEvent)]
    ends = [e for e in events if isinstance(e, NoteEndEvent)]
    assert [(e.instrument, e.pitch, e.start_time) for e in starts] == [
        ("acoustic_piano", 60, 0.5),
        ("drums", 36, 0.75),
    ]
    assert [(e.start_event_index, e.end_time) for e in ends] == [
        (starts[0].index, 1.0),
        (starts[1].index, 0.76),
    ]
    assert kwargs["beat_grid"] is None
    assert kwargs["export"] == ExportOptions()


def test_export_passes_the_grid_and_options_through():
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/export",
        json={
            "notes": _EXPORT_NOTES,
            "beat_grid": {
                "bpm": 123.5,
                "beats_per_bar": 4,
                "first_downbeat": 0.75,
                "onset_delay": 0.012,
                "beat_subdivision": 4,
            },
            "options": {"bpm": 61.75, "quantize": True, "fill_gaps": 0.25},
        },
    )
    assert resp.status_code == 200
    _, kwargs = model.events_to_midi_bytes.call_args
    assert kwargs["beat_grid"] == BeatGrid(
        bpm=123.5,
        beats_per_bar=4,
        first_downbeat=0.75,
        onset_delay=0.012,
        beat_subdivision=4,
    )
    assert kwargs["export"] == ExportOptions(bpm=61.75, quantize=True, fill_gaps=0.25)


def test_export_rejects_unknown_instruments():
    client = TestClient(create_app(make_model()))
    notes = [{"instrument": "kazoo", "pitch": 60, "start": 0.0, "end": 1.0}]
    resp = client.post("/export", json={"notes": notes})
    assert resp.status_code == 400
    assert "kazoo" in resp.json()["detail"]


def test_export_rejects_out_of_range_options():
    client = TestClient(create_app(make_model()))
    resp = client.post(
        "/export", json={"notes": _EXPORT_NOTES, "options": {"strength": 2}}
    )
    assert resp.status_code == 422


def test_export_writes_a_real_midi_file():
    """End to end through the real MIDI writer, with no weights loaded."""
    model = make_model()
    real = TranscriptionModel.events_to_midi_bytes
    model.events_to_midi_bytes.side_effect = lambda *a, **kw: real(model, *a, **kw)
    model._program_for_instrument.return_value = 0
    client = TestClient(create_app(model))
    resp = client.post(
        "/export",
        json={"notes": _EXPORT_NOTES, "options": {"bpm": 90, "beats_per_bar": 3}},
    )
    assert resp.status_code == 200
    midi = MidiFile(file=io.BytesIO(resp.content))
    tempos = [m.tempo for t in midi.tracks for m in t if m.type == "set_tempo"]
    assert tempos[0] == round(60_000_000 / 90)


def test_export_takes_tracked_beats_and_tempo_map_options():
    model = make_model()
    client = TestClient(create_app(model))
    resp = client.post(
        "/export",
        json={
            "notes": _EXPORT_NOTES,
            "beat_grid": {
                "bpm": 100.0,
                "beats_per_bar": 3,
                "first_downbeat": 0.5,
                "steady": False,
                "beats": [0.5, 1.1, 1.65, 2.2],
            },
            "options": {"tempo_map": True, "beat_scale": 2},
        },
    )
    assert resp.status_code == 200
    _, kwargs = model.events_to_midi_bytes.call_args
    grid = kwargs["beat_grid"]
    assert grid.steady is False
    assert grid.beats.tolist() == [0.5, 1.1, 1.65, 2.2]
    assert kwargs["export"] == ExportOptions(tempo_map=True, beat_scale=2)


def test_export_rejects_a_beat_scale_that_is_not_a_power_of_two():
    client = TestClient(create_app(make_model()))
    resp = client.post(
        "/export", json={"notes": _EXPORT_NOTES, "options": {"beat_scale": 3}}
    )
    assert resp.status_code == 422

import {
  useEffect,
  useRef,
  type Dispatch,
  type RefObject,
  type SetStateAction,
} from "react";
import { streamTranscribeWithRetry, TranscribeError } from "../sse";
import { track } from "../analytics";
import type { AudioEngine } from "../audio";
import type { ProgressEstimator } from "../progress";
import { PianoRoll, type BeatGrid, type RollNote } from "../pianoroll";
import type { ExportNote } from "../export";
import { delay } from "../sse";

type StartEvent = {
  type: "start";
  pitch: number;
  start_time: number;
  index: number;
  instrument: string;
};
type EndEvent = {
  type: "end";
  end_time: number;
  start_event_index: number;
};
type TranscriptionCompleteEvent = {
  type: "transcription_complete";
  data: string; // base64-encoded .mid file
  beat_grid: BeatGrid | null; // null when no beats were detected
};
type ProgressMsg = {
  type: "progress";
  completed: number; // chunks transcribed so far
  total: number; // total chunks
};
/** The run stopped early because the model raised; the notes before it stand. */
type TranscriptionFailedEvent = { type: "transcription_failed"; detail: string };
/** The run was stopped on the server (told only to a stream that reconnects). */
type TranscriptionCancelledEvent = { type: "transcription_cancelled" };
type StreamedEvent =
  | StartEvent
  | EndEvent
  | TranscriptionCompleteEvent
  | ProgressMsg
  | TranscriptionFailedEvent
  | TranscriptionCancelledEvent;

export type AppState = "idle" | "transcribing" | "done" | "error";

/** Everything a finished transcription hands the UI to export. */
export type TranscriptionResult = {
  /** The MIDI as the server first wrote it, unquantized and on the detected
   *  grid: what /auralize synthesizes against the original audio. */
  midi: Blob;
  /** Every note as streamed, for /export to write out with other options. */
  notes: ExportNote[];
  /** The detected grid, null when no beats were found. */
  beatGrid: BeatGrid | null;
  /** What to call an exported MIDI: the uploaded file's name, as .mid. */
  filename: string;
};

/** Stable id for this browser tab, sent as `X-Client-Id` on every transcribe
 *  request. Generated once per JS realm, so it's shared across resubmits within
 *  a tab (which the server preempts) but distinct between tabs (which the server
 *  serializes instead of cancelling). */
const CLIENT_ID =
  typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `c-${Math.floor(performance.now())}-${Math.random().toString(36).slice(2)}`;

/** A tempo as a 10-BPM band, e.g. 154.98 → "150-159". Zero-padded to three
 *  digits so GA4's alphabetical dimension sort is also numerical order. */
export function bpmBucket(bpm: number): string {
  const low = Math.floor(bpm / 10) * 10;
  return `${String(low).padStart(3, "0")}-${String(low + 9).padStart(3, "0")}`;
}

export interface TranscriptionDeps {
  audio: AudioEngine;
  /** Holds the PianoRoll once the canvas has mounted (may be null very early). */
  rollRef: RefObject<PianoRoll | null>;
  /** Conditioning instruments selected in the UI, read at submit time. */
  getConditioning: () => string[];
  /** Smooths chunk-completion anchors into a live progress fraction + ETA. */
  progress: ProgressEstimator;
  /** Called when a (non-superseded) transcription fails, so the UI can recover.
   *  `message` is a user-facing explanation (server-sent when available). */
  onError: (message: string) => void;
  /** Called once the server has accepted the upload and the event stream is
   *  opening — the cue to leave the welcome screen for the piano roll. */
  onAccepted: () => void;
  /** Called each time the server refuses with 503 because it is busy with
   *  another transcription, with the wait until the automatic retry. */
  onBusy: (info: { attempt: number; retryInMs: number }) => void;
  /** Something to tell the user about the run on screen without leaving it: the
   *  connection dropped and is being re-established, or the transcription ended
   *  early and what is shown is partial. null clears it. */
  onNotice: (notice: string | null) => void;
  setAppState: (s: AppState) => void;
  /** Detected-instrument names, in first-seen order. */
  setInstruments: Dispatch<SetStateAction<string[]>>;
  /** The finished transcription's exports, or null to disable the downloads. */
  setResult: (result: TranscriptionResult | null) => void;
  /** Source audio file, re-uploaded to /auralize alongside the MIDI. */
  setCurrentFile: (file: File | null) => void;
  setUserScrolled: (v: boolean) => void;
}

/**
 * Returns a `transcribe(file)` function that streams the `/transcribe` SSE feed
 * into the piano roll + audio engine. Ported from the original imperative
 * `main.ts`; React state is touched only for low-frequency UI (status, detected
 * instruments, download URL) — notes themselves stay inside the two classes.
 */
export function useTranscription(deps: TranscriptionDeps) {
  const {
    audio,
    rollRef,
    getConditioning,
    progress,
    onError,
    onAccepted,
    onBusy,
    onNotice,
    setAppState,
    setInstruments,
    setResult,
    setCurrentFile,
    setUserScrolled,
  } = deps;

  // Names already surfaced in the instrument list this run.
  const knownRef = useRef(new Set<string>());
  // Provisional notes awaiting their matching `end` event, keyed by start index.
  const openNotesRef = useRef(new Map<number, { startNote: RollNote }>());
  // Finished notes of this run, in streamed (unshifted) time, for /export.
  const notesRef = useRef<ExportNote[]>([]);
  // The in-flight transcription, if any. Starting a new one aborts this so its
  // (now stale) SSE stream stops feeding notes into the freshly-reset UI/audio.
  const activeRef = useRef<AbortController | null>(null);
  // The server-side job of the in-flight transcription, once it has one. The
  // job outlives the connection, so stopping it takes saying so.
  const jobRef = useRef<string | null>(null);

  // A page that is really going away (closed, reloaded, navigated off) takes
  // its notes with it, so the job has nobody left to finish for: stop it, or it
  // would hold the server until the orphan grace runs out. Not when the page is
  // only being put in the back/forward cache, where it may yet come back.
  useEffect(() => {
    function onPageHide(e: PageTransitionEvent) {
      if (e.persisted || activeRef.current === null || jobRef.current === null) return;
      navigator.sendBeacon(`/transcribe/${jobRef.current}/cancel`);
    }
    window.addEventListener("pagehide", onPageHide);
    return () => window.removeEventListener("pagehide", onPageHide);
  }, []);

  function addInstrument(name: string) {
    if (knownRef.current.has(name)) return;
    knownRef.current.add(name);
    setInstruments((prev) => [...prev, name]);
  }

  function reset() {
    rollRef.current?.clear();
    knownRef.current.clear();
    setInstruments([]);
    openNotesRef.current.clear();
    notesRef.current = [];
    audio.reset();
    setUserScrolled(false);
  }

  /** A .mid of `notes` as they are, with no tempo: what there is to download
   *  when the transcription never got as far as writing one. Keeps trying while
   *  the server can't be reached, since the notes exist nowhere else. */
  async function midiOfNotes(notes: ExportNote[], signal: AbortSignal): Promise<Blob> {
    for (let attempt = 0; ; attempt++) {
      try {
        const resp = await fetch("/export", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ notes, beat_grid: null }),
          signal,
        });
        if (resp.ok) return new Blob([await resp.arrayBuffer()], { type: "audio/midi" });
      } catch (e) {
        if (signal.aborted) throw e;
      }
      await delay(Math.min(5000, 500 * 2 ** attempt), signal);
    }
  }

  function midiBlobOf(base64: string): Blob {
    const bytes = Uint8Array.from(atob(base64), (c) => c.charCodeAt(0));
    return new Blob([bytes], { type: "audio/midi" });
  }

  function onEvent(ev: StartEvent | EndEvent) {
    const roll = rollRef.current;
    if (ev.type === "start") {
      addInstrument(ev.instrument);
      // Provisional end = start (will be patched on the matching end event).
      const note: RollNote = {
        pitch: ev.pitch,
        start: ev.start_time,
        end: ev.start_time,
        instrument: ev.instrument,
      };
      roll?.addNote(note);
      openNotesRef.current.set(ev.index, { startNote: note });
    } else {
      const open = openNotesRef.current.get(ev.start_event_index);
      if (!open) return;
      open.startNote.end = ev.end_time;
      // Recorded before setBeatGrid moves the roll's copy by the onset delay:
      // /export takes the times as streamed and moves them itself.
      notesRef.current.push({
        instrument: open.startNote.instrument,
        pitch: open.startNote.pitch,
        start: open.startNote.start,
        end: ev.end_time,
      });
      // Finalize geometry in the roll too — it stamps the reveal time and
      // restacks any overlapping same-pitch notes. (The line above keeps `end`
      // correct for audio scheduling even if the canvas hasn't mounted yet.)
      roll?.setNoteEnd(open.startNote, ev.end_time);
      openNotesRef.current.delete(ev.start_event_index);
      audio.scheduleNote({
        instrument: open.startNote.instrument,
        pitch: open.startNote.pitch,
        start: open.startNote.start,
        end: open.startNote.end,
      });
    }
  }

  async function transcribe(file: File) {
    // Remember the source audio so the mix download can re-upload it.
    setCurrentFile(file);
    // Cancel any previous run before resetting state for this one.
    activeRef.current?.abort();
    const controller = new AbortController();
    activeRef.current = controller;
    // True once a *newer* transcription has superseded this one.
    const isStale = () => activeRef.current !== controller;

    reset();
    setResult(null);
    onNotice(null);
    jobRef.current = null;
    progress.reset();
    const midiFilename = file.name.replace(/\.[^/.]+$/, "") + ".mid";
    setAppState("transcribing");
    // Resume the AudioContext now, while we still have the user-gesture
    // activation from the drop / file-pick. Without this, calling play()
    // later — even from a click — sometimes can't unlock the context.
    audio.unlock().catch(() => {});
    // Decode the WAV in parallel with the transcription so it's ready by the
    // time the user hits play.
    audio.loadWav(file).catch(() => {});
    const submittedAt = performance.now();
    // When the server actually took the job. Stays `submittedAt` unless the
    // request was queued behind another transcription, so `transcribe_time_s`
    // measures transcription rather than transcription + time spent retrying.
    let startedAt = submittedAt;
    let maxEnd = 0;
    let noteCount = 0;
    // Kept for the completion event, which fires after the stream has ended.
    let beatGrid: BeatGrid | null = null;
    // The latest chunk anchor, to say how far an interrupted run got.
    let chunks: { completed: number; total: number } | null = null;
    // Why the run ended early, once it has; null while it hasn't.
    let interruption: string | null = null;

    // The run is over without having finished. Never throw away what it did
    // produce: keep the notes on screen, playable and downloadable, and say
    // that they are partial. Only a run with no notes at all is an error.
    async function keepPartial(reason: string) {
      const notes = notesRef.current;
      if (notes.length === 0) {
        setAppState("error");
        track("transcription_error", { message: reason });
        onError(`${reason}. Please try again.`);
        return;
      }
      onNotice(`${reason}. Saving the ${notes.length} notes transcribed so far…`);
      const midi = await midiOfNotes(notes, controller.signal);
      if (isStale()) return;
      setResult({ midi, notes, beatGrid: null, filename: midiFilename });
      if (maxEnd > 0) audio.scheduleStop(maxEnd + 0.3);
      setAppState("done");
      const reached = chunks
        ? ` (about ${Math.round(chunks.completed * 5)} s of the recording)`
        : "";
      onNotice(
        `${reason}. This is a partial transcription: the ${notes.length} notes ` +
          `transcribed before that${reached} are kept, and you can play and ` +
          "download them. No tempo was detected for it.",
      );
      track("transcription_partial", {
        note_count: notes.length,
        chunks_completed: chunks?.completed,
        chunks_total: chunks?.total,
        message: reason,
      });
    }

    try {
      const cond = getConditioning();
      const extra = cond.length > 0 ? { instruments: cond } : undefined;
      for await (const raw of streamTranscribeWithRetry("/transcribe", file, {
        extra,
        signal: controller.signal,
        clientId: CLIENT_ID,
        onAccepted: () => {
          if (isStale()) return;
          startedAt = performance.now();
          onAccepted();
        },
        onBusy: ({ attempt, retryInMs }) => {
          if (isStale()) return;
          track("transcription_server_busy", {
            attempt,
            // How long this upload has been waiting for a free server so far.
            waited_s: Math.round((performance.now() - submittedAt) / 1000),
            retry_in_s: Math.round(retryInMs / 1000),
          });
          onBusy({ attempt, retryInMs });
        },
        onJob: (jobId) => {
          if (!isStale()) jobRef.current = jobId;
        },
        onConnection: (state) => {
          if (isStale()) return;
          track("transcription_connection", { state });
          onNotice(
            state === "lost"
              ? "Lost the connection to the server. Reconnecting — the notes so " +
                  "far are kept, and the transcription carries on on the server."
              : null,
          );
        },
      })) {
        // A newer upload took over while we were awaiting — drop this event so
        // it can't repopulate the piano roll / re-schedule old notes.
        if (isStale()) return;
        const ev = raw as StreamedEvent;
        if (ev.type === "transcription_complete") {
          // Final event: the assembled MIDI file. Enables the downloads.
          beatGrid = ev.beat_grid ?? null;
          setResult({
            midi: midiBlobOf(ev.data),
            notes: notesRef.current,
            beatGrid,
            filename: midiFilename,
          });
          // Tempo came with it — redraw the time grid as bars instead of seconds,
          // and move the notes onto the beats (the MIDI above already has them
          // there), in the roll and in the scheduled playback alike.
          rollRef.current?.setBeatGrid(beatGrid);
          audio.shiftNotes(-(beatGrid?.onset_delay ?? 0));
          continue;
        }
        if (ev.type === "progress") {
          // Coarse chunk anchor — the estimator smooths it into the live bar.
          progress.onAnchor(ev.completed, ev.total, performance.now());
          chunks = { completed: ev.completed, total: ev.total };
          continue;
        }
        if (ev.type === "transcription_failed") {
          interruption = `The transcription stopped early on a server error (${ev.detail})`;
          continue;
        }
        if (ev.type === "transcription_cancelled") {
          interruption =
            "The transcription was stopped on the server before it finished " +
            "(the connection was gone for too long)";
          continue;
        }
        onEvent(ev);
        if (ev.type === "start") noteCount++;
        if (ev.type === "end" && ev.end_time > maxEnd) maxEnd = ev.end_time;
      }
      if (isStale()) return;
      if (interruption !== null) {
        await keepPartial(interruption);
        return;
      }
      // Stop the transport ~0.3 s after the last note ends.
      if (maxEnd > 0) audio.scheduleStop(maxEnd + 0.3);
      setAppState("done");
      track("transcription_complete", {
        // Decoded length of the uploaded audio; 0 if decoding hasn't finished
        // (or failed) by the time the transcription stream ends.
        audio_duration_s: Math.round(audio.duration),
        transcribe_time_s: Math.round((performance.now() - startedAt) / 1000),
        instruments: cond.slice().sort().join(",") || "(none)",
        instrument_count: cond.length,
        detected_instruments: Array.from(knownRef.current).sort().join(","),
        detected_count: knownRef.current.size,
        note_count: noteCount,
        tempo_detected: beatGrid !== null,
        tempo_steady: beatGrid ? beatGrid.steady !== false : undefined,
        bpm: beatGrid ? Math.round(beatGrid.bpm) : undefined,
        // Bucketed and reported as string so that we can also have (in Google Analytics terms)
        // a "dimension" and not just a "metric" to average
        bpm_bucket: beatGrid ? bpmBucket(beatGrid.bpm) : undefined,
        beats_per_bar: beatGrid?.beats_per_bar ?? undefined,
      });
    } catch (e) {
      // An abort (from being superseded) surfaces here as an error — ignore it
      // so it can't clobber the newer run.
      if (isStale() || controller.signal.aborted) return;
      // The stream dropped and there is no job left to reconnect to: what has
      // arrived is all there will be.
      if (e instanceof TranscribeError && e.jobLost) {
        try {
          await keepPartial(
            "The server lost this transcription before it finished (it may have restarted)",
          );
        } catch {
          // Aborted while saving: the user has moved on.
        }
        return;
      }
      setAppState("error");
      // Prefer the server's explanation (e.g. an undecodable file) over a
      // generic message; fall back when the failure was a network error or
      // the server gave no detail.
      const message =
        e instanceof TranscribeError && e.userMessage
          ? e.userMessage
          : "The muscriptor server is temporarily unavailable. Please try again later.";
      track("transcription_error", {
        status: e instanceof TranscribeError ? e.status : undefined,
        message: (e instanceof Error ? e.message : String(e)) + ": " + message,
      });
      onError(message);
    } finally {
      if (activeRef.current === controller) {
        activeRef.current = null;
        jobRef.current = null;
      }
    }
  }

  /** Abort the in-flight transcription (if any) without starting a new one.
   *  Call when the user leaves the transcribe screen, so the stale stream
   *  stops feeding notes into the audio engine — and so the server hears the
   *  disconnect while the user is still picking the next file. */
  function abort() {
    if (activeRef.current !== null && jobRef.current !== null) {
      // Dropping the connection no longer stops the job (that is what lets a
      // dropped connection be recovered from), so tell the server. `keepalive`
      // lets it go out even if the page is on its way out too.
      fetch(`/transcribe/${jobRef.current}/cancel`, {
        method: "POST",
        keepalive: true,
      }).catch(() => {});
    }
    jobRef.current = null;
    activeRef.current?.abort();
    activeRef.current = null;
  }

  return { transcribe, abort };
}

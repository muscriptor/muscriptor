/** A failed `/transcribe` request. `userMessage`, when set, is a server-sent
 *  explanation safe to show the user (e.g. "could not decode audio file …"). */
export class TranscribeError extends Error {
  readonly userMessage?: string;
  readonly status?: number;
  /** The server no longer knows the job whose stream dropped (it restarted, or
   *  the job is long over), so there is nothing left to reconnect to. */
  readonly jobLost: boolean;
  constructor(
    message: string,
    opts: { userMessage?: string; status?: number; jobLost?: boolean } = {},
  ) {
    super(message);
    this.name = "TranscribeError";
    this.userMessage = opts.userMessage;
    this.status = opts.status;
    this.jobLost = opts.jobLost ?? false;
  }
}

export interface TranscribeOptions {
  /** Extra multipart form fields to send alongside the file (e.g. instruments). */
  extra?: Record<string, string | string[]>;
  signal?: AbortSignal;
  /** Sent as the `X-Client-Id` header. The server uses it to scope preemption: a
   *  new request only cancels an in-flight one that carries the same id (a
   *  resubmit from this same tab). Two tabs send different ids, so opening a
   *  second one no longer stops the first tab's transcription. */
  clientId?: string;
  /** Called once the server has accepted the upload (2xx — it holds the
   *  transcription lock and the stream is opening). The UI waits for this before
   *  leaving the welcome screen, so a refused attempt never navigates away. */
  onAccepted?: () => void;
  /** Called on each 503 refusal (another transcription is in progress), with the
   *  wait until the next attempt. Only `streamTranscribeWithRetry` reports it. */
  onBusy?: (info: { attempt: number; retryInMs: number }) => void;
  /** Called with the id of the server-side job, once the upload is accepted.
   *  The job outlives the connection; the id is what cancels it. */
  onJob?: (jobId: string) => void;
  /** Called with "lost" when the event stream drops mid-transcription (and the
   *  stream starts trying to get it back), then "restored" once it has. */
  onConnection?: (state: "lost" | "restored") => void;
}

/** The events after which a transcription's stream has nothing more to say. */
const TERMINAL_TYPES = new Set([
  "transcription_complete",
  "transcription_failed",
  "transcription_cancelled",
]);

/** A fetch response's body stream. */
type Body = NonNullable<Response["body"]>;

/** The SSE `data:` JSON payloads of a response body (comment lines, which the
 *  server sends as keepalives, are skipped). */
async function* readEvents(body: Body): AsyncGenerator<unknown> {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += value;
      let sep: number;
      while ((sep = buf.indexOf("\n\n")) !== -1) {
        const chunk = buf.slice(0, sep);
        buf = buf.slice(sep + 2);
        for (const line of chunk.split("\n")) {
          if (line.startsWith("data: ")) {
            yield JSON.parse(line.slice(6));
          }
        }
      }
    }
  } finally {
    // Stopped early (the consumer is done with us): let go of the connection.
    reader.cancel().catch(() => {});
  }
}

const RECONNECT_MAX_DELAY_MS = 5000;

/** Reopen the event stream of job `jobId` from event `from`, trying until it
 *  works. Only two things stop it: the caller's abort, and the server saying
 *  the job no longer exists (a `TranscribeError` with `jobLost`). */
async function reopenStream(
  url: string,
  jobId: string,
  from: number,
  failures: number,
  signal?: AbortSignal,
): Promise<Body> {
  for (let attempt = failures; ; attempt++) {
    await delay(Math.min(RECONNECT_MAX_DELAY_MS, 500 * 2 ** attempt), signal);
    try {
      const resp = await fetch(`${url}/${jobId}/events?from=${from}`, { signal });
      if (resp.status === 404) {
        throw new TranscribeError("the server no longer has this transcription", {
          status: 404,
          jobLost: true,
        });
      }
      if (resp.ok && resp.body) return resp.body;
      // Anything else (a proxy's 502 while the server is away, …): try again.
    } catch (e) {
      if (signal?.aborted) throw e;
      if (e instanceof TranscribeError && e.jobLost) throw e;
      // A network error: try again.
    }
  }
}

/** Stream SSE `data:` JSON payloads from a POST upload of `file`.
 *
 *  The transcription runs as a job on the server that outlives this
 *  connection. If the stream drops before the job has said it is over (a proxy
 *  cutting a long response, a laptop waking from sleep), this reconnects and
 *  carries on from the event it had reached, so the consumer sees one unbroken
 *  sequence of events. */
export async function* streamTranscribe(
  url: string,
  file: File,
  opts: TranscribeOptions = {},
): AsyncGenerator<unknown> {
  const { extra, signal, clientId, onAccepted } = opts;
  const form = new FormData();
  form.append("file", file, file.name);
  if (extra) {
    for (const [k, v] of Object.entries(extra)) {
      if (Array.isArray(v)) {
        for (const item of v) form.append(k, item);
      } else {
        form.append(k, v);
      }
    }
  }
  const headers: Record<string, string> = {};
  if (clientId) headers["X-Client-Id"] = clientId;
  const resp = await fetch(url, { method: "POST", body: form, signal, headers });
  if (!resp.ok || !resp.body) {
    // FastAPI's HTTPException bodies are `{"detail": "..."}`. Pull the detail
    // out (when present) so the UI can show why the upload was rejected
    // instead of a bare status code.
    let detail: string | undefined;
    try {
      const body = await resp.json();
      if (body && typeof body.detail === "string") detail = body.detail;
    } catch {
      // Non-JSON body (or network error reading it) — leave detail unset.
    }
    throw new TranscribeError(`server returned ${resp.status}`, {
      userMessage: detail,
      status: resp.status,
    });
  }
  onAccepted?.();
  // Absent from a server too old to keep jobs: then a dropped stream is final.
  const jobId = resp.headers.get("X-Job-Id");
  if (jobId) opts.onJob?.(jobId);

  let body: Body = resp.body;
  // Events handed on so far: where a reconnect picks the job up again.
  let received = 0;
  // Reconnects in a row that brought no event, to back off by.
  let failures = 0;
  while (true) {
    let over = false;
    try {
      for await (const ev of readEvents(body)) {
        received++;
        failures = 0;
        const type = (ev as { type?: unknown } | null)?.type;
        if (typeof type === "string" && TERMINAL_TYPES.has(type)) over = true;
        yield ev;
      }
    } catch (e) {
      if (signal?.aborted || !jobId) throw e;
      // The stream broke mid-transcription: fall through and reconnect.
    }
    // A stream that just ends without the job saying it is over was cut off
    // too (or the job was stopped, which reconnecting is told).
    if (over || !jobId) return;
    opts.onConnection?.("lost");
    body = await reopenStream(url, jobId, received, failures, signal);
    failures++;
    opts.onConnection?.("restored");
  }
}

/** Resolves after `ms`, or rejects immediately (or as soon as it fires) with
 *  an `AbortError` if `signal` is aborted — so a retry wait can't outlive the
 *  request it's retrying. */
export function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new DOMException("Aborted", "AbortError"));
      },
      { once: true },
    );
  });
}

const RETRY_INTERVAL_MS = 5000;

/** Like `streamTranscribe`, but transparently retries every
 *  `RETRY_INTERVAL_MS` when the server reports 503 (busy with another
 *  transcription). The backend refuses instantly rather than holding the
 *  connection open, so a reverse proxy fronting multiple backends (e.g.
 *  Traefik) gets a chance to route each retry to a different, idle machine.
 *
 *  Each refusal is reported through `opts.onBusy` so the UI can say the servers
 *  are busy and count down to the next attempt; `opts.onAccepted` fires on the
 *  attempt that gets through. */
export async function* streamTranscribeWithRetry(
  url: string,
  file: File,
  opts: TranscribeOptions = {},
): AsyncGenerator<unknown> {
  for (let attempt = 1; ; attempt++) {
    try {
      yield* streamTranscribe(url, file, opts);
      return;
    } catch (e) {
      if (!(e instanceof TranscribeError) || e.status !== 503) throw e;
      opts.onBusy?.({ attempt, retryInMs: RETRY_INTERVAL_MS });
      await delay(RETRY_INTERVAL_MS, opts.signal);
    }
  }
}

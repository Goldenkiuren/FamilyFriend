"""FamilyFriend in the browser: drop or record audio and hear it censored.

    python -m familyfriend.web          # or: familyfriend-web

Opens http://127.0.0.1:7862. Models load on the first job, not at startup, so the
page is up right away. Audio is processed by the same pipeline as the
familyfriend-censor command. The server only listens on this machine.

API (JSON): POST /api/jobs starts a job; GET /api/jobs/<id> reports it;
POST /api/jobs/<id>/fix re-renders it with censoring fixed by hand;
GET /api/jobs/<id>/audio/<original|mode>.wav and /api/jobs/<id>/download.zip.
"""

import argparse
import base64
import binascii
import hashlib
import io
import json
import os
import re
import tempfile
import threading
import traceback
import uuid
import webbrowser
import zipfile
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from familyfriend import __version__
from familyfriend.config import (
    DEFAULT_THRESHOLDS,
    DISABLED_THRESHOLD,
    MODE_INFO,
    MODES,
    TOXICITY_LABELS,
)
from familyfriend.pipeline import CensorPipeline, Options, load_audio_file
from familyfriend.transcript import censored_tokens, fixed_intervals, transcript_report
from familyfriend.wordlist import WordList, parse_word_list

STATIC_DIR = (Path(__file__).parent / "static").resolve()
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".png": "image/png",
}
MAX_BODY_BYTES = 70_000_000  # a base64-encoded file of up to ~50 MB
MAX_SECONDS = 10 * 60
WAVEFORM_POINTS = 480
KEEP_JOBS = 4  # finished jobs kept in memory, so their audio stays playable and fixable
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]"}


class BadRequest(Exception):
    pass


def waveform(samples, points=WAVEFORM_POINTS):
    """Peak level per bucket, for drawing."""
    if len(samples) == 0:
        return []
    buckets = np.array_split(np.abs(samples), min(points, len(samples)))
    return [round(float(b.max()), 3) for b in buckets]


def wav_bytes(samples, sample_rate):
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def decode_audio(data_url, filename):
    """Uploaded audio arrives as a data URL; torchaudio decodes it from a temp file."""
    if not isinstance(data_url, str) or "," not in data_url:
        raise BadRequest("send the audio as a data URL")
    try:
        raw = base64.b64decode(data_url.split(",", 1)[1], validate=True)
    except binascii.Error as error:
        raise BadRequest("the upload is not valid base64") from error
    suffix = Path(str(filename)).suffix.lower()[:8] or ".wav"
    fd, path = tempfile.mkstemp(suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        clip = load_audio_file(path)
    except Exception as error:
        raise BadRequest("that file isn't audio this viewer can read") from error
    finally:
        os.remove(path)
    if clip.duration == 0:
        raise BadRequest("that recording is empty")
    if clip.duration > MAX_SECONDS:
        raise BadRequest(f"that audio is too long ({MAX_SECONDS // 60} minutes at most)")
    return clip


def parse_options(data):
    modes = data.get("modes", list(MODES))
    if not isinstance(modes, list) or not modes or any(m not in MODES for m in modes):
        raise BadRequest(f"modes must be a non-empty list of {', '.join(MODES)}")
    thresholds = dict(DEFAULT_THRESHOLDS)
    for key, value in (data.get("thresholds") or {}).items():
        if key not in thresholds or not isinstance(value, (int, float)):
            raise BadRequest(f"bad threshold {key!r}")
        thresholds[key] = min(max(float(value), 0.0), DISABLED_THRESHOLD)
    return Options(
        modes=tuple(modes),
        thresholds=thresholds,
        use_vad=bool(data.get("vad", True)),
        words=parse_words(data.get("words") or {}),
    )


def parse_words(data):
    """``{"censor": text, "allow": text}`` from the viewer's two boxes; ``censor``
    is in the familyfriend.wordlist format, ``allow`` is one word per line."""
    if not isinstance(data, dict) or not all(isinstance(v, str) for v in data.values()):
        raise BadRequest("words must be texts")
    allow_lines = [
        f"!{line.strip().lstrip('!')}" if line.strip() and not line.strip().startswith("#") else ""
        for line in data.get("allow", "").splitlines()
    ]
    try:
        censor = parse_word_list(data.get("censor", ""))
    except ValueError as error:
        raise BadRequest(f"Words to censor, {error}") from error
    try:
        allow = parse_word_list("\n".join(allow_lines)).allow
    except ValueError as error:
        raise BadRequest(f"Words to allow, {error}") from error
    kept = {word: swap for word, swap in censor.censor.items() if word not in allow}
    return WordList(kept, censor.allow | allow)


def parse_fixes(data, parent):
    """``{"fixes": {mode: [indices]}}``: the full selection for each edited mode
    (see familyfriend.transcript.fixed_intervals)."""
    fixes = data.get("fixes")
    if not isinstance(fixes, dict) or not fixes:
        raise BadRequest("nothing to fix")
    result = parent.censor
    dictionary = parent.options.words.dictionary()
    intervals = {}
    for mode, selection in fixes.items():
        if mode not in result.outputs:
            raise BadRequest(f"there is no {mode} result to fix")
        if not isinstance(selection, list) or not all(
            isinstance(i, int) and not isinstance(i, bool) for i in selection
        ):
            raise BadRequest("fixes must be lists of indices")
        try:
            intervals[mode] = fixed_intervals(
                result.words, result.outputs[mode].intervals, mode, selection, dictionary
            )
        except ValueError as error:
            raise BadRequest(str(error)) from error
    return intervals


def file_stem(filename):
    """An ASCII-safe stem for download names."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(filename).stem).strip("._")[:60] or "audio"


class Job:
    """One run of the pipeline, or a re-render of a parent job with ``fixes``
    (mode -> intervals). The clip stays in memory so the job can be fixed."""

    def __init__(self, clip, options, filename, parent=None, fixes=None):
        self.id = uuid.uuid4().hex[:12]
        self.clip = clip
        self.options = options
        self.filename = filename
        self.parent = parent
        self.fixes = fixes
        self.status = "queued"  # queued -> running -> done | error
        self.log = []
        self.error = None
        self.result = None  # JSON description, once done
        self.censor = None  # the pipeline's CensorResult, once done
        if parent is not None:
            self.audio = {"original": parent.audio["original"]}
        else:
            self.audio = {"original": wav_bytes(clip.samples, clip.sample_rate)}

    def zip_bytes(self):
        """Every file of a finished job: the original, and each mode's audio and transcript."""
        stem = file_stem(self.filename)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(f"{stem}_original.wav", self.audio["original"])
            for mode, output in self.censor.outputs.items():
                archive.writestr(f"{stem}_{mode}.wav", self.audio[mode])
                archive.writestr(
                    f"{stem}_{mode}_transcript.txt",
                    transcript_report(self.censor.words, output.intervals, mode),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
        return buffer.getvalue()

    def summary(self):
        data = {"id": self.id, "status": self.status, "log": self.log, "error": self.error}
        if self.result is not None:
            data["result"] = self.result
        return data


class Studio:
    """Holds the pipeline and the jobs; runs one job at a time (there is one GPU)."""

    def __init__(self):
        self.jobs = OrderedDict()
        self.lock = threading.Lock()
        self.queue = threading.Semaphore(0)
        self.pending = []
        self.current = None
        self.transcripts = OrderedDict()  # (audio hash, VAD) -> (words, language)
        self.pipeline = CensorPipeline(log=self._log)
        threading.Thread(target=self._worker, daemon=True).start()

    def info(self):
        cuda = torch.cuda.is_available()
        return {
            "version": __version__,
            "device": torch.cuda.get_device_name(0) if cuda else None,
            "modes": [{"key": key, **MODE_INFO[key]} for key in MODES],
            "labels": [
                {"key": key, "label": label, "default": DEFAULT_THRESHOLDS[key]}
                for key, label in TOXICITY_LABELS.items()
            ],
            "disabled": DISABLED_THRESHOLD,
            "maxSeconds": MAX_SECONDS,
        }

    def submit(self, clip, options, filename):
        return self._enqueue(Job(clip, options, filename))

    def fix(self, parent, data):
        if parent.status != "done":
            raise BadRequest("that job hasn't finished")
        fixes = parse_fixes(data, parent)
        return self._enqueue(Job(parent.clip, parent.options, parent.filename, parent, fixes))

    def _enqueue(self, job):
        with self.lock:
            self.jobs[job.id] = job
            while len(self.jobs) > KEEP_JOBS:
                oldest = next(iter(self.jobs.values()))
                if oldest.status in ("queued", "running"):
                    break
                self.jobs.popitem(last=False)
            self.pending.append(job)
        self.queue.release()
        return job

    def _log(self, message):
        print(message)
        if self.current is not None:
            self.current.log.append(message)

    def _worker(self):
        while True:
            self.queue.acquire()
            with self.lock:
                job = self.pending.pop(0)
            self.current, job.status = job, "running"
            try:
                result = self._fix(job) if job.parent else self._process(job)
                for mode, output in result.outputs.items():
                    if mode not in job.audio:
                        job.audio[mode] = wav_bytes(output.audio, job.clip.sample_rate)
                job.censor = result
                job.result = self._describe(job, result)
                job.status = "done"
            except Exception as error:
                traceback.print_exc()
                job.error = f"{type(error).__name__}: {error}"
                job.status = "error"
            finally:
                self.current = None

    def _process(self, job):
        # The same clip with the same VAD setting gives the same transcript, so a
        # re-run (new modes, thresholds or words) skips Whisper.
        clip = job.clip
        key = (hashlib.sha1(clip.samples.tobytes()).hexdigest(), clip.sample_rate)
        key += (job.options.use_vad,)
        result = self.pipeline.process(clip, job.options, self.transcripts.get(key))
        self.transcripts[key] = (result.words, result.language)
        self.transcripts.move_to_end(key)
        while len(self.transcripts) > KEEP_JOBS:
            self.transcripts.popitem(last=False)
        return result

    def _fix(self, job):
        """Re-render the fixed modes; the others are the parent's, unchanged."""
        parent = job.parent.censor
        result = self.pipeline.render(job.clip, parent.words, job.fixes)
        for mode in parent.outputs:
            if mode not in result.outputs:
                job.audio[mode] = job.parent.audio[mode]
        result.outputs = {
            mode: result.outputs.get(mode) or parent.outputs[mode]
            for mode in MODES
            if mode in parent.outputs
        }
        result.language = parent.language
        job.parent = None  # don't keep a chain of older jobs alive
        return result

    @staticmethod
    def _describe(job, result):
        rate = job.clip.sample_rate
        return {
            "filename": job.filename,
            "sampleRate": rate,
            "seconds": round(result.seconds, 1),
            "language": result.language,
            "fixed": job.fixes is not None,
            "original": {
                "duration": round(job.clip.duration, 3),
                "waveform": waveform(job.clip.samples),
                "tokens": [
                    {"text": w["word"], "kind": "word", "original": None} for w in result.words
                ],
            },
            "outputs": {
                mode: {
                    "count": len(out.intervals),
                    "duration": round(len(out.audio) / rate, 3),
                    "waveform": waveform(out.audio),
                    "regions": [[round(a, 3), round(b, 3)] for a, b in out.regions],
                    "tokens": censored_tokens(result.words, out.intervals, mode),
                }
                for mode, out in result.outputs.items()
            },
        }


def make_handler(studio, port):
    allowed_hosts = {f"{host}:{port}" for host in LOCAL_HOSTS} | LOCAL_HOSTS

    class Handler(BaseHTTPRequestHandler):
        server_version = "FamilyFriend"

        def log_message(self, format, *args):  # keep the terminal quiet
            pass

        def _host_ok(self):
            # Rejects requests that reach this port under another host name (DNS rebinding).
            return self.headers.get("Host", "") in allowed_hosts

        def _send(self, status, body, content_type, extra_headers=()):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for name, value in extra_headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status, data):
            self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def _static(self, relative):
            file = (STATIC_DIR / relative).resolve()
            if (
                not file.is_relative_to(STATIC_DIR)
                or not file.is_file()
                or file.suffix.lower() not in CONTENT_TYPES
            ):
                return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            self._send(HTTPStatus.OK, file.read_bytes(), CONTENT_TYPES[file.suffix.lower()])

        def do_GET(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
            path = self.path.split("?", 1)[0]
            if path == "/api/info":
                return self._json(HTTPStatus.OK, studio.info())
            if path.startswith("/api/jobs/"):
                return self._job(path.removeprefix("/api/jobs/").split("/"))
            self._static("index.html" if path == "/" else path.lstrip("/"))

        def _job(self, parts):
            job = studio.jobs.get(parts[0])
            if job is None:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown or expired job"})
            if len(parts) == 1:
                return self._json(HTTPStatus.OK, job.summary())
            if parts[1:] == ["download.zip"] and job.status == "done":
                name = f"{file_stem(job.filename)}_familyfriend.zip"
                return self._send(
                    HTTPStatus.OK,
                    job.zip_bytes(),
                    "application/zip",
                    [("Content-Disposition", f'attachment; filename="{name}"')],
                )
            # /api/jobs/<id>/audio/<original|mode>.wav
            if len(parts) == 3 and parts[1] == "audio" and parts[2].endswith(".wav"):
                audio = job.audio.get(parts[2].removesuffix(".wav"))
                if audio is not None:
                    return self._send(HTTPStatus.OK, audio, "audio/wav")
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden host"})
            # Requiring JSON makes other web pages go through a CORS preflight,
            # which this server never allows.
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(
                    HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "expected application/json"}
                )
            path = self.path.split("?", 1)[0]
            fix = re.fullmatch(r"/api/jobs/(\w+)/fix", path)
            if path != "/api/jobs" and not fix:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
            parent = studio.jobs.get(fix.group(1)) if fix else None
            if fix and parent is None:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "unknown or expired job"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                return self._json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": "that file is too large (50 MB at most)"},
                )
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(data, dict):
                    raise BadRequest("expected a JSON object")
                if parent is not None:
                    return self._json(HTTPStatus.ACCEPTED, studio.fix(parent, data).summary())
                options = parse_options(data)
                filename = str(data.get("filename") or "audio.wav")[:200]
                clip = decode_audio(data.get("audio"), filename)
            except (BadRequest, json.JSONDecodeError) as error:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            job = studio.submit(clip, options, filename)
            self._json(HTTPStatus.ACCEPTED, job.summary())

    return Handler


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--port", type=int, default=7862)
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the browser automatically"
    )
    args = parser.parse_args()

    studio = Studio()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(studio, args.port))
    url = f"http://127.0.0.1:{args.port}"
    print(f"\nFamilyFriend is ready at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nBye!")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

"""The viewer's HTTP API end to end, with the real pipeline code and fake models."""

import base64
import io
import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
import soundfile as sf

from familyfriend.pipeline import CensorPipeline
from familyfriend.web import server

RATE = 16_000
TEXT = "Oh damn, the printer broke again. What a badass day."


class FakeCloner:
    def generate(self, reference_audio, ref_text, text, output_rate, speed=1.0):
        t = np.arange(int(0.6 * output_rate)) / output_rate
        return (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


class FakePipeline(CensorPipeline):
    """Whisper hears TEXT; rewrite flags the second sentence; F5 hums."""

    transcriptions = 0

    @staticmethod
    def _require_cuda():
        pass

    def _transcribe(self, clip, use_vad):
        FakePipeline.transcriptions += 1
        words = [
            {"word": w, "start": 0.2 + 0.5 * i, "end": 0.6 + 0.5 * i}
            for i, w in enumerate(TEXT.split())
        ]
        return words, None

    def _analyze(self, mode, words):
        if mode != "rewrite":
            return super()._analyze(mode, words)
        region = words[6:]
        return [
            {
                "start": region[0]["start"],
                "end": region[-1]["end"],
                "word": "What a badass day.",
                "replacement": "What a lovely day.",
                "label": "contextual_rewrite",
                "score": 1.0,
            }
        ]

    def _load_voice_cloner(self):
        self.voice_cloner = FakeCloner()


def wav_data_url(seconds=5.0):
    rng = np.random.default_rng(1)
    audio = (0.2 * rng.standard_normal(int(seconds * RATE))).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, audio, RATE, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buffer.getvalue()).decode()


@pytest.fixture(scope="module")
def api():
    studio = server.Studio()
    studio.pipeline = FakePipeline(log=studio._log)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(studio, 0))
    port = httpd.server_address[1]
    studio_handler = server.make_handler(studio, port)
    httpd.RequestHandlerClass = studio_handler
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{port}"
    httpd.shutdown()


def call(url, data=None, headers=None):
    body = json.dumps(data).encode() if data is not None else None
    request = urllib.request.Request(
        url, body, {"Content-Type": "application/json", **(headers or {})}
    )
    try:
        with urllib.request.urlopen(request) as response:
            return response.status, response.read(), response.headers
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers


def run_job(api, path="/api/jobs", **data):
    status, body, _ = call(api + path, data)
    assert status == 202, body
    job_id = json.loads(body)["id"]
    for _ in range(200):
        job = json.loads(call(f"{api}/api/jobs/{job_id}")[1])
        if job["status"] in ("done", "error"):
            assert job["status"] == "done", job["error"]
            return job
        time.sleep(0.05)
    raise TimeoutError


def test_info(api):
    status, body, _ = call(api + "/api/info")
    info = json.loads(body)
    assert status == 200
    assert [m["key"] for m in info["modes"]] == ["beep", "clone", "rewrite"]


def test_censor_fix_and_download(api):
    audio = wav_data_url()
    job = run_job(api, audio=audio, filename="my talk!.wav", words={"censor": "badass = awesome"})
    outputs = job["result"]["outputs"]
    assert outputs["beep"]["count"] == 2  # "damn" built in, "badass" from your words
    swaps = [t["text"] for t in outputs["clone"]["tokens"] if t["kind"] == "swap"]
    assert swaps == ["darn,", "awesome"]
    assert outputs["rewrite"]["tokens"][-1]["region"] == 0

    for name in ("original", "beep", "clone", "rewrite"):
        status, body, headers = call(f"{api}/api/jobs/{job['id']}/audio/{name}.wav")
        assert status == 200 and body[:4] == b"RIFF"

    status, body, headers = call(f"{api}/api/jobs/{job['id']}/download.zip")
    assert status == 200
    assert 'filename="my_talk_familyfriend.zip"' in headers["Content-Disposition"]
    names = zipfile.ZipFile(io.BytesIO(body)).namelist()
    assert "my_talk_original.wav" in names and "my_talk_clone_transcript.txt" in names
    report = zipfile.ZipFile(io.BytesIO(body)).read("my_talk_beep_transcript.txt").decode()
    assert "Oh [BEEP] the printer" in report

    # Fix: beep "printer" too and un-beep "damn,"; drop the rewrite. Clone is untouched.
    fixed = run_job(api, f"/api/jobs/{job['id']}/fix", fixes={"beep": [3, 8], "rewrite": []})
    result = fixed["result"]
    assert result["fixed"] is True
    assert "Re-rendering with your fixes..." in fixed["log"]
    beeped = [t["original"] for t in result["outputs"]["beep"]["tokens"] if t["kind"] == "beep"]
    assert beeped == ["printer", "badass"]
    assert result["outputs"]["rewrite"]["count"] == 0
    assert result["outputs"]["clone"] == outputs["clone"]
    same = call(f"{api}/api/jobs/{fixed['id']}/audio/clone.wav")[1]
    assert same == call(f"{api}/api/jobs/{job['id']}/audio/clone.wav")[1]


def test_same_clip_reuses_the_transcript(api):
    audio = wav_data_url(4.0)
    before = FakePipeline.transcriptions
    run_job(api, audio=audio, modes=["beep"])
    again = run_job(api, audio=audio, modes=["beep"], words={"allow": "damn"})
    assert FakePipeline.transcriptions == before + 1
    assert "Reusing the transcript from the last run of this clip." in again["log"]
    assert again["result"]["outputs"]["beep"]["count"] == 0  # damn allowed, badass not listed


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"modes": ["shout"]}, "modes must be"),
        ({"words": {"censor": "two words"}}, "Words to censor, line 1"),
        ({"words": {"allow": "ok = no"}}, "Words to allow, line 1"),
        ({"audio": "data:audio/wav;base64,!!"}, "not valid base64"),
    ],
)
def test_bad_requests(api, data, message):
    status, body, _ = call(api + "/api/jobs", {"audio": wav_data_url(1.0), **data})
    assert status == 400
    assert message in json.loads(body)["error"]


def test_bad_fixes(api):
    job = run_job(api, audio=wav_data_url(2.0), modes=["beep"])
    for fixes, message in [({"clone": [1]}, "no clone result"), ({"beep": [99]}, "unknown word")]:
        status, body, _ = call(f"{api}/api/jobs/{job['id']}/fix", {"fixes": fixes})
        assert status == 400 and message in json.loads(body)["error"]
    assert call(f"{api}/api/jobs/nope/fix", {"fixes": {"beep": []}})[0] == 404


def test_other_hosts_and_forms_are_refused(api):
    assert call(api + "/api/info", headers={"Host": "evil.example"})[0] == 403
    request = urllib.request.Request(api + "/api/jobs", b"a=b", {"Content-Type": "text/plain"})
    with pytest.raises(urllib.error.HTTPError) as error:
        urllib.request.urlopen(request)
    assert error.value.code == 415

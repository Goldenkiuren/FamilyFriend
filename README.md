# FamilyFriend

*[Leia em português](README.pt-BR.md)*

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)](#requirements)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

**FamilyFriend censors toxic speech in audio, fully offline: with a beep, a milder word, or
an LLM rewrite spoken in the speaker's own cloned voice.**

![A clip dropped into the FamilyFriend viewer, two words added to the word list, the clip censored three ways, two edits fixed by clicking, and the interface switched to Portuguese](assets/demo.gif)

<sub>Recorded automatically in headless Chrome against the real models on an RTX 4080 SUPER;
the model wait is sped up 3× and the rest 1.25×. The pointer is drawn by the recorder. The
clip is a made-up rant, synthesized with F5-TTS's bundled example voice.</sub>

Built for the Deep Learning course at UFRGS (2026). Code by Augusto Mattei Grohmann.

## Results

The demo clip in the GIF (29 s, all three modes, with `idiots = goofballs` and
`stupid = silly` added to the word list), on an RTX 4080 SUPER:

| Mode | Edits | Excerpt of the censored transcript |
|------|-------|------------------------------------|
| Beep | 5 words beeped | "so the ███ printer jammed again, and this ███ thing ate my whole report" |
| Synonym clone | 5 words swapped | "the darn printer jammed again … that office are worthless goofballs" |
| Contextual rewrite | 1 passage rewritten | "the team behind that department is full of resourceful geniuses who always find solutions" |

| Run | Time |
|-----|------|
| First job after the server starts, all three modes (weights in the OS file cache) | 22–26 s |
| The same, with the weights read from a cold disk | 70 s |
| Re-render after a fix: beep only / beep and synonym clone | under 0.1 s / 4.3 s |

The test suite (38 tests) runs the word list, the transcript helpers, the language check,
the DSP splicing and the viewer's HTTP API with fake models, in about 5 seconds and without a
GPU.

## How it works

### Censor modes

| # | Mode | What it does | Engine |
|---|------|--------------|--------|
| 1 | **Beep** | Beeps over each profane word, tightened to the word's real acoustic boundaries. | Dictionary + DSP |
| 2 | **Synonym clone** | Swaps each profane word for a milder synonym and re-speaks the phrase in the speaker's voice. | Dictionary + F5-TTS |
| 3 | **Contextual rewrite** | Detects hateful or abusive *sentences*, rewrites them to neutralize the intent, and re-speaks them in the speaker's voice. | RoBERTa + Qwen 2.5 + F5-TTS |

Any combination of the three can run on the same clip, side by side.

### Pipeline

```mermaid
flowchart LR
    A[Audio file / mic] --> B["Whisper large-v3<br/>word timestamps"]
    B --> C{Mode}
    C -->|1, 2| D["Dictionary match<br/>+ your words"]
    C -->|3| E["RoBERTa<br/>windowed detection"]
    E --> F["Qwen 2.5 rewrite<br/>+ verify loop"]
    D -->|1| G[Beep DSP]
    D -->|2| H[F5-TTS voice clone]
    F --> H
    G --> I["Splice into original<br/>equal-power crossfades"]
    H --> I
    I --> J[Censored audio + transcripts]
    J -.->|fix by clicking| I
```

1. **Transcription.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) `large-v3`
   produces word-level timestamps. Whisper gets a 16 kHz copy; all editing happens at the
   recording's native sample rate, so output quality is preserved. Whisper also guesses the
   language, and a warning is shown when the speech doesn't sound like English.
2. **Detection.** Modes 1 and 2 use a curated profanity dictionary, extended by the user's
   own word list. Mode 3 scores text with
   [`unitary/unbiased-toxic-roberta`](https://huggingface.co/unitary/unbiased-toxic-roberta)
   across seven labels, each with its own sensitivity slider.
3. **Editing.** Only the toxic spans are touched. Cuts are placed in real pauses (energy
   valleys), regenerated speech is loudness-matched to what it replaces, and everything is
   spliced back with equal-power crossfades so surrounding audio and ambience stay intact.
4. **Fixing.** Corrections made by clicking the transcript go straight back to the editing
   step: the transcript and the analysis are reused, so only the audio of the changed modes is
   rendered again. Re-running the same clip with other modes, thresholds or words also skips
   Whisper.

### Inside the contextual rewrite (mode 3)

- **Phrase grouping.** Words are grouped into phrases at pauses and sentence punctuation.
- **Windowed detection.** Each phrase is scored as a whole *and* in overlapping ~10-word
  windows, so a short hateful span is not diluted by a long sentence.
- **Region merging.** Consecutive toxic phrases become one region, rewritten as a coherent
  passage.
- **Context-aware rewrite.** [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
  rewrites the region with the neighbouring sentences as read-only context, so the result
  flows into the surrounding narrative.
- **Verify loop.** The rewrite is cleaned, passed through the dictionary and re-scored by
  RoBERTa. The first attempt is greedy (reproducible); failures are retried with sampling, then
  fall back to a neutral sentence. Retries and fallbacks are reported in the progress log.
- **Voice reference.** F5-TTS clones the speaker from a short (~6 s) clip of the region
  itself. Longer references make F5 echo or repeat them.
- **VRAM budgeting.** Whisper is released after transcription and the NLP models are parked in
  system RAM before F5-TTS loads, so the models never all sit in VRAM at once.

## Getting started

### Requirements

- **NVIDIA GPU with CUDA**, ~11 GB of free VRAM for mode 3 (modes 1 and 2 need much less).
  CPU is not supported.
- **Python 3.12** and [uv](https://github.com/astral-sh/uv).
- **Internet on first run**: several GB of model weights are downloaded from Hugging Face.
- **A browser** for the viewer. Recording needs microphone permission.

### Install

```bash
git clone https://github.com/Goldenkiuren/FamilyFriend.git
cd FamilyFriend
uv sync
```

### The viewer

```bash
uv run familyfriend-web
```

It opens `http://127.0.0.1:7862`; the models load on the first job, and the server only
listens on this computer. Drop an audio file (`.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`) or
record from the mic, pick the modes and press **Censor it!** Each mode gets a card with a
player, a waveform with the edits marked, a download link and the censored transcript; hover a
highlight to see what was said.

- **Your words.** Words the built-in dictionary lacks go in *Also censor*, one per line;
  `word = swap` sets what the synonym clone says instead (without one it says "bleep"). Words
  in *Never censor* are left alone even if the dictionary has them. Both lists are kept in the
  browser.
- **Fix by clicking.** With this toggle on, clicking a word in the beep or synonym-clone
  transcript censors or restores it, and clicking a rewrite restores what was said. Fixes are
  shown dashed until **Apply** re-renders them, usually in a few seconds.
- **All files (zip).** Downloads the original, every censored version and a transcript per
  mode.
- **English and Portuguese.** Switch in the title bar, or open the page with `?lang=pt`.

### The command line

```bash
uv run familyfriend-censor talk.mp3 -o out/                   # all three modes
uv run familyfriend-censor talk.mp3 --modes beep clone --words my_words.txt
```

It writes `<name>_<mode>.wav` plus a transcript for each mode. The `--words` file uses the
viewer's format, with `!` marking a word never to censor:

```text
badass = awesome    # censor; the synonym clone says "awesome"
frick               # censor; the synonym clone says "bleep"
!ass                # never censor (a donkey)
```

### Tests

```bash
uv run pytest
uv run ruff check .
```

## Project layout

```
src/familyfriend/
  web/              browser viewer: local server + pixel page (familyfriend-web)
  cli.py            command-line batch censoring (familyfriend-censor)
  pipeline.py       orchestration: transcribe → analyze → render, and re-render for fixes
  toxicity.py       dictionary matching, RoBERTa detection, Qwen rewrite + verify
  audio_censor.py   DSP: beeps, pause detection, loudness matching, crossfade splicing
  voice_cloner.py   F5-TTS zero-shot voice cloning wrapper
  transcript.py     pure helpers over Whisper word lists: tokens, fixes, transcripts
  wordlist.py       the user's own words to censor or allow
  synonyms.py       profanity → synonym dictionary
  config.py         sample rates, model ids, default thresholds
tests/              unit tests and an HTTP API test with fake models
assets/             demo GIF, viewer screenshot and audio examples
```

## Limitations

- **English only.** Whisper is pinned to English, and the classifier and dictionary are
  English. Other languages get a warning, not a translation.
- **Mode 3 rewrites whole sentences.** Consecutive flagged sentences are merged into one
  passage, so a mild swear word next to an insult is rewritten along with it; in the demo,
  four of the clip's six phrases became one cheerful passage. Detection depends on RoBERTa's
  judgment, so some hateful content can slip through, and long rewrites can wander or leave a
  small artifact. Modes 1 and 2 are the most robust.
- **Single words only.** The dictionary and the word list match one word at a time, not
  phrases.
- **One job at a time.** The viewer queues jobs for its single GPU and keeps the last four in
  memory, so older results expire.

## License

The FamilyFriend source code is released under the [MIT License](LICENSE). The models it
downloads have their own licenses, some of them non-commercial:

| Model | License |
|-------|---------|
| [F5-TTS](https://huggingface.co/SWivid/F5-TTS) weights | CC BY-NC 4.0 (non-commercial) |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Qwen Research License |
| [unbiased-toxic-roberta](https://huggingface.co/unitary/unbiased-toxic-roberta) | Apache 2.0 |
| [faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT |

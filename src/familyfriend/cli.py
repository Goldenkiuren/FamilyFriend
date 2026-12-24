"""Censor audio files from the command line.

    familyfriend-censor talk.mp3                      # all three modes
    familyfriend-censor talk.mp3 --modes beep clone -o out/
    familyfriend-censor talk.mp3 --words my_words.txt # your own words to censor or allow

Writes <name>_<mode>.wav (plus a transcript) for each mode into the output folder.
"""

import argparse
from pathlib import Path

from familyfriend.config import AUDIO_EXTENSIONS, DEFAULT_THRESHOLDS, MODES
from familyfriend.pipeline import CensorPipeline, Options, load_audio_file, save_results
from familyfriend.wordlist import parse_word_list


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="audio files to censor")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs"),
        help="output folder (default: outputs/)",
    )
    parser.add_argument(
        "--format",
        choices=[e.lstrip(".") for e in AUDIO_EXTENSIONS],
        default="wav",
        help="output audio format (default: wav)",
    )
    parser.add_argument(
        "--no-vad",
        action="store_true",
        help="disable Whisper's VAD filter (better for music or noisy audio)",
    )
    parser.add_argument(
        "--no-transcripts", action="store_true", help="do not write .txt transcripts"
    )
    parser.add_argument(
        "--words",
        type=Path,
        metavar="FILE",
        help='your own words, one per line: "word", "word = replacement" or "!word" '
        "(never censor it)",
    )
    args = parser.parse_args()

    words = None
    if args.words:
        try:
            words = parse_word_list(args.words.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            parser.error(f"--words {args.words}: {error}")

    pipeline = CensorPipeline()
    options = Options(
        modes=tuple(args.modes), thresholds=dict(DEFAULT_THRESHOLDS), use_vad=not args.no_vad
    )
    if words is not None:
        options.words = words
    for path in args.inputs:
        print(f"\n== {path}")
        clip = load_audio_file(path)
        result = pipeline.process(clip, options)
        for written in save_results(
            result,
            clip,
            args.output,
            path.stem,
            f".{args.format}",
            transcripts=not args.no_transcripts,
        ):
            print(f"   wrote {written}")


if __name__ == "__main__":
    main()

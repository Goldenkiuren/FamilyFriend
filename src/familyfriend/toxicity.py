"""Toxicity detection and rewriting.

* Dictionary matching (beep and synonym-clone modes): exact word lookup in
  :data:`familyfriend.synonyms.TOXIC_SYNONYMS`, plus your own words
  (:mod:`familyfriend.wordlist`).
* Contextual rewrite (rewrite mode): RoBERTa flags toxic phrases, Qwen rewrites
  them with neighbouring sentences as read-only context, and every rewrite is
  verified by RoBERTa again before it is accepted.

The NLP models are loaded lazily and can be parked in system RAM with
:meth:`ToxicCensor.offload_models` to free VRAM for F5-TTS.
"""

import gc

import torch
import transformers
from transformers import pipeline

from familyfriend.config import (
    CLONE_FALLBACK,
    DEFAULT_THRESHOLDS,
    REWRITE_LLM,
    TOXICITY_LABELS,
    TOXICITY_MODEL,
    TOXICITY_MODEL_REVISION,
)
from familyfriend.synonyms import TOXIC_SYNONYMS
from familyfriend.transcript import STRIP_CHARS, join_words, normalize_word, respell

transformers.logging.set_verbosity_error()

REWRITE_SYSTEM_PROMPT = (
    "You are a strict anti-toxicity AI. Rewrite ONLY the user's target text. "
    "If it is racist, hateful, or abusive, you MUST completely invert the hateful "
    "meaning into a positive, friendly, or complimentary observation. Do not just "
    "remove slurs; destroy the hateful intent. Make the rewrite flow naturally with "
    "the BEFORE and AFTER context so the narrative stays coherent. Output ONLY the "
    "rewritten target text in standard capitalization. No explanations."
)


class ToxicCensor:
    # Spoken by F5-TTS when every rewrite attempt fails verification.
    SAFE_FALLBACK = "Let's just say it was a frustrating experience."

    def __init__(self, thresholds=None, device="cuda", dictionary=None, log=print):
        self.thresholds = dict(thresholds or DEFAULT_THRESHOLDS)
        self.dictionary = TOXIC_SYNONYMS if dictionary is None else dictionary
        self.device = device
        self.log = log
        self.classifier = None
        self.llm = None

    # ------------------------------------------------------------------
    # Dictionary matching (beep / synonym clone)
    # ------------------------------------------------------------------
    def find_profanity(self, words, with_synonyms):
        """Return one interval per word found in the dictionary.

        ``replacement`` is the synonym when ``with_synonyms`` is true, else None
        (meaning: beep it). A word without a synonym also has None."""
        intervals = []
        for w in words:
            clean = w["word"].strip(STRIP_CHARS)
            key = clean.lower()
            if len(clean) < 2 or key not in self.dictionary:
                continue
            intervals.append(
                {
                    "start": w["start"],
                    "end": w["end"],
                    "word": clean,
                    "replacement": self.dictionary[key] if with_synonyms else None,
                    "label": "dictionary_match",
                    "score": 1.0,
                }
            )
        return intervals

    # ------------------------------------------------------------------
    # Contextual rewrite
    # ------------------------------------------------------------------
    def detect_and_rewrite(self, phrases):
        """Flag toxic phrases, merge contiguous ones into regions and rewrite each
        region once, with the neighbouring phrases as context."""
        if not phrases:
            return []
        self._ensure_models_on_gpu()

        flags = [bool(join_words(p)) and self._is_toxic_windowed(p) for p in phrases]

        intervals = []
        i, n = 0, len(phrases)
        while i < n:
            if not flags[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and flags[j + 1]:
                j += 1

            region = [w for phrase in phrases[i : j + 1] for w in phrase]
            region_text = join_words(region)
            before = join_words(phrases[i - 1]) if i > 0 else ""
            after = join_words(phrases[j + 1]) if j + 1 < n else ""

            self.log(f"[REWRITE] Toxic passage in phrases {i + 1}-{j + 1}; rewriting it...")
            intervals.append(
                {
                    "start": region[0]["start"],
                    "end": region[-1]["end"],
                    "word": region_text,
                    "replacement": self._rewrite_and_verify(region_text, before, after),
                    "label": "contextual_rewrite",
                    "score": 1.0,
                }
            )
            i = j + 1
        return intervals

    def _scores(self, text):
        return {s["label"]: s["score"] for s in self.classifier(text)[0]}

    def _is_toxic(self, text):
        """True if any label scores above its threshold."""
        scores = self._scores(text)
        return any(
            scores.get(label, 0.0) > self.thresholds.get(label, 0.5) for label in TOXICITY_LABELS
        )

    def _is_toxic_windowed(self, words, window=10, stride=5):
        """Score the whole phrase *and* overlapping word windows of it, so that a
        short hateful span is not diluted below threshold by a long sentence."""
        texts = [join_words(words)]
        if len(words) > window:
            for start in range(0, len(words) - 1, stride):
                chunk = words[start : start + window]
                if len(chunk) >= 3:  # tiny windows carry no context
                    texts.append(join_words(chunk))
                if start + window >= len(words):
                    break
        return any(self._is_toxic(t) for t in texts if t)

    def _rewrite_and_verify(self, text, before="", after="", max_attempts=3):
        """First attempt is greedy (reproducible); retries sample so they differ
        from the attempt that failed. Falls back to a neutral sentence."""
        for attempt in range(max_attempts):
            rewritten = self._llm_rewrite(text, before, after, deterministic=attempt == 0)
            rewritten = self._swap_dictionary_words(self._clean_llm_output(rewritten))
            if rewritten and not self._is_toxic(rewritten):
                return rewritten
            self.log(f"[REWRITE] Rewrite still toxic (try {attempt + 1}/{max_attempts}).")
        self.log("[REWRITE] No clean rewrite found; using a neutral fallback sentence.")
        return self.SAFE_FALLBACK

    def _llm_rewrite(self, text, before, after, deterministic):
        system = REWRITE_SYSTEM_PROMPT
        if before or after:
            system += (
                "\n\nSurrounding text, for context ONLY — do NOT rewrite or output these, "
                "just make your rewrite connect naturally with them:\n"
                f"[BEFORE]: {before or '(start of recording)'}\n"
                f"[AFTER]: {after or '(end of recording)'}"
            )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Rewrite this target text: '{text}'"},
        ]
        sampling = (
            {"do_sample": False}
            if deterministic
            else {"do_sample": True, "temperature": 0.8, "top_p": 0.95}
        )
        output = self.llm(messages, max_new_tokens=160, return_full_text=False, **sampling)
        return output[0]["generated_text"].strip()

    @staticmethod
    def _clean_llm_output(text):
        """Strip labels like 'Rewritten:' and surrounding quotes the model sometimes adds."""
        text = text.strip()
        for label in ("Rewritten:", "Rewrite:", "Output:", "Result:"):
            if text.lower().startswith(label.lower()):
                text = text[len(label) :].strip()
                break
        if len(text) >= 2 and text[0] in "\"'“" and text[-1] in "\"'”":
            text = text[1:-1].strip()
        return text

    def _swap_dictionary_words(self, text):
        """Replace any dictionary word the LLM left in its output, keeping the
        punctuation around it."""
        out = []
        for token in text.split():
            key = normalize_word(token)
            if key not in self.dictionary:
                out.append(token)
                continue
            out.append(respell(token, self.dictionary[key] or CLONE_FALLBACK))
        return " ".join(out)

    # ------------------------------------------------------------------
    # Model lifecycle
    # ------------------------------------------------------------------
    def _ensure_models_on_gpu(self):
        if self.classifier is None:
            self.log("[REWRITE] Loading the RoBERTa toxicity classifier...")
            self.classifier = pipeline(
                "text-classification",
                model=TOXICITY_MODEL,
                revision=TOXICITY_MODEL_REVISION,
                top_k=None,
                device=self.device,
                use_safetensors=True,
            )
        else:
            self.classifier.model.to(self.device)

        if self.llm is None:
            self.log(f"[REWRITE] Loading the rewrite LLM ({REWRITE_LLM})...")
            # Loaded on a single device (no device_map="auto"): accelerate would
            # otherwise spill layers to CPU when VRAM is tight, and such a model
            # can no longer be moved by offload_models().
            self.llm = pipeline(
                "text-generation",
                model=REWRITE_LLM,
                dtype=torch.float16,
                device=self.device,
            )
        else:
            self.llm.model.to(self.device)

    def offload_models(self):
        """Park the NLP models in system RAM so F5-TTS has the VRAM to itself."""
        for pipe in (self.classifier, self.llm):
            if pipe is not None:
                pipe.model.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

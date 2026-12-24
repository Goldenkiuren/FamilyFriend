"""Central configuration: sample rates, model identifiers and default thresholds."""

# --- Audio -------------------------------------------------------------------
WHISPER_SAMPLE_RATE = 16_000  # Whisper requires 16 kHz mono input
AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a")

# --- Models ------------------------------------------------------------------
WHISPER_MODEL = "large-v3"
WHISPER_LANGUAGE = "en"

TOXICITY_MODEL = "unitary/unbiased-toxic-roberta"
# Pinned on purpose: this PR revision ships safetensors weights.
TOXICITY_MODEL_REVISION = "refs/pr/4"

REWRITE_LLM = "Qwen/Qwen2.5-3B-Instruct"

# --- Censor modes ------------------------------------------------------------
MODE_BEEP = "beep"
MODE_CLONE = "clone"
MODE_REWRITE = "rewrite"
MODES = (MODE_BEEP, MODE_CLONE, MODE_REWRITE)
TTS_MODES = (MODE_CLONE, MODE_REWRITE)
# Said by the clone mode for a censored word that has no milder synonym.
CLONE_FALLBACK = "bleep"

MODE_INFO = {
    MODE_BEEP: {
        "label": "Beep",
        "engine": "dictionary + DSP",
        "about": "Beeps over each profane word.",
    },
    MODE_CLONE: {
        "label": "Synonym clone",
        "engine": "dictionary + F5-TTS",
        "about": "Swaps each profane word for a milder one, in the speaker's own voice.",
    },
    MODE_REWRITE: {
        "label": "Contextual rewrite",
        "engine": "RoBERTa + Qwen 2.5 + F5-TTS",
        "about": "Rewrites hateful sentences to neutralize them, in the speaker's own voice.",
    },
}

# --- Toxicity thresholds -----------------------------------------------------
# A label fires when its RoBERTa score is strictly greater than its threshold,
# so a threshold of 1.0 disables that label.
DISABLED_THRESHOLD = 1.0

TOXICITY_LABELS = {
    "toxicity": "General toxicity",
    "identity_attack": "Identity attacks",
    "severe_toxicity": "Severe toxicity",
    "obscene": "Obscenity",
    "insult": "Insults",
    "threat": "Threats",
    "sexual_explicit": "Sexual content",
}

DEFAULT_THRESHOLDS = {
    "toxicity": DISABLED_THRESHOLD,
    "identity_attack": 0.5,
    "severe_toxicity": 0.5,
    "obscene": 0.5,
    "insult": 0.5,
    "threat": 0.5,
    "sexual_explicit": 0.5,
}

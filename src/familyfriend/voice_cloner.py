"""Thin wrapper around F5-TTS for zero-shot voice cloning."""

import os
import tempfile

import numpy as np
import soundfile as sf
import torch
import torchaudio
from f5_tts.api import F5TTS

F5_SAMPLE_RATE = 24_000  # F5-TTS generates at 24 kHz


class VoiceCloner:
    def __init__(self, device="cuda"):
        # Weights are downloaded automatically on first use.
        self.tts = F5TTS(device=device)
        self.device = device

    def generate(
        self,
        reference_audio,
        ref_text,
        text,
        output_rate,
        speed=1.0,
        nfe_step=48,
        cfg_strength=2.0,
        target_rms=0.1,
    ):
        """Speak ``text`` in the voice of ``reference_audio``.

        Args:
            reference_audio: mono float32 clip of the speaker at ``output_rate``.
                A few seconds is ideal; much longer references tend to be echoed.
            ref_text: exact transcript of ``reference_audio`` (required by F5).
            text: what to say. Passing a whole phrase, not a single word, gives
                natural coarticulation and intonation.
            output_rate: sample rate of both the reference and the returned audio.
            speed: F5 speaking-rate multiplier.
            nfe_step: flow-matching steps (higher = better quality, slower).

        Returns:
            Mono float32 numpy array at ``output_rate``.
        """
        # F5's API reads the reference from a file path.
        fd, ref_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            sf.write(ref_path, reference_audio, int(output_rate))
            result = self.tts.infer(
                ref_file=ref_path,
                ref_text=ref_text,
                gen_text=text,
                nfe_step=nfe_step,
                cfg_strength=cfg_strength,
                remove_silence=False,
                target_rms=target_rms,
                speed=speed,
                show_info=lambda *a, **k: None,
            )
        finally:
            os.remove(ref_path)

        wav = np.asarray(result[0] if isinstance(result, tuple) else result, dtype=np.float32)
        if int(output_rate) == F5_SAMPLE_RATE:
            return wav
        tensor = torch.as_tensor(wav, device=self.device).unsqueeze(0)
        resampled = torchaudio.functional.resample(tensor, F5_SAMPLE_RATE, int(output_rate))
        return resampled.squeeze(0).cpu().numpy()

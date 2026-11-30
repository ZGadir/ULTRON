"""Local Smart Turn v3.2 CPU inference using the existing Whisper frontend."""
from functools import lru_cache
from math import gcd, isfinite

import numpy as np


SAMPLE_RATE = 16000
CONTEXT_SECONDS = 8
EVALUATE_AFTER_SECONDS = 0.7
MAX_PAUSE_SECONDS = 3.0
# Require a confident completion before shortening the ordinary pause.
COMPLETE_THRESHOLD = 0.85


class SmartTurn:
    def __init__(self, model_path):
        import onnxruntime as ort
        from faster_whisper.feature_extractor import FeatureExtractor

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.features = FeatureExtractor(chunk_length=CONTEXT_SECONDS)

    def probability(self, audio, rate):
        # Match Smart Turn's left padding and waveform normalization.
        audio = audio[-CONTEXT_SECONDS * rate:]
        if rate != SAMPLE_RATE:
            from scipy.signal import resample_poly

            divisor = gcd(rate, SAMPLE_RATE)
            audio = resample_poly(audio, SAMPLE_RATE // divisor, rate // divisor)
        size = CONTEXT_SECONDS * SAMPLE_RATE
        audio = audio[-size:]
        audio = np.pad(audio, (size - len(audio), 0))
        audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        features = self.features(audio, padding=0)[None, :]
        score = float(self.session.run(None, {"input_features": features})[0].item())
        if not isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Invalid Smart Turn completion probability.")
        return score


@lru_cache(maxsize=1)
def load_smart_turn(model_path):
    return SmartTurn(model_path)

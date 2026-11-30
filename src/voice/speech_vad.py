"""Streaming adapter for Faster-Whisper's bundled Silero v6 ONNX model."""
from math import gcd

import numpy as np


class StreamingSilero:
    def __init__(self, rate):
        from faster_whisper.vad import get_vad_model

        self.session = get_vad_model().session
        if {item.name for item in self.session.get_inputs()} != {'input', 'h', 'c'}:
            raise RuntimeError("Unsupported Silero ONNX input signature.")
        self.h = np.zeros((1, 1, 128), dtype=np.float32)
        self.c = np.zeros_like(self.h)
        self.context = np.zeros(64, dtype=np.float32)
        self.pending = np.empty(0, dtype=np.float32)
        self.resample = None
        if rate != 16000:
            from scipy.signal import resample_poly

            divisor = gcd(rate, 16000)
            up, down = 16000 // divisor, rate // divisor
            self.resample = lambda block: resample_poly(block, up, down, padtype='line')
        self.rate = rate
        self.input_samples = 0

    def probability(self, block):
        samples = block.ravel()
        if self.resample is not None:
            # Account for fractional output samples across successive device blocks.
            previous = self.input_samples * 16000 // self.rate
            self.input_samples += len(samples)
            count = self.input_samples * 16000 // self.rate - previous
            samples = self.resample(samples)[:count]
        self.pending = np.concatenate((self.pending, samples))
        if len(self.pending) < 512:
            return None

        # The listener supplies roughly 30 ms at a time, so at most one 32 ms
        # model frame is ready on each call.
        frame, self.pending = self.pending[:512], self.pending[512:]
        model_input = np.concatenate((self.context, frame))[None, :]
        output, self.h, self.c = self.session.run(
            None, {'input': model_input, 'h': self.h, 'c': self.c}
        )
        self.context = frame[-64:]
        return float(output.item())

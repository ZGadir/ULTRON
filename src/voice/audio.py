from pathlib import Path
import os
import re

ROOT = Path(__file__).resolve().parents[3]
# project/src/voice/audio.py -> ULTRON root
os.environ.setdefault('HF_HOME', str(ROOT / 'cache' / 'huggingface'))
os.environ['ONNX_PROVIDER'] = 'CPUExecutionProvider'

VOICES = ('bm_george', 'bm_daniel', 'bm_lewis', 'am_onyx', 'am_michael', 'af_heart')

class Audio:
    def __init__(self):
        self.whisper = None
        self.kokoro = None
        self.stream = None
        self.frames = []
        self.count = 0
        self.rate = 16000

    def start(self):
        import sounddevice as sd
        self.frames = []
        self.count = 0
        # Use device's native rate; some Windows microphones reject 16 kHz.
        self.rate = int(sd.query_devices(kind='input')['default_samplerate'])
        def callback(indata, frames, time, status):
            remaining = self.rate * 60 - self.count
            if remaining > 0:
                block = indata[:remaining].copy()
                self.frames.append(block)
                self.count += len(block)
        stream = sd.InputStream(samplerate=self.rate, channels=1, dtype='float32', callback=callback)
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self.stream = stream

    def stop(self):
        import numpy as np
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None
        if not self.frames:
            return np.array([], dtype=np.float32)
        audio = np.concatenate(self.frames).ravel()
        self.frames = []
        if self.rate != 16000:
            from scipy.signal import resample_poly
            from math import gcd
            divisor = gcd(self.rate, 16000)
            audio = resample_poly(audio, 16000 // divisor, self.rate // divisor).astype(np.float32)
        return audio

    def transcribe(self, audio):
        if len(audio) < 4000:
            return ''
        if self.whisper is None:
            from faster_whisper import WhisperModel
            self.whisper = WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=4,
                                        download_root=str(ROOT / 'models' / 'whisper'))
        segments, _ = self.whisper.transcribe(audio, language='en', beam_size=1, vad_filter=True)
        return ' '.join(s.text.strip() for s in segments).strip()

    def speak(self, text, voice):
        import sounddevice as sd
        if self.kokoro is None:
            from kokoro_onnx import Kokoro
            path = ROOT / 'models' / 'kokoro'
            self.kokoro = Kokoro(str(path / 'kokoro-v1.0.onnx'), str(path / 'voices-v1.0.bin'))
        text = re.sub(r'[*`#_]', '', text).strip()
        if text:
            samples, rate = self.kokoro.create(text, voice=voice, speed=0.98, lang='en-gb' if voice.startswith('b') else 'en-us')
            sd.play(samples, rate)
            sd.wait()

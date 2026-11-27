from pathlib import Path
import os
import re

ROOT = Path(__file__).resolve().parents[3]
# project/src/voice/audio.py -> ULTRON root
os.environ.setdefault('HF_HOME', str(ROOT / 'cache' / 'huggingface'))
os.environ['ONNX_PROVIDER'] = 'CPUExecutionProvider'

VOICES = ('bm_george', 'bm_daniel', 'bm_lewis', 'am_onyx', 'am_michael', 'af_heart')

class Audio:
    # Initialise the speech model references and recording state.
    # The chat window creates one instance to reuse models across voice turns.
    def __init__(self):
        self.whisper = None
        self.kokoro = None
        self.stream = None
        self.frames = []
        self.count = 0
        self.rate = 16000
        # Store the selected audio devices for recording and playback.
        # None uses the default device provided by sounddevice.
        self.input_device = None
        self.output_device = None

    def get_devices(self):
        # Discover available audio devices for the settings dropdowns.
        # Include driver names to distinguish duplicate devices.
        import sounddevice as sd

        inputs = {'System Default': None}
        outputs = {'System Default': None}
        hostapis = sd.query_hostapis()
        for index, device in enumerate(sd.query_devices()):
            driver = hostapis[device['hostapi']]['name']
            name = f"{index}: {device['name']} ({driver})"
            if device['max_input_channels'] > 0:
                inputs[name] = index
            if device['max_output_channels'] > 0:
                outputs[name] = index
        return inputs, outputs

    # Open and start a mono microphone stream at the device's native sample rate.
    # The microphone button calls this at the beginning of each recording.
    def start(self):
        import sounddevice as sd
        self.frames = []
        self.count = 0
        # Use device's native rate; some Windows microphones reject 16 kHz.
        self.rate = int(sd.query_devices(
            device=self.input_device,
            kind='input'
        )['default_samplerate'])
        # Copy incoming audio blocks into the buffer, up to 60 seconds of samples.
        # Sounddevice calls this during recording so Stop can collect the captured audio.
        def callback(indata, frames, time, status):
            remaining = self.rate * 60 - self.count
            if remaining > 0:
                block = indata[:remaining].copy()
                self.frames.append(block)
                self.count += len(block)
        stream = sd.InputStream(
            device=self.input_device,
            samplerate=self.rate,
            channels=1,
            dtype='float32',
            callback=callback
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self.stream = stream

    # Close the input stream and return the captured audio at 16 kHz.
    # Speech recognition uses the resulting samples as Whisper input.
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

    def listen_once(self, threshold=0.015, stop_event=None):
        # Automatically capture one spoken message using microphone
        # volume and silence detection, without pressing Stop.
        import numpy as np
        import sounddevice as sd
        from collections import deque

        if self.stream is not None:
            raise RuntimeError("Manual recording is already active.")

        rate = int(sd.query_devices(
            device=self.input_device,
            kind='input'
        )['default_samplerate'])
        block_size = int(rate * 0.03)

        # Retain recent audio so the beginning of speech is not clipped.
        recent = deque(maxlen=10)
        chunks = []

        started = False
        consecutive = 0
        silence = 0
        waited = 0
        recorded = 0

        with sd.InputStream(
            device=self.input_device,
            samplerate=rate,
            channels=1,
            dtype='float32',
            blocksize=block_size
        ) as stream:

            while True:
                if stop_event is not None and stop_event.is_set():
                    return np.array([], dtype=np.float32)

                block, _ = stream.read(block_size)

                # Measure microphone volume to detect possible speech.
                volume = float(np.sqrt(np.mean(block ** 2)))
                active = volume >= threshold

                if not started:
                    recent.append(block.copy())
                    waited += len(block)
                    consecutive = consecutive + 1 if active else 0

                    if consecutive >= 3:
                        started = True
                        chunks.extend(recent)

                    elif waited >= rate * 15:
                        return np.array([], dtype=np.float32)
                else:
                    chunks.append(block.copy())
                    recorded += len(block)
                    silence = 0 if active else silence + len(block)

                    # Finish recording after sufficient silence
                    # or when the maximum duration is reached.
                    if silence >= rate * 1.5 or recorded >= rate * 30:
                        break

        if not chunks:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(chunks).ravel()

        # Convert captured audio to Whisper's required sample rate.
        if rate != 16000:
            from scipy.signal import resample_poly
            from math import gcd

            divisor = gcd(rate, 16000)
            audio = resample_poly(
                audio, 16000 // divisor, rate // divisor
            ).astype(np.float32)

        return audio

    # Convert captured audio to English text with the cached Whisper model.
    # The microphone worker uses the transcript as the user's chat message.
    def transcribe(self, audio):
        if len(audio) < 4000:
            return ''
        if self.whisper is None:
            from faster_whisper import WhisperModel
            self.whisper = WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=4,
                                        download_root=str(ROOT / 'models' / 'whisper'))
        segments, _ = self.whisper.transcribe(audio, language='en', beam_size=1, vad_filter=True)
        return ' '.join(s.text.strip() for s in segments).strip()

    # Synthesise text with the selected Kokoro voice and play the resulting audio.
    # Voice previews and unmuted replies both use this playback path.
    def speak(self, text, voice):
        import sounddevice as sd
        if self.kokoro is None:
            from kokoro_onnx import Kokoro
            path = ROOT / 'models' / 'kokoro'
            self.kokoro = Kokoro(str(path / 'kokoro-v1.0.onnx'), str(path / 'voices-v1.0.bin'))
        text = re.sub(r'[*`#_]', '', text).strip()
        if text:
            samples, rate = self.kokoro.create(text, voice=voice, speed=0.98, lang='en-gb' if voice.startswith('b') else 'en-us')
            # Route ULTRON's voice through the selected output device.
            sd.play(samples, rate, device=self.output_device)
            sd.wait()

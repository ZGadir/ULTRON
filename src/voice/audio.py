from math import isfinite
from pathlib import Path
import os

from ..ai.chat import clean_response
from .chatterbox_client import ChatterboxClient, CUSTOM_VOICES
from .segments import speech_segments

ROOT = Path(__file__).resolve().parents[4]
# project/src/voice/audio.py -> ULTRON root
os.environ.setdefault('HF_HOME', str(ROOT / 'cache' / 'huggingface'))
os.environ['ONNX_PROVIDER'] = 'CPUExecutionProvider'

DEFAULT_RECORDING_LIMIT_SECONDS = 120
DEFAULT_SILENCE_TIMEOUT_SECONDS = 2.0

VOICES = (
    *CUSTOM_VOICES,
    'bm_george',
    'bm_daniel',
    'bm_lewis',
    'am_onyx',
    'am_michael',
    'af_heart',
)

class Audio:
    # Initialise the speech model references and recording state.
    # The chat window creates one instance to reuse models across voice turns.
    def __init__(self):
        self.whisper = None
        self.kokoro = None
        self.chatterbox = ChatterboxClient()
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

    def listen_once(self, threshold=0.015, stop_event=None,
                    on_speech=None, idle_stop_event=None):

        # Capture speech automatically and notify the playback
        # system when the user begins speaking.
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
        try:
            limit_seconds = int(os.getenv('ULTRON_RECORDING_LIMIT_SECONDS', ''))
        except ValueError:
            limit_seconds = DEFAULT_RECORDING_LIMIT_SECONDS
        if limit_seconds <= 0:
            limit_seconds = DEFAULT_RECORDING_LIMIT_SECONDS
        recording_limit = limit_seconds * rate
        try:
            silence_timeout = float(os.getenv('ULTRON_SILENCE_TIMEOUT_SECONDS', ''))
        except ValueError:
            silence_timeout = DEFAULT_SILENCE_TIMEOUT_SECONDS
        if not isfinite(silence_timeout) or silence_timeout <= 0:
            silence_timeout = DEFAULT_SILENCE_TIMEOUT_SECONDS

        # Preserve recent audio to avoid losing the first
        # words when an interruption is detected.
        recent = deque(maxlen=10)
        chunks = []

        started = False
        consecutive = 0
        silence = 0
        waited = 0
        recorded = 0
        diagnostics = os.getenv('ULTRON_LISTEN_DIAGNOSTICS') == '1'
        detector = None
        probability = None
        peak_probability = None
        onset_probability = None
        active = False

        def log_fallback(error):
            if diagnostics:
                print(f'[Listen] detector=rms fallback={type(error).__name__}', flush=True)

        if os.getenv('ULTRON_VAD', 'silero').lower() == 'silero':
            try:
                from .speech_vad import StreamingSilero
                detector = StreamingSilero(rate)
            except Exception as error:
                log_fallback(error)

        smart_turn = None
        turn_probability = None
        if detector is not None and os.getenv('ULTRON_SMART_TURN') == '1':
            from .smart_turn import (
                COMPLETE_THRESHOLD, CONTEXT_SECONDS, EVALUATE_AFTER_SECONDS,
                MAX_PAUSE_SECONDS, load_smart_turn,
            )

            window_blocks = (CONTEXT_SECONDS * rate + block_size - 1) // block_size
            model_path = ROOT / 'models' / 'smart_turn' / 'smart-turn-v3.2-cpu.onnx'

            def log_turn_fallback(error):
                if diagnostics:
                    print(f'[Listen] smart_turn=fallback error={type(error).__name__}', flush=True)

            try:
                smart_turn = load_smart_turn(model_path)
            except Exception as error:
                log_turn_fallback(error)

        def log_end(reason):
            if diagnostics:
                mode = 'barge-in' if on_speech is not None else 'hands-free'
                print(
                    f'[Listen] mode={mode} reason={reason} '
                    f'waited={waited / rate:.3f}s recorded={recorded / rate:.3f}s '
                    f'below_threshold={silence / rate:.3f}s rms_threshold={threshold:.3f} '
                    f'detector={"silero" if detector is not None else "rms"} '
                    f'speech_probability={probability} peak_probability={peak_probability} '
                    f'onset_probability={onset_probability} recording_limit={limit_seconds}s '
                    f'silence_timeout={silence_timeout:g}s',
                    flush=True
                )

        with sd.InputStream(
            device=self.input_device,
            samplerate=rate,
            channels=1,
            dtype='float32',
            blocksize=block_size
        ) as stream:

            while True:
                # Cancel listening when hands-free mode is disabled.
                if stop_event is not None and stop_event.is_set():
                    log_end('cancelled')
                    return np.array([], dtype=np.float32)

                # Stop monitoring when playback finishes,
                # unless the user has already started speaking.
                if not started and idle_stop_event is not None:
                    if idle_stop_event.is_set():
                        log_end('playback_finished_without_speech')
                        return np.array([], dtype=np.float32)

                block, _ = stream.read(block_size)
                if stop_event is not None and stop_event.is_set():
                    log_end('cancelled')
                    return np.array([], dtype=np.float32)

                scored = True
                if detector is not None:
                    try:
                        score = detector.probability(block)
                    except Exception as error:
                        log_fallback(error)
                        detector = None
                        smart_turn = None
                        consecutive = 0
                    else:
                        scored = score is not None
                        if scored:
                            probability = score
                            peak_probability = max(score, peak_probability or 0.0)
                            active = score >= (0.35 if started else 0.5)
                if detector is None:
                    volume = float(np.sqrt(np.mean(block ** 2)))
                    active = volume >= threshold

                if not started:
                    recent.append(block.copy())
                    waited += len(block)
                    if scored:
                        consecutive = consecutive + 1 if active else 0

                    if consecutive >= 3:
                        started = True
                        onset_probability = probability if detector is not None else None
                        chunks.extend(recent)

                        # Trigger playback cancellation while
                        # continuing to record the interruption.
                        if on_speech is not None:
                            on_speech()

                    elif idle_stop_event is None and waited >= rate * 15:
                        log_end('no_speech_timeout')
                        return np.array([], dtype=np.float32)
                else:
                    block = block[:recording_limit - recorded]
                    chunks.append(block.copy())
                    recorded += len(block)
                    silence = 0 if active else silence + len(block)

                    if recorded >= recording_limit:
                        log_end('recording_limit')
                        break

                    if active:
                        turn_probability = None
                    elif smart_turn is not None:
                        if silence >= rate * MAX_PAUSE_SECONDS:
                            log_end('smart_turn_pause_limit')
                            break
                        if silence >= rate * EVALUATE_AFTER_SECONDS and turn_probability is None:
                            audio_tail = np.concatenate(chunks[-window_blocks:]).ravel()
                            try:
                                turn_probability = smart_turn.probability(audio_tail, rate)
                            except Exception as error:
                                log_turn_fallback(error)
                                smart_turn = None
                            else:
                                if diagnostics:
                                    print(
                                        f'[Listen] turn_probability={turn_probability:.4f} '
                                        f'pause={silence / rate:.3f}s', flush=True
                                    )
                                if stop_event is not None and stop_event.is_set():
                                    log_end('cancelled')
                                    return np.array([], dtype=np.float32)
                                if turn_probability > COMPLETE_THRESHOLD:
                                    log_end('smart_turn_complete')
                                    break

                    if smart_turn is None and silence / rate >= silence_timeout:
                        log_end('silence_timeout')
                        break

        if not chunks:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(chunks).ravel()

        # Resample microphone audio for Whisper transcription.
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
    def transcribe(self, audio, *, interruption=False):
        if not len(audio) or (not interruption and len(audio) < 4000):
            return ''
        if self.whisper is None:
            from faster_whisper import WhisperModel
            self.whisper = WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=4,
                                        download_root=str(ROOT / 'models' / 'whisper'))
        if interruption:
            segments, _ = self.whisper.transcribe(
                audio, language='en', beam_size=1, vad_filter=True,
                condition_on_previous_text=False
            )
            # Whisper can emit sound labels or uncertain guesses after noise.
            # Retain confident words, including single-word interruptions.
            words = []
            for segment in segments:
                text = clean_response(segment.text)
                if (any(char.isalnum() for char in text)
                        and not (segment.no_speech_prob > .6 and segment.avg_logprob < -.7)):
                    words.append(text)
            return ' '.join(words)
        segments, _ = self.whisper.transcribe(audio, language='en', beam_size=1, vad_filter=True)
        return ' '.join(s.text.strip() for s in segments).strip()

    def _synthesise(self, text, voice):
        # Route custom voices through Chatterbox while retaining
        # Kokoro for lightweight preset voices.
        if voice in CUSTOM_VOICES:
            samples, rate = self.chatterbox.generate(text, voice)
        else:
            if self.kokoro is None:
                from kokoro_onnx import Kokoro

                path = ROOT / 'models' / 'kokoro'
                legacy = ROOT / 'project' / 'models' / 'kokoro'
                assets = ('kokoro-v1.0.onnx', 'voices-v1.0.bin')
                if (not all((path / name).is_file() for name in assets)
                        and all((legacy / name).is_file() for name in assets)):
                    path = legacy
                self.kokoro = Kokoro(
                    str(path / 'kokoro-v1.0.onnx'),
                    str(path / 'voices-v1.0.bin')
                )

            samples, rate = self.kokoro.create(
                text,
                voice=voice,
                speed=0.98,
                lang='en-gb' if voice.startswith('b') else 'en-us'
            )

        return samples, rate

    def speak(self, text, voice, stop_event=None, pause_event=None):
        import queue
        import threading
        import numpy as np
        import sounddevice as sd

        cancel = stop_event if stop_event is not None else threading.Event()
        parts = speech_segments(text)
        if cancel.is_set() or not parts:
            return not cancel.is_set()

        def synthesise(part):
            samples, rate = self._synthesise(part, voice)
            samples = np.asarray(samples, dtype=np.float32).reshape(-1)
            if not len(samples):
                raise ValueError("Voice engine returned empty audio.")
            boundaries = ()
            if pause_event is not None:
                # A short quiet run gives a phrase restart point. Precompute
                # these off the device callback thread.
                frame = max(1, rate // 100)
                blocks = samples[:len(samples) // frame * frame].reshape(-1, frame)
                quiet = np.sqrt(np.mean(blocks ** 2, axis=1)) < np.max(np.abs(samples)) * .025
                changes = np.diff(np.r_[False, quiet, False].astype(np.int8))
                boundaries = tuple(int(end * frame) for start, end in
                                   zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))
                                   if end - start >= 7)
            return samples, rate, boundaries

        try:
            first, rate, first_boundaries = synthesise(parts[0])
        except Exception:
            if cancel.is_set():
                return False
            raise
        if cancel.is_set():
            return False

        # All buffers belong to this reply. Only the callback owns the cursor.
        ready = queue.SimpleQueue()
        ready.put((first, len(parts) == 1, first_boundaries))
        started = threading.Event()
        finished = threading.Event()
        current = None
        position = 0
        last = False
        boundaries = ()
        was_paused = False
        last_restart = -1

        def callback(outdata, frames, timing, status):
            nonlocal current, position, last, boundaries, was_paused, last_restart
            outdata.fill(0)
            written = 0
            while written < frames:
                if cancel.is_set():
                    raise sd.CallbackAbort
                if pause_event is not None and pause_event.is_set():
                    was_paused = True
                    return
                if was_paused:
                    if current is not None:
                        # Never replay a completed segment. If the nearest
                        # phrase boundary is far away, keep the sample cursor.
                        for boundary in reversed(boundaries):
                            if boundary <= position:
                                if boundary > last_restart and position - boundary <= rate * .25:
                                    position = last_restart = boundary
                                break
                    was_paused = False
                if current is None:
                    try:
                        current, last, boundaries = ready.get_nowait()
                    except queue.Empty:
                        return  # Leave silence until synthesis catches up.
                    position = 0
                    last_restart = -1
                    started.set()
                count = min(frames - written, len(current) - position)
                outdata[written:written + count, 0] = current[position:position + count]
                position += count
                written += count
                if position == len(current):
                    current = None
                    if last:
                        raise sd.CallbackStop

        with sd.OutputStream(device=self.output_device, samplerate=rate,
                             channels=1, dtype='float32', callback=callback,
                             finished_callback=finished.set) as stream:
            try:
                for index, part in enumerate(parts[1:], 1):
                    # Start one successor only when its predecessor reaches output.
                    while not started.wait(0.02):
                        if cancel.is_set():
                            return False
                        if finished.is_set():
                            raise RuntimeError("Audio stream stopped during playback.")
                    started.clear()
                    if cancel.is_set():
                        return False
                    samples, next_rate, next_boundaries = synthesise(part)
                    if cancel.is_set():
                        return False
                    if next_rate != rate:
                        raise ValueError("Voice engine changed sample rate during a reply.")
                    ready.put((samples, index == len(parts) - 1, next_boundaries))

                while not finished.wait(0.02):
                    if cancel.is_set():
                        return False
            except Exception:
                stream.abort()
                if cancel.is_set():
                    return False
                raise
            finally:
                if cancel.is_set():
                    stream.abort()
        return not cancel.is_set()

import atexit
import json
import os
import queue
import subprocess
import tempfile
import threading
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]

CUSTOM_VOICES = {
    "ULTRON": "ultron.mp3",
    "JARVIS": "jarvis.mp3",
}


class ChatterboxClient:
    # Connect the main application to the separate voice environment.
    # The worker remains loaded between conversation turns.
    def __init__(self):
        self.process = None
        self.responses = queue.Queue()
        self.device = os.environ.get("ULTRON_TTS_DEVICE", "cuda")

        # Release the voice model when the application exits.
        atexit.register(self.close)

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return

        self.close()

        python = ROOT / "voice_engine" / ".venv" / "Scripts" / "python.exe"
        worker = Path(__file__).with_name("chatterbox_worker.py")

        if not python.is_file():
            raise FileNotFoundError("Chatterbox environment not found.")

        self.responses = queue.Queue()

        self.process = subprocess.Popen(
            [
                str(python),
                "-u",
                str(worker),
                "--device",
                self.device,
                "--cache-dir",
                str(ROOT / "cache" / "huggingface"),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )

        # Receive worker messages without blocking indefinitely
        # if the voice engine stops responding.
        def read_messages(stream, responses):
            try:
                for line in stream:
                    try:
                        responses.put(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            finally:
                responses.put(None)

        threading.Thread(
            target=read_messages,
            args=(self.process.stdout, self.responses),
            daemon=True,
        ).start()

        try:
            response = self.receive()
            if response.get("status") != "ready":
                raise RuntimeError(response)
        except Exception:
            self.close()
            raise

    def receive(self):
        try:
            response = self.responses.get(timeout=120)
        except queue.Empty:
            self.close()
            raise RuntimeError("Chatterbox response timed out.")

        if response is None:
            self.close()
            raise RuntimeError("Chatterbox worker stopped.")

        return response

    def generate(self, text, voice):
        import numpy as np
        from scipy.io import wavfile

        reference = ROOT / "voices" / CUSTOM_VOICES[voice]

        if not reference.is_file():
            raise FileNotFoundError(reference)

        self.start()

        # Store temporary speech on the secondary SSD.
        # Delete the generated recording after reading its samples.
        cache = ROOT / "cache" / "chatterbox_audio"
        cache.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(dir=cache) as folder:
            output = Path(folder) / "speech.wav"

            request = {
                "text": text,
                "reference": str(reference),
                "output": str(output),
            }

            try:
                self.process.stdin.write(json.dumps(request) + "\n")
                self.process.stdin.flush()
            except OSError:
                self.close()
                raise

            response = self.receive()

            if response.get("status") != "success":
                raise RuntimeError(
                    response.get("message", "Voice generation failed.")
                )

            print(
                f"[Chatterbox] Generation: "
                f"{response['generation_time']:.2f}s",
                flush=True
            )
            rate, samples = wavfile.read(output)

            # Convert integer WAV samples into the floating-point
            # format required by the existing playback system.
            if np.issubdtype(samples.dtype, np.signedinteger):
                samples = samples.astype(np.float32) / (
                    np.iinfo(samples.dtype).max + 1
                )
            elif samples.dtype == np.uint8:
                samples = (samples.astype(np.float32) - 128) / 128
            else:
                samples = samples.astype(np.float32)

            if samples.ndim > 1:
                samples = samples.mean(axis=1)

            return samples, rate

    def close(self):
        # Stop the worker and release its GPU and system memory.
        process = self.process
        self.process = None

        if process is not None:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()

            process.stdin.close()
            process.stdout.close()

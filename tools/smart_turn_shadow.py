"""Explicit, local microphone capture and offline Smart Turn shadow scoring."""
import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import sys
import threading
from time import perf_counter

import numpy as np
from scipy.io import wavfile
import sounddevice as sd

from src.voice.audio import ROOT
from src.voice.smart_turn import COMPLETE_THRESHOLD, load_smart_turn
from src.voice.speech_vad import StreamingSilero


CHECKPOINTS = (0.72, 1.2, 1.5, 2.0, 2.5, 3.0)
MAX_CAPTURE_SECONDS = 120
SCENARIOS = (
    ("completed", "Can you tell me what time the train leaves?"),
    ("completed", "What should I bring to the meeting tomorrow?"),
    ("completed", "Could you explain why the sky changes colour at sunset?"),
    ("unfinished", "So basically the first thing I want you to do is to generate me a [2 s] short example."),
    ("unfinished", "The reason I asked was because [2.5 s] I want to try it tomorrow."),
    ("unfinished", "I picked that option instead of [3.2 s] the one on the left."),
    ("thinking", "I have two ideas. [1.2 s] The first is to start with a draft."),
    ("thinking", "Let me think [2 s] I could use the blue folder. [2.5 s] Actually, the red one is clearer."),
    ("thinking", "I know what I want to say. [2.8 s] We should move the meeting to Friday."),
    ("quiet", "In a low voice: Could you close the window?"),
    ("quiet", "In a low voice: I wanted to ask if you could [2 s] help me with this."),
    ("quiet", "Speak normally, then finish quietly: One last thing. Where should I leave the keys?"),
    ("long", "Explain how to prepare a meal in your own words for 20–30 seconds."),
    ("long", "Describe a project for 35–45 seconds. Pause for 2 s halfway through, then continue."),
    ("long", "Tell a short story for 45–60 seconds. Leave two thinking pauses of 1.5–2.5 s."),
)


@dataclass(frozen=True)
class Pause:
    start: int
    end: int


def external_folder(path):
    resolved = path.resolve()
    if resolved.is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Microphone recordings and results must stay outside the Git checkout.")
    return resolved


def find_pauses(audio, rate):
    detector = StreamingSilero(rate)
    block = int(rate * .03)
    active = False
    started = False
    consecutive = 0
    last_speech = None
    pauses = []
    minimum = round(CHECKPOINTS[0] * rate)
    for start in range(0, len(audio) - block + 1, block):
        score = detector.probability(audio[start:start + block])
        if score is not None:
            active = score >= (.35 if started else .5)
            if not started:
                consecutive = consecutive + 1 if active else 0
                started = consecutive >= 3
        if not started:
            continue
        if active:
            if last_speech is not None and start - last_speech >= minimum:
                pauses.append(Pause(last_speech, start))
            last_speech = start + block
    if last_speech is not None:
        pauses.append(Pause(last_speech, len(audio)))
    return pauses


def load_reference(folder, session):
    spec = importlib.util.spec_from_file_location("pipecat_reference_features",
                                                 folder / "official_features.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Pipecat reference frontend missing in {folder}")
    frontend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frontend)
    # The audit-only package is installed outside the application environment.
    sys.path.insert(0, str(folder / "deps"))
    try:
        from pipecat_resampler import Resampler
    finally:
        sys.path.pop(0)

    def probability(audio, rate):
        native = audio[-8 * rate:]
        pcm = np.clip(np.rint(native * 32768), -32768, 32767).astype(np.int16)
        if rate != 16000:
            pcm = np.frombuffer(Resampler(rate, 16000).resample(pcm), dtype=np.int16)
        wave = pcm[-128000:].astype(np.float32) / 32768
        features = frontend.compute_whisper_log_mel_features(np.pad(wave, (128000 - len(wave), 0)))
        return float(session.run(None, {"input_features": features[None, :]})[0].item())

    return probability


def record(device, rate):
    buffer = np.empty(rate * MAX_CAPTURE_SECONDS, dtype=np.float32)
    used = 0
    overflows = 0
    stop_at = len(buffer)
    finished = threading.Event()

    def receive(indata, frames, timing, status):
        nonlocal used, overflows
        overflows += int(status.input_overflow)
        size = min(frames, stop_at - used)
        buffer[used:used + size] = indata[:size, 0]
        used += size
        if used >= stop_at:
            finished.set()
            raise sd.CallbackStop

    with sd.InputStream(device=device, samplerate=rate, channels=1, dtype="float32",
                        callback=receive):
        input("Recording. Press Enter after your final words. ")
        if not finished.is_set():
            stop_at = min(len(buffer), used + 4 * rate)
            print("Capturing four seconds of room sound. Stay quiet.", flush=True)
            if not finished.wait(6):
                raise RuntimeError("The microphone stopped supplying samples.")
    return buffer[:used], overflows, used == len(buffer)


def score_pauses(audio, rate, pauses, final, scorers):
    for index, pause in enumerate(pauses[:final + 1]):
        for delay in CHECKPOINTS:
            end = pause.start + round(delay * rate)
            if end > pause.end:
                continue  # No synthetic silence or samples after speech resumes.
            for name, score in scorers.items():
                start = perf_counter()
                probability = score(audio[:end], rate)
                elapsed = perf_counter() - start
                yield dict(pause=index + 1, label="endpoint" if index == final else "internal",
                           path=name, silence_s=delay, probability=probability,
                           inference_ms=round(elapsed * 1000, 2),
                           would_end=probability > COMPLETE_THRESHOLD,
                           estimated_endpoint_s=round(delay + elapsed, 4))


def summarise(rows, metadata, trial):
    summaries = []
    # The 3 s score is diagnostic. A decision there would tie the fallback.
    for policy, checkpoints in (("first_only", CHECKPOINTS[:1]), ("retries", CHECKPOINTS[:-1])):
        for path in ("ultron", "pipecat"):
            eligible = [r for r in rows if r["path"] == path and r["silence_s"] in checkpoints]
            endpoint = [r for r in eligible if r["label"] == "endpoint"]
            accepted = next((r for r in endpoint if r["would_end"]), None)
            false_pauses = {r["pause"] for r in eligible if r["label"] == "internal" and r["would_end"]}
            timeout_pauses = {r["pause"] for r in rows if r["path"] == path
                              and r["label"] == "internal" and r["silence_s"] == 3.0}
            summary = dict(
                trial=trial, path=path, policy=policy,
                false_interruption_pauses=len(false_pauses),
                false_pauses_with_timeout=len(false_pauses | timeout_pauses),
                internal_pauses=len({r["pause"] for r in eligible if r["label"] == "internal"}),
                missed_endpoint=False if accepted else (True if len(endpoint) == len(checkpoints) else None),
                endpoint_estimate_s=accepted["estimated_endpoint_s"] if accepted else None,
                fallback_s=3.0 if metadata["capture_valid"] and accepted is None else None,
                capture_valid=metadata["capture_valid"],
            )
            summaries.append(summary)
    return summaries


def write_rows(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def analyse(stem, audio, rate, metadata, scorers):
    pauses = find_pauses(audio, rate)
    final = len(pauses) - 1 if pauses else None
    tail = (pauses[final].end - pauses[final].start) / rate if final is not None else None
    quality_ok = not metadata.get("input_overflows") and not metadata.get("cap_reached")
    metadata.update(
        sample_rate=rate, duration_s=len(audio) / rate,
        peak=float(np.max(np.abs(audio), initial=0)),
        rms=float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0,
        clipped_samples=int(np.count_nonzero(np.abs(audio) >= 1.0)),
        trailing_silence_s=tail, capture_valid=quality_ok and tail is not None and tail >= 3,
        pauses=[dict(start_s=p.start / rate, end_s=p.end / rate) for p in pauses],
        final_pause=None if final is None else final + 1,
        endpoint_checkpoints=[] if tail is None else [delay for delay in CHECKPOINTS if delay <= tail],
    )
    stem.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows = list(score_pauses(audio, rate, pauses, final, scorers)) if final is not None else []
    write_rows(stem.with_suffix(".csv"), rows)
    tail_text = "unavailable" if tail is None else f"{tail:.2f}s"
    print(f"  {stem.name}: trailing silence {tail_text}, {len(rows)} score rows")
    return summarise(rows, metadata, metadata["scenario"])


def replay(source, scorers, scenario):
    source = external_folder(source)
    captures = sorted(source.glob("*.wav"))
    if scenario is not None:
        captures = [file for file in captures if file.name.startswith(f"{scenario:02d}_")]
    if not captures:
        raise ValueError("No matching WAV recordings in the session folder.")
    output = external_folder(source / datetime.now().strftime("replay-%Y%m%d-%H%M%S-%f"))
    output.mkdir()
    summaries = []
    for file in captures:
        rate, audio = wavfile.read(file)
        metadata = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
        summaries.extend(analyse(output / file.stem, audio, rate, metadata, scorers))
    write_rows(output / "summary.csv", summaries)
    print(f"Replay results: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, help="sounddevice input device number")
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--scenario", type=int, choices=range(1, len(SCENARIOS) + 1))
    parser.add_argument("--replay", type=Path, help="Score WAVs in an existing session without a microphone")
    args = parser.parse_args()
    if args.list_devices:
        print(sd.query_devices())
        return

    model_dir = ROOT / "models" / "smart_turn"
    model = load_smart_turn(model_dir / "smart-turn-v3.2-cpu.onnx")
    scorers = {"ultron": model.probability, "pipecat": load_reference(model_dir / "reference", model.session)}
    if args.replay:
        replay(args.replay, scorers, args.scenario)
        return
    device = sd.query_devices(args.device, "input")
    rate = int(device["default_samplerate"])
    folder = external_folder(ROOT / "smart_turn_tests" / datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    print(f"Input: {device['name']} ({rate} Hz). Recordings and results stay in {folder}")
    print(f"Shadow cutoff: > {COMPLETE_THRESHOLD}. Enter starts a four-second tail. Capture caps at 120s.")
    summaries = []
    for number, (category, prompt) in enumerate(SCENARIOS, 1):
        if args.scenario is not None and args.scenario != number:
            continue
        print(f"\n{number:02d}. [{category}] {prompt}")
        action = input("Enter to start, s to skip, q to quit: ").strip().lower()
        while action not in ("", "s", "q"):
            action = input("Enter to start, s to skip, q to quit: ").strip().lower()
        if action == "q":
            break
        if action == "s":
            continue
        audio, overflows, capped = record(args.device, rate)
        folder.mkdir(parents=True, exist_ok=True)
        stem = folder / f"{number:02d}_{category}"
        wavfile.write(stem.with_suffix(".wav"), rate, audio)
        meta = dict(scenario=number, device=device["name"],
                    input_overflows=overflows, cap_reached=capped)
        result = analyse(stem, audio, rate, meta, scorers)
        summaries.extend(result)
        write_rows(folder / "summary.csv", summaries)
        if not meta["capture_valid"]:
            print("Partial capture for scoring. See the metadata for the available endpoint checkpoints.")
        for item in result:
            print(f"  {item['path']} {item['policy']}: false pauses "
                  f"{item['false_interruption_pauses']}/{item['internal_pauses']}, "
                  f"including timeout={item['false_pauses_with_timeout']}, "
                  f"missed endpoint={item['missed_endpoint']}, estimate={item['endpoint_estimate_s']} s")
    print(f"Session path: {folder}")


if __name__ == "__main__":
    main()

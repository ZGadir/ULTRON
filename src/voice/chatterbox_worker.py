import os
import sys
import json
import time
import argparse
from contextlib import redirect_stdout

parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
parser.add_argument("--cache-dir", required=True)
args = parser.parse_args()

os.environ["HF_HOME"] = args.cache_dir


# Send structured messages back to ULTRON.
# Keep model logs separate from communication messages.
def send(data):
    print(json.dumps(data), flush=True)


try:
    with redirect_stdout(sys.stderr):
        import torch
        import torchaudio
        from chatterbox.tts_turbo import ChatterboxTurboTTS

        start = time.perf_counter()

        model = ChatterboxTurboTTS.from_pretrained(
            device=args.device
        )

    send({
        "status": "ready",
        "device": args.device,
        "load_time": time.perf_counter() - start
    })

except Exception as error:
    send({"status": "error", "message": str(error)})
    sys.exit(1)


# Keep the model loaded and accept multiple speech requests
# without restarting the engine for each conversation turn.
active_reference = None
for line in sys.stdin:
    # Ignore empty requests to prevent JSON parsing errors.
    if not line.strip():
        continue

    try:
        request = json.loads(line)

        if request.get("command") == "shutdown":
            break

        start = time.perf_counter()

        with redirect_stdout(sys.stderr):
            # Reuse voice conditioning until the selected voice changes.
            reference = request["reference"]
            if reference != active_reference:
                active_reference = None
                model.prepare_conditionals(reference, exaggeration=0.0)
                active_reference = reference
            audio = model.generate(request["text"])

            torchaudio.save(
                request["output"],
                audio.cpu(),
                model.sr
            )
            # Release generated audio and unused CUDA cache
            # while keeping the speech model loaded.
            del audio
            if args.device == "cuda":
                torch.cuda.empty_cache()

        send({
            "status": "success",
            "output": request["output"],
            "generation_time": time.perf_counter() - start
        })

    except Exception as error:
        send({
            "status": "error",
            "message": str(error)
        })

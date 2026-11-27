# ULTRON v0.1
Local conversational desktop companion for Windows. No paid API or cloud chat. Name only; no Marvel roleplay.

## Install
Requires Python 3.11 (64-bit), Ollama, and a local model (e.g. qwen3.5:4b). Place these files in D:\ULTRON\project, with models/cache as sibling folders. Keep the Ollama server running at 127.0.0.1:11434; verify `ollama list` first. From PowerShell in project, run `.\setup.cmd` then `.\run.cmd`. Internet required for initial dependencies and voice model downloads. If a dependency fails, keep the full error; rerun setup after fixing. Text mode works with Python and Ollama alone via `py -3.11 main.py`; mute first.

## Use
Choose a local model, adjust humour (default 35%; chance of inviting playful wording, not an exact joke rate), select a voice, and type or click Start mic then Stop & send. Test voice previews the selected preset. New chat clears in-memory context. No conversations are written to disk. Recording is limited to 60 seconds. Speech input/output are turn-based, not full duplex. Mute applies to subsequent turns, not audio already playing. First response may be slower. Model list is loaded at startup; restart app after installing another model. The local LLM can use the GPU; speech uses CPU. Ollama model stays loaded up to two minutes. To manually unload it use `ollama stop qwen3.5:4b` (or selected model). No gaming mode yet.

## Tests
` .venv\Scripts\python.exe -m unittest discover -s tests ` tests prompt selection and mocked Ollama responses. Windows audio, real inference and setup require hardware testing. No latency claims yet.

## Next
Evaluate conversation quality and latency, then improve continuous speech, custom voice import, memory and gaming suspension. No automatic screen monitoring or cloud calls in v0.1.

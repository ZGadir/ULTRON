# ULTRON v0.2

A local AI desktop companion for Windows, designed for natural conversations, humour, voice interactions and future desktop assistance.

Runs locally without paid APIs or cloud chat.

## Features

- Local AI conversations through Ollama.
- Gemma 3 4B as the default model.
- Support for switching between installed AI models.
- Adjustable humour with a default of 35%.
- Conversational personality and friendly banter.
- Microphone input and voice output.
- Multiple selectable voice presets.
- Automatic filtering of standalone roleplay actions.
- Modern desktop interface.

## Installation

### Requirements

- Windows
- Python 3.11 (64-bit)
- Ollama
- Internet connection for initial setup

Download the recommended model:

```powershell
ollama pull gemma3:4b
```

Ensure the Ollama server is running at `127.0.0.1:11434`.

From PowerShell inside the project folder:

```powershell
.\setup.cmd
.\run.cmd
```

## Usage

- Select an installed AI model.
- Adjust the humour slider.
- Select and preview a voice.
- Type messages or use the microphone.
- Use New Chat to clear conversation history.
- Use Mute to disable voice output on subsequent turns.

Conversations are not permanently stored. Microphone recordings are limited to 60 seconds. Voice interactions are currently turn-based.

Speech processing uses the CPU, while Ollama can utilise the GPU.

## Testing

Run automated tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Current results: **4/4 tests passed.**

## Known Limitations

- Inconsistent humour and banter quality.
- Occasional unnecessarily long responses.
- Occasional hallucinations and transcription errors.
- Limited Ultron-inspired personality.
- No persistent memory.
- No hands-free listening.
- No automatic gaming suspension.

## Development Roadmap

| Version | Milestone | Status |
|---|---|---|
| v0.1 | Conversation prototype and UI | Complete |
| v0.2 | Humour and personality | Complete |
| v0.3 | Hands-free voice conversations | Next |
| v0.4 | Custom voice import | Planned |
| v0.5 | Persistent memory | Planned |
| v0.6 | Desktop commands and settings | Planned |
| v0.7 | Automatic gaming mode | Planned |
| v0.8 | Screen awareness | Planned |
| v0.9 | ChatGPT integration | Planned |
| v1.0 | Desktop avatar and polish | Planned |

## Development History

See [DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) for detailed changes, testing results, development decisions and known issues.
# Development log
- Phase 0: Python, Git, NVIDIA, Ollama and model migrated to D: with manually started server; normal restart still needs verification.
- Phase 1: Qwen conversation testing showed excessive reasoning and forced roleplay. v0.1 uses non-thinking chat, neutral friend persona and adjustable humour. Gemma remains optional comparison candidate.
- v0.1 source prepared: desktop chat, session context, microphone capture, local transcription, CPU preset TTS, setup and tests. Windows end-to-end validation pending.
- Future: custom voice, long-term memory, gaming mode, avatar, screen awareness, optional subscription integration. Do not publish personal recordings, credentials, model weights or memory.

## v0.2 — Humour & Personality

**Date:** 27 November 2026

### Completed
- Compared Qwen and Gemma.
- Selected Gemma 3 4B as the default model.
- Implemented probability-based humour control.
- Set default humour to 35%.
- Improved personality and banter instructions.
- Implemented standalone stage direction filtering.
- Added explanatory code comments.

### Testing
- All four automated tests passed.
- Manual conversation and microphone testing completed.

### Known limitations
- Inconsistent humour and weak comebacks.
- Excessive follow-up questions.
- Occasional hallucinations and roleplay.
- Conversational settings control deferred to v0.6.

### Git commit
`20468c2`

---

## v0.3 — Hands-free Voice & Audio Settings

**Date:** 27 November 2026

### Completed
- Automatic speech and silence detection.
- Continuous hands-free conversation loop.
- Hands-free ON/OFF toggle.
- Conversation status indicators.
- Increased silence delay to 1.5 seconds.
- Selectable input and output devices.
- Audio device refresh.
- Audio controls locked during active recording and processing.
- Sequential listening and playback.

### Testing
- All four regression tests passed.
- Hands-free conversations tested successfully.
- Audio device selection tested successfully.
- Improved silence timing confirmed.

### Known limitations
- Cannot interrupt voice playback.
- Audio device selections reset on restart.
- Newly connected devices may require restarting.
- Occasional transcription errors and hallucinations.
- Inline stage directions and inconsistent humour.

### Next milestone
v0.3.1 — Barge-in (voice interruption).

## v0.3.1 — Barge-in & Voice Interruption

**Date:** 27 November 2026

### Completed
- Cancellable audio playback.
- Simultaneous microphone monitoring and voice playback.
- Automatic interruption without trigger words.
- Retention of interruption audio for transcription.
- Integration into hands-free conversations.
- Playback thread cleanup and error handling.
- Interruption status indicator.

### Testing
- All eight manual tests passed.
- All four existing automated regression tests passed.
- Headphone and speaker playback tested successfully.
- Repeated interruptions tested successfully.
- No additional dependencies required.

### Issues encountered and resolved
- Outdated speech detection method signature.
- Thread shutdown error.
- Microphone issue causing premature responses.

### Known limitations
- Volume-based detection may react to background noise.
- No dedicated echo cancellation.
- Interrupted responses remain in conversation history.
- Speech synthesis and LLM generation cannot be cancelled immediately.
- No dedicated automated audio tests.

### Next milestone
v0.4 — Custom voice integration.
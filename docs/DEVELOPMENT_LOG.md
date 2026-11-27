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
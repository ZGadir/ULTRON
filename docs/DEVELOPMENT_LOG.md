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
## 2026-11-30 — v0.4 custom voice cache verification

- Started Ollama with the existing D:\ULTRON\models store. Ran the Tkinter ULTRON window and its Chatterbox client on CUDA. Gemma 3 4B answered a warm-up request and Ollama reported 2,882,482,994 bytes of model VRAM before voice testing.
- The worker prepares the active reference once and calls generate(text) on repeats. The installed Turbo implementation reads the retained conditionals. A mocked worker check verified consecutive hits, switching, and successful recovery after a failed preparation. All four existing chat tests passed.
- Used the fixed sentence "Finally. I have my own voice." Worker startup to ready took 27.90 s. First ULTRON generation took 5.03 s. The next 11 ULTRON requests averaged 1.949 s (median 2.004 s). Switching to JARVIS took 3.90 s and returning to ULTRON took 4.52 s. All 14 WAVs decoded to nonempty audio.
- Warm mean was 0.46 s (19.1%) below the historical 2.41 s conversational mean. Different texts and cold/warm composition limit attribution. Timings cover worker generation through WAV save and CUDA cache cleanup. Playback, mic input and end-to-end latency were outside this benchmark.
- Sampled peak total system RAM (GiB) / dedicated GPU memory (MiB) by phase: app idle before model warm-up 22.06 / 1168, Gemma warm-up 23.03 / 4863, worker startup 27.68 / 7620, first generation 25.29 / 7819, repeated generations 25.75 / 7792, switch to JARVIS 25.90 / 7788, return to ULTRON 25.92 / 7766. Two samples after worker close peaked at 23.88 / 4336 with Gemma retained. These are whole-machine sampled maxima, not per-process allocations.
- Observed a Diffusers LoRA deprecation warning and a SciPy warning about skipping a non-data WAV chunk. All generation requests succeeded.

## 2026-11-30 — v0.4 controlled latency and playback measurements

Temporary instrumentation ran the existing CUDA Turbo worker and ULTRON audio client with the local Gemma 3 4B model resident. Model loading used the existing offline Hugging Face cache. The worker synchronized CUDA at the preparation and synthesis boundaries. Synthesis includes the library's watermark and return of the CPU waveform. Worker total also includes saving the WAV and the existing CUDA cleanup.

| Six matched pairs, warm worker | Mean preparation | Mean synthesis | Mean worker total |
|---|---:|---:|---:|
| Reuse active ULTRON conditioning | <0.001 s | 1.507 s | 1.512 s |
| Force preparation from the same reference | 0.177 s | 2.646 s | 2.834 s |

Three inputs (two individual sentences and their concatenation) were each tested twice, with matched synthesis seeds per pair and alternating run order. All six cached totals were lower. The direct preparation cost ranged from 0.157 to 0.199 s. In all six pairs the decoded audio durations matched. Only one pair had identical decoded samples. The total difference includes variable synthesis time and does not isolate 1.322 s of preparation work. Peak PyTorch allocations were 3097–3106 MiB on hits and 3308–3310 MiB on forced preparations. These allocator readings exclude Ollama and other GPU clients.

Three warm typed turns followed Window.respond, live chat.reply, Audio.speak, and the default output device. The same user prompt produced 18, 17 and 9 word replies. Times below are seconds. Ready and callback are cumulative from turn start. The callback marks delivery to PortAudio, before physical speaker latency.

| Turn | Gemma reply | Turbo synthesis | Samples ready at output-stream creation | First output callback |
|---|---:|---:|---:|---:|
| 1 | 0.473 | 2.160 | 2.638 | 2.787 |
| 2 | 0.517 | 4.674 | 5.197 | 5.333 |
| 3 | 0.214 | 1.399 | 1.620 | 1.772 |

Process start to worker ready took 12.326 s. Imports took 1.334 s for torch, 0.052 s for torchaudio, and 4.349 s for the Turbo module and its transitive imports. Offline from_pretrained took 6.528 s. The remaining 0.063 s includes interpreter startup and protocol overhead. The worker's existing load_time field starts after imports. The earlier 27.90 s observation had no internal breakdown.

With the fixed text "The system is ready. Everything is working as expected.", three cached whole-reply requests were ready in 1.154, 1.329 and 1.221 s. In a separate playback probe, the first sentence was ready in 0.654, 0.569 and 0.652 s. While that sentence played (1.28, 1.36 and 1.56 s of samples), the second took 1.027, 0.785 and 0.808 s to generate. The probe used separate default output streams. Gapless transitions, perceived prosody and live microphone barge-in were not tested.

Source inspection confirmed that hands-free mode currently starts one microphone listener around the entire spoken reply, sets a cancellation event on speech, retains microphone pre-roll, and joins playback before the next turn. Audio.speak checks cancellation after generation and polls during playback. The worker handles requests serially. Window.respond records the full assistant answer before playback.

A second launch took 12.706 s to ready, including 6.818 s inside from_pretrained. In that separate worker, four paired cached requests compared CUDA versus CPU placement of the T3 text-output head after model load. Turbo speech generation uses the speech head. The text-head weights measured 196.39 MiB. Moving them to CPU reduced live CUDA allocation from 2991 to 2794 MiB and observed peak allocation from 3103–3105 to 2906–2908 MiB. Post-request CUDA memory reserved stayed at 3004 MiB in both configurations. Mean worker time was 1.188 s on GPU and 1.208 s with the text head on CPU, excluding placement time. The four paired waveforms differed at the byte level. Perceptual equivalence and device-wide memory savings were not established. The existing four chat tests passed.

## 2026-11-30 — v0.4 segmented speech playback

- Completed replies and voice previews now split at sentence or paragraph boundaries. The splitter retains punctuation, quoted endings, initials, common titles, decimals and mid-sentence hesitations. Segmentation is heuristic: ambiguous abbreviations can join adjacent sentences, and a long passage without a boundary is generated in one request.
- Audio.speak opens one output stream after the first segment is ready. Its callback can fill a single block from successive segments. When the callback starts consuming a segment, the calling thread may synthesise exactly one successor. The existing hands-free reply listener and persistent Chatterbox client stay in place across segments. Kokoro also uses this path. The local Kokoro files were in the older project/models/kokoro directory, so lookup now accepts that layout when the primary directory lacks the pair of assets.
- Buffers and playback state belong to one reply. Cancellation aborts output and suppresses queued and late results. An active synchronous synthesis request must return before the speaking thread exits. A later synthesis failure aborts the stream and propagates to the caller. If synthesis falls behind playback, the callback emits silence until the next segment is ready.
- Live CUDA comparison: existing Gemma model warmed first; same active ULTRON reference and identical three-sentence text, same worker and output path, whole mode forced one segment. Trial order whole/split/split/whole/whole/split. Times are from entry to Audio.speak, excluding Gemma. First playback is the first output callback. Generation is summed client synthesis time including IPC and WAV decoding. GPU memory is total device usage sampled at 100 ms intervals.

| Mode and trial | First callback (s) | Summed generation (s) | Playback completed (s) | Peak GPU (MiB) |
|---|---:|---:|---:|---:|
| Whole 1 | 3.519 | 1.669 | 8.594 | 7836 |
| Split 1 | 1.005 | 2.651 | 7.366 | 7840 |
| Split 2 | 0.911 | 2.157 | 6.750 | 7643 |
| Whole 2 | 2.022 | 1.701 | 7.323 | 7645 |
| Whole 3 | 1.850 | 1.556 | 6.910 | 7653 |
| Split 3 | 0.901 | 2.264 | 7.322 | 7634 |

- Median first callback fell from 2.022 to 0.911 s; median summed generation rose from 1.669 to 2.264 s. Median playback completion was 7.323 versus 7.322 s. Device peak across all trials was 7836 versus 7840 MiB. The first whole trial also opened the first output stream of the run. Audio generation was stochastic; three trials per mode do not establish a VRAM reduction, seamless prosody or hardware onset latency.
- Live two-sentence Kokoro playback completed on the default output. Automated coverage includes punctuation, ordering across a single callback block, bounded lookahead, cancellation during initial and subsequent synthesis, queued-buffer discard, subsequent-turn recovery, and a simulated hands-free interruption retaining pre-roll and speech with one listener. Physical microphone interruptions and listening quality still need manual validation.
- Regression run: all 11 tests passed (seven voice tests and four existing chat tests).

## 2026-11-30 — v0.4 voice selection

- Removed ULTRON (Alternative) from the custom voice registry and dropdown. The dropdown defaults to the original ULTRON voice and offers JARVIS and all six Kokoro presets.
- Verified that all reference recordings, including the alternative ULTRON recording, remained on disk with matching SHA-256 hashes. Verified the eight dropdown entries and startup default in code. All 11 regression tests passed.

## 2026-11-30 — v0.4 hands-free endpoint and interruption recovery investigation

- Manual testing reported early transcription during thinking pauses and abandoned replies after false or empty interruptions. Source inspection found that hands-free capture uses approximately 30 ms blocks and a fixed RMS threshold of 0.015. Three consecutive active blocks trigger onset and barge-in. Capture ends after 1.5 s continuously below threshold or 30 s after onset detection, plus up to approximately 300 ms of pre-roll in the returned audio. Ordinary listening stops after 15 s without speech. During playback, the listener exits when playback finishes if speech has not started.
- A mocked input stream reproduced the silence endpoint with nonzero input below threshold, the 30 s cap with continuous active input, and all other diagnostic exit reasons. Faster-Whisper VAD runs after capture and cannot recover audio spoken after the microphone stream closes. The exact cause of a particular physical microphone cutoff still requires a diagnostic trace.
- Barge-in immediately cancels playback on RMS onset. The playback cursor and buffers are local to the speaking call and are discarded on exit. A mocked turn reproduced the loop exiting after an empty interruption transcript, with no continuation of the old reply. The application Mute checkbox controls speech output. Capture currently reads samples without querying microphone mute status.
- Added temporary opt-in console logging with ULTRON_LISTEN_DIAGNOSTICS=1. It reports the mode, end reason, sample-count durations and RMS threshold without recording audio or transcripts. Capture rules, microphone pre-roll and interruption handling were preserved. All 11 regression tests passed.
- Proposed next step: test local streaming speech detection and a bounded end-of-turn decision after a pause, then evaluate reversible barge-in with a per-reply segment checkpoint. Resume after a rejected interruption and discard the checkpoint on an accepted turn or explicit stop. Evaluate Windows capture endpoint mute reporting on the selected microphone and treat unavailable status as unknown. No end-of-turn, recovery or mute detection changes were applied.

## 2026-11-30 — v0.4 streaming Silero VAD prototype

- Live manual diagnostics reported that every captured turn ended at silence_timeout with 1.500 s below the fixed 0.015 RMS threshold. One turn was cut off mid-request. The logs establish which rule fired. They cannot distinguish a thinking pause from speech below the threshold.
- Set ULTRON_VAD=silero to try streaming Silero using Faster-Whisper's installed v6 ONNX asset and existing CPU runtime. RMS remains the default and fallback if model initialization or inference fails. The ONNX session is reused, with separate recurrent state and audio context for each listener. Capture supplies roughly 30 ms microphone blocks, and the model scores 512-sample windows at 16 kHz. At other input rates the prototype resamples detector input block by block. The original samples feed the existing recording buffer.
- Silero onset requires three consecutive scores of at least 0.50. After onset, scores of at least 0.35 reset the existing 1.5 s silence counter. The 30 s recording cap, microphone pre-roll and barge-in callback are shared with RMS. Opt-in diagnostics add the active detector, final, peak and onset probabilities and the fallback exception type. They store neither recordings nor transcripts.
- Compared both detectors on the same Windows-synthesised sentence replayed through Audio.listen_once using a mocked 48 kHz microphone stream. Cases were normal speech, quiet speech at 9% of the normal amplitude, speech over seeded broadband noise, noise alone and two clips separated by a 1.2 s or 1.8 s gap. Success counted one complete capture for speech cases or no onset on noise alone. These six fixtures yielded 3/6 for RMS and 5/6 for Silero. Silero picked up quiet speech that RMS missed and rejected the noise-only fixture that triggered RMS. Both captured normal and noisy speech, kept the 1.2 s pause, and cut off before speech resumed after 1.8 s. This fixture score is not a population accuracy estimate.
- Normal onset occurred 0.100 s after the fixture start for RMS and 0.220 s for Silero. Noisy speech onset was 0.100 versus 0.130 s. Quiet speech onset with Silero was 0.220 s. Capture ended about 1.46 versus 1.55 s after the normal fixture's final trimmed sample. These audio-timeline measurements exclude device, transcription and response latency.
- In separate Windows Python processes, loaded working set rose from 121.7 to 162.1 MiB when initializing Silero (+40.4 MiB including imports and resampler setup). Initialization took 270 ms. A 3,125-block 48 kHz processing loop used 0.017% versus 0.717% of one CPU core equivalent for RMS versus Silero, computed against 93.75 s of represented audio. Median block processing was 0.005 versus 0.197 ms, with p95 of 0.006 versus 0.427 ms. CPU measurements exclude recording, playback and Whisper.
- All 14 tests passed, including new tests for recurrent state and frame context, quiet speech across a pause, retained pre-roll, interruption onset and inference failure fallback. Physical microphone capture, speaker echo, device-specific thresholds and latency under concurrent playback need live evaluation.

## 2026-11-30 — v0.4 Silero default, long recording and hands-free toggle

- Live manual testing reported better quiet and normal speech detection with Silero. Silero is now the default for hands-free capture. Set ULTRON_VAD=rms to use the original detector. Silero initialization and inference errors still fall back to RMS.
- Live diagnostics showed recording_limit at 30.000 s with speech probability around 0.985. The hands-free cap is now 120 s by default. ULTRON_RECORDING_LIMIT_SECONDS accepts a positive integer override. Missing or invalid values use the default. The listener trims the final buffered block to the configured sample limit and retains up to about 300 ms of pre-roll. The 1.5 s silence timeout still applies.
- Disabling hands-free stops the microphone listener and leaves playback running. A stale onset after microphone cancellation cannot cancel playback. Genuine barge-in still cancels playback and retains the interruption audio. The worker waits for playback to finish and the completion handler skips automatic listening while hands-free is off.
- Verified the live Faster-Whisper base.en CPU INT8 path offline with a 120.000 s synthetic speech fixture passed to Audio.transcribe. It contained 1,920,000 float32 samples (7,680,000 bytes). All 14 repeated marker phrases and the final phrase were recognized. One run took 32.34 s including initial model loading. This verifies long-form processing on the fixture. Live free-form accuracy and latency were not measured.
- All 17 automated tests passed. New regressions covered the default 120 s cap with active speech, exact configured sample limits and RMS selection, and disabling hands-free during a two-segment reply without aborting output or reopening the microphone.

## 2026-11-30 — v0.4 development checkpoint

Development is paused at this checkpoint. Release status remains v0.3.1.

### Completed

- Local Chatterbox Turbo worker with active-reference conditioning reuse. ULTRON is the default voice, with JARVIS and all six Kokoro presets available.
- Sentence-by-sentence generation and playback with one output stream and one segment of synthesis ahead. The earlier three-trial comparison measured a median first output callback of 0.91 s with segmentation and 2.02 s with whole-reply generation.
- Streaming Silero speech detection by default with RMS fallback, microphone pre-roll, and opt-in endpoint diagnostics. Hands-free capture defaults to a bounded 120 s, and switching hands-free off allows an active reply to finish without starting another capture.
- Checkpoint regression run: all 17 tests passed.

### Latest manual evidence

- Live testing reported improved quiet and normal speech detection with Silero. Earlier physical-microphone diagnostics confirmed premature endpoints at 1.5 s below the RMS threshold. Separate live diagnostics showed continuous speech being cut off by the former 30 s cap at a Silero speech probability near 0.985.
- The 120 s cap and playback toggle fix passed automated regressions. The 120 s offline Whisper fixture also transcribed through its final phrase. Live post-fix runs of both changes remain pending.

### Open issues and remaining work

- The 1.5 s endpoint can still split longer thinking pauses. Adaptive end-of-turn detection remains pending.
- A false barge-in can still discard the unfinished reply when transcription is empty. Interruption recovery and microphone mute detection remain pending.
- Complete live regression testing for long-form speech, the hands-free toggle during playback, repeated barge-in and audio retention, output devices, speaker echo, segment transitions, and app shutdown. Recheck cold startup and GPU headroom on longer conversations.
- Before release, verify setup on a fresh installation, update the README and version, and review release readiness.

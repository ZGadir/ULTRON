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

## 2026-11-30 — v0.4 opt-in Smart Turn v3.2

- Resumed on dev/v0.4 at 0d32ca7. Manual testing confirmed that disabling hands-free during playback lets ULTRON finish speaking. This closes the pending live check for playback continuation from the checkpoint.
- Added standalone Smart Turn v3.2 CPU inference with one ONNX Runtime intra-op thread and the installed Faster-Whisper feature extractor. No Pipecat framework or new package dependency is required. Verified the 8,679,182-byte Pipecat CPU weight file against the published SHA-256 and installed it in the external models/smart_turn directory.
- Set ULTRON_SMART_TURN=1 to opt in. Silero still decides speech onset and activity and triggers existing barge-in. Smart Turn evaluates once per pause after 0.7 s of Silero silence (about 0.72 s at the default block cadence). A score above 0.85 can end the turn. Otherwise capture waits for renewed speech or 3 s of silence. Resumed speech resets the timer and keeps the full recording. The model sees only the latest 8 s. The 120 s recording cap, microphone pre-roll, and 1.5 s silence fallback are preserved. If Smart Turn loading or inference fails, the current capture reverts to the existing timer. Endpoint diagnostics report completion probability and stop reason.
- Benchmarked the real Silero and Smart Turn models using a mocked 48 kHz input device replaying Windows-synthesised clips. With the initial upstream cutoff of 0.5, the model cut off both inserted thinking pauses. The shipped opt-in threshold of 0.85 was chosen for a more cautious early endpoint and evaluated on the same fixtures. It correctly ended three completed questions early and held one of three unfinished fragments through the 3 s cap. Two unfinished fragments still scored 0.9740 and 0.9843 and ended early. The frame-level policy preserved both phrases when a continuation followed the tested unfinished prompt after gaps of 1.2 or 2.2 s. Plain Silero preserved the 1.2 s gap and cut off the 2.2 s gap. Both modes retained the speech through the final phrase of the over-30-second fixture. This small synthetic comparison is not a population accuracy estimate. Live accuracy with natural pauses, varied voices, and speaker echo remains unverified.
- For the three completed questions, the endpoint occurred 0.739–0.774 s after the final fixture sample with Smart Turn versus 1.519–1.554 s with the silence-only policy. Those are audio-timeline values. The synchronous classifier adds processing time. Across 72 calls including resampling and feature extraction, median and p95 wall times were 46.22 and 49.50 ms, with mean process CPU time of 51.22 ms per call. Model initialization took 41.34 ms. Process working set with Silero already loaded went from 164.55 to 178.41 MiB after loading Smart Turn and 208.71 MiB after warm inference. No Gemma, Whisper transcription, or playback work ran in this benchmark.
- All 22 automated tests passed, including five Smart Turn policy tests for early completion, full capture after resumption, the pause and recording caps, fallback, and the existing barge-in callback.

## 2026-11-30 — v0.4 Smart Turn preprocessing and pause-score audit

- Live testing reported completion scores of 0.1404, 0.0270 and 0.0250. All three turns reached the 3 s pause limit. The source waveforms and capture settings from those turns were unavailable for this audit.
- Reviewed Pipecat's official local v3 analyzer, Whisper feature extractor, and turn-stop strategy. Both implementations feed the newest 8 s of mono audio, left-pad short audio, normalize the full padded waveform by its mean and variance, and produce 80 by 800 Whisper log-Mel features. ULTRON takes native float32 microphone input and uses SciPy polyphase resampling. Pipecat takes int16 PCM and uses pipecat-resampler for conversion to 16 kHz. Pipecat also includes 500 ms of pre-speech context plus the configured VAD onset delay when available. ULTRON keeps up to about 300 ms before onset confirmation and makes one prediction after about 0.72 s of Silero silence. Pipecat ordinarily evaluates at the VAD stop event and uses a silence fallback.
- Compared the exact same CPU model using ULTRON and the reference frontend/resampler on six Windows-synthesized fixtures and six public LibriSpeech read-speech clips. On identical 16 kHz float input, maximum absolute feature difference was 0.0000058 and maximum probability difference was 0.00885. Across the PCM/resampler comparison at 16, 44.1 and 48 kHz, 0 of 36 pairs changed the decision at 0.85. Maximum score differences were 0.00885, 0.18873 and 0.25653, respectively. This confirms close feature parity at 16 kHz and meaningful score sensitivity in some resampled cases. The replay does not verify the three live microphone inputs.
- At 0.72 s of added silence, the three clean synthetic questions scored 0.9830–0.9897. Two of six clean public human clips scored 0.1103 and 0.0107. These clips are read speech and their boundaries are not conversational turn labels. A quiet-speech-plus-noise probe also changed scores. Prosody, utterance boundaries, background audio and the amount of trailing silence are plausible contributors. The audit did not isolate one cause for the user's scores.
- Rescored at 0.18, 0.36, 0.72, 1.2, 1.8 and 2.4 s of added silence without enabling retries in the app. One clean human clip rose from 0.1103 to 0.8171 without crossing 0.85. Its quiet/noisy variant rose from 0.2878 to 0.8775 at 1.2 s. Another clean human clip stayed at or below 0.0353 after the initial 0.72 s check. A known unfinished synthetic fragment went from 0.6067 at 0.72 s to 0.8897 at 1.8 s with no additional speech. A later crossing can reduce some waits and can also cause a false endpoint. No evidence supports enabling stop-on-retry or reducing the threshold from these fixtures.
- Proposed next step: compare official and ULTRON scores on identical, explicitly captured local microphone samples. First run later scores in shadow mode and log the native rate, pre/post-window duration, peak/RMS, clipping and input overflow along with scores. Evaluate paired complete turns and unfinished pauses before allowing later scores to end a turn. No production code or thresholds were changed in this audit.

## 2026-11-30 — v0.4 standalone Smart Turn microphone shadow utility

- Added tools/smart_turn_shadow.py with 15 prompted scenarios covering completed questions, unfinished sentences, thinking pauses, quiet speech and 20–60 s explanations. Each scenario requires explicit Enter to start microphone capture and Enter to stop after at least 4 s of final quiet. A 120 s safety cap bounds memory. Modelling runs after capture and cannot stop the microphone.
- Both scorers inspect identical recorded slices at 0.72, 1.2, 1.5, 2, 2.5 and 3 s after Silero last detects speech, when enough real samples exist before resumption. The operator labels the final pause. Earlier candidates count as internal pauses. Per-checkpoint CSV includes probability and processing time. Summary compares first-check and retry policies, model misses, counterfactual false interruptions including the 3 s fallback, and estimated endpoint delay from Silero's boundary. The 3 s model score is diagnostic because it coincides with fallback. Estimates exclude Whisper, Gemma, and playback latency.
- Launch from the checkout with .venv/Scripts/python.exe -m tools.smart_turn_shadow. Reference features and pipecat-resampler 0.2.0 were provisioned in the external Smart Turn model directory. WAVs, capture metadata and CSVs go to the external smart_turn_tests directory. The utility refuses a session path inside the Git checkout.
- Verified a synthetic completed question with the actual CPU model and both preprocessors. All six 16 kHz checkpoint scores matched to four decimals, ranging from 0.8548 to 0.9836. A mocked recording verified sample retention. An injected-score check verified initial misses, later hits, false-pause counting and the absence of scoring beyond a pause. All 22 existing regressions passed. The 15 live microphone scenarios are ready for the operator and have no results yet. Production endpoint code and thresholds were unchanged.

## 2026-11-30 — v0.4 live shadow session recovery

- Inspected all 15 local mono 44.1 kHz ME6S recordings and their metadata. Durations ranged from 2.34 to 64.68 s, peak amplitude from 0.043 to 0.386 full scale, and quiet-trial RMS from 0.0057 to 0.0075. There were no clipped samples or reported input overflows. Silero detected speech and offline Whisper found words in every file. Whisper timestamps and the waveform envelope were used as corroborating checks. Some captures end very close to detected speech, and complete word endings cannot be guaranteed from these measurements.
- Silero detected only 0.00–2.01 s of trailing quiet. Six files had neither an internal gap nor a final quiet interval long enough for the 0.72 s first check. The other nine had at least one eligible pause, but every old JSON had a null final pause, so the old tool produced no CSVs. The offline and production Silero paths matched the first 1.5 s endpoint sample or absence of an endpoint for all 15 WAVs under replay with Smart Turn off. The utility continues through internal gaps and supplies the saved waveform to both scorers, while the production listener can close capture and buffers its own pre-roll.
- Replayed the original WAVs with both scorers and saved separate local results. Recovered 112 score rows from nine files, including 16 rows at final endpoints (scenarios 04, 14 and 15) and 96 rows across 13 internal pauses. No recording contained all six final checks. Both paths accepted scenario 04 at 0.72 s, with scores of 0.9685 and 0.9697. Neither path accepted 14 or 15 at an observed final checkpoint. Missing later observations are reported as unknown for retries.
- Each preprocessing path would have falsely stopped in 2 of 13 internal pauses on the first check or 3 of 13 with retries. Including the same 3 s fallback, the counterfactual totals were 7 and 8 false pauses, respectively. These are per-pause observations from a partial session, not per-turn accuracy rates or grounds to enable retries.
- The utility now retains four seconds of room audio after Enter, labels the trailing pause automatically, scores internal gaps even when the final tail is short, and supports offline session replay. It does not add synthetic silence. A mocked input test confirmed the four-second post-Enter capture. All 22 regression tests passed. No production settings or thresholds changed.

## 2026-11-30 — v0.4 Smart Turn investigation concluded

- Standard hands-free endpointing now waits for 2 seconds of continuous silence by default. Set ULTRON_SILENCE_TIMEOUT_SECONDS to a positive finite number of seconds to override it. Missing or invalid values use 2 seconds. This applies to Silero, RMS and the fallback from Smart Turn. Capture is checked at block boundaries. The 120 s recording cap still applies.
- Smart Turn stays experimental and off by default. Explicit opt-in via ULTRON_SMART_TURN=1, the standalone shadow utility and the local replay results remain available for later evaluation.
- Of 15 live recordings, nine yielded 112 paired-path score rows, including 16 rows at three final endpoints and 96 rows from 13 internal pauses. No recording had all six final checkpoints. Both preprocessing paths accepted one of the three observable final endpoints at 0.72 s. Neither accepted the other two at any available checkpoint. For each path, first-check scoring would have cut two internal pauses short, and adding retries would have cut three short. These per-pause counts exclude the 3 s fallback and do not establish complete-turn accuracy or latency on live speech.
- Smart Turn optimisation is deferred because the live recordings lacked complete endpoint tails, some completed speech received low scores, and retries added false interruption risk without improving the observed endpoint decisions. The fixed timeout gives a predictable pause budget while broader evidence is collected.
- All 24 regression tests passed, covering the new default, invalid configuration, an override after Smart Turn inference failure, opt-in gating and barge-in. Interruption recovery remains the next development task.

## 2026-11-30 — v0.4 interruption recovery

- Potential hands-free barge-in now pauses output while the microphone retains pre-roll and captures the interruption using the existing Silero endpoint path. Playback keeps its current cursor and generated buffers on one output stream. The listener transcribes the interruption once before deciding whether to resume or end the reply.
- Empty transcripts, standalone sound labels and uncertain no-speech results resume playback without a chat turn. The player uses a recent acoustic phrase boundary when one is available within 250 ms. Otherwise it resumes at the saved sample. It never restarts a completed segment or generates the active segment again. A nearby restart can briefly repeat part of the active phrase, and already-buffered device audio can still be heard at pause onset.
- Confirmed words, including short commands, discard the old reply and enter the existing chat path. The playback worker is joined before the next reply, so its queued or in-flight output cannot play in a later turn. Turning hands-free off while paused resumes the reply and prevents another automatic capture.
- Offline Faster-Whisper base.en CPU smoke test recognized Windows-synthesized stop, wait and a full question and yielded an empty transcript for seeded broadband noise. All 28 regression tests passed. They cover repeated empty or noisy attempts, genuine interruptions, pre-roll retention, phrase restart, the hands-free toggle during a pause and completion without restarting playback.
- Physical microphone and speaker behavior remains to be verified, including echo, other noise sources and naturally spoken short commands. The noise check uses Silero and Whisper evidence, so a confident hallucinated transcript may still be treated as speech.

## 2026-11-30 — v0.4 interruption validation audit

- Live testing reported a cough accepted as "Okay. Okay. So. So." The current interruption validator accepts lexical text unless Whisper reports both no-speech probability greater than 0.6 and average token log probability below -0.7. It has no repetition check and does not receive Silero confidence or duration. The original cough waveform and model metrics were unavailable for this audit.
- Replayed four cough, four breathing and four keyboard clips from ESC-50 through the production Silero capture and Faster-Whisper base.en CPU interruption path with Smart Turn off. Three coughs triggered barge-in and all three returned accepted text resembling laughter, "You", or "oh". No breathing or keyboard clip triggered barge-in. A separate seeded broadband-noise probe did not trigger Silero or produce text.
- The three accepted coughs had Whisper no-speech probabilities of 0.468–0.558, average token log probabilities of -1.178 to -0.762 and compression ratios of 0.20–0.54 on the production-path replay. The no-speech gate did not reject any of them. Four synthesized short responses (stop, wait, hmm and yes) all triggered barge-in and were accepted. Their no-speech probabilities were 0.028–0.213 and average token log probabilities were -0.800 to -0.481. A blanket log-probability cutoff at -0.7 would reject the stop and hmm fixtures.
- In a separate full-clip Silero probe, the three triggering coughs peaked at 0.718–0.929 and had longest contiguous runs above 0.35 of 160–320 ms. The short speech fixtures peaked at 0.951–0.981 and had longest runs of 352–512 ms. Total active duration overlapped between cough and speech (416–544 ms for triggering coughs and 352–512 ms for the words). These small fixture sets do not justify a fixed confidence or duration cutoff. The speech fixtures were synthesized and do not establish live short-word recall.
- A shadow text probe flagged the reported repeated-token pattern without flagging the four short responses or an ordinary single stutter. Repetition alone would miss cough transcriptions such as "You" and "oh" and can flag deliberate repeated speech. Recommend logging Whisper segment evidence together with Silero peak and longest continuous run, then validating a combined rejection rule on labelled local coughs and genuine short responses. Any rejection should use the existing playback-resume path. No production validation changes were made. All 28 regression tests passed.

## 2026-11-30 — v0.4 turn detection and interruption recovery checkpoint

Development is paused on dev/v0.4. The latest official release remains v0.3.1. This checkpoint includes the configurable two-second silence timeout, the experimental Smart Turn implementation and shadow utility, and playback pause and resume for rejected interruptions.

- Cough-related Whisper hallucinations remain an open bug. Live testing reported repeated filler words after a cough. In offline production-path replay, 3 of 4 cough fixtures triggered barge-in and produced accepted text. All four synthetic short responses were accepted. Breathing and keyboard fixtures did not trigger barge-in.
- Before tightening the validator, collect labelled local utterances and compare Whisper no-speech probability and average token log probability with Silero confidence, longest continuous speech-like run and text repetition. Include genuine short responses, intentional repetitions and quiet speech. Use the existing resume path when the evidence supports rejecting an interruption.
- The exact live failure has no saved waveform or confidence scores. The offline fixtures do not establish live short-word recall, and speaker echo remains a live regression check. Smart Turn remains opt-in. In the recovered shadow session, later scoring added a false interruption without recovering another observed endpoint.
- The checkpoint regression run passed all 28 tests. Reference audio, model weights, live recordings, shadow results and the handoff remain local.

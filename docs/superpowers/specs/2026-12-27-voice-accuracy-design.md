# Voice Lock Accuracy & Bilingual Verification Overhaul Design

**Date:** 2026-12-27  
**Status:** Approved  
**Extends:** [`docs/superpowers/specs/2026-12-14-owner-security-design.md`](2026-12-14-owner-security-design.md), [`docs/superpowers/specs/2026-12-15-multi-person-profiles-design.md`](2026-12-15-multi-person-profiles-design.md)

---

## 1. Intent, Empirical Diagnosis & Why

Voice Lock currently rejects the owner frequently during normal conversation ("Voice not recognized") even after commit `e98a595` lowered `VOICE_THRESHOLDS[Sensitivity.BALANCED]` from `0.55` to `0.45`. Simply lowering cosine thresholds further would degrade **False Acceptance Rate (FAR)** and compromise multi-person role isolation.

Root-cause investigation identified **five compounding defects** across signal preprocessing, utterance segmentation, VAD, audio/security coupling, and enrollment:

1. **Train/serve preprocessing skew & hard-spliced waveform corruption:**
   - `VoiceGate._push_verifying` (`core/security/voice_gate.py`) appends only VAD-positive 64 ms (`CHUNK_SIZE = 1024`) blocks to `_verify_blocks`, hard-splicing discontinuous frames without crossfading and cutting out quiet consonants and intra-word dips (`< 0.30 s`).
   - At runtime, `_identify_with_score` (`core/security/voice_lock_service.py`) calls `_trim_silence_for_embed`, dropping every 32 ms frame below `max(150.0, 0.25 * peak_rms)`. Any loud plosive, breath pop, or desk tap spikes `peak_rms`, wipes voiced frames, and injects broadband click artifacts into `sherpa-onnx` Fbank features.
   - Meanwhile, `EnrollmentSession.capture_step` does **not** call `_trim_silence_for_embed` and retains `_ENROLL_HANGOVER_S = 0.25 s` of trailing non-speech — producing contiguous 2.0 s templates compared against disjoint, hard-spliced 0.35–0.65 s probes.
2. **Short-duration ResNet34 embedding collapse & permanent single-shot rejection:**
   - `VoiceLockService` configures `verify_s = 0.65` and `min_s = 0.45`. WeSpeaker ResNet34 Temporal Statistics Pooling (trained on 2–3 s VoxCeleb segments) loses mean/variance stability below ~1.0 s.
   - In `VoiceGate._push_rejected`, a single borderline miss on the first `0.65 s` enters `GateState.REJECTED` and permanently discards the rest of a longer utterance until `0.45 s` of silence occurs.
   - Short natural backchannels (*"yes"*, *"stop"*, *"cancel"*) fall below `min_s` or fail cold-start verification after `open_silence_s = 2.5 s`.
3. **Energy-only `EnergyVad` with upward noise-floor poisoning:**
   - `EnergyVad` (`floor_init = 400.0`, `ratio = 2.2`, `min_rms = 200.0`, `ema_alpha = 0.05`) starts with a `880` int16 RMS threshold; soft conversational speech (`300–800` RMS) fails detection and is folded into `_noise_floor`, raising the threshold further right as the owner starts speaking.
   - Non-speech transients (typing, chair movement, AC/fan rumble) trigger `VERIFYING` and contaminate the verification clip. No DC-offset or sub-80 Hz high-pass filtering is applied.
4. **Adversarial cross-modal coupling & echo/lifecycle glitches in `main.py`:**
   - `_on_voice_rejected` calls `face_svc.trigger_verification("unknown_voice", lock_on_stranger=True, lock_on_empty=True)`. A single borderline voice reject while leaning back or in dim light locks the Mac even with no stranger present.
   - `set_speaking(True)` does not reset `VoiceGate`, relying on `_AUDIO_GAP_RESET_S = 1.2 s`. Short JARVIS replies (`< 1.2 s`) splice stale pre-reply audio into the next utterance.
   - In `_listen_audio`, a single `EchoGuard.is_user_speech() == True` block immediately clears `self._tail_until = 0.0`, letting room reverb of JARVIS's own voice bleed into `VoiceGate`.
5. **Thin, uncalibrated 3-sample base ResNet34 enrollment & zero telemetry:**
   - Measured owner profile in `config/security_profiles.json` (`wespeaker_en_voxceleb_resnet34`, 256-dim, 3 samples) shows pairwise enrollment cosines of **`[0.5950, 0.7273, 0.6272]`** and sample-to-centroid cosines of **`[0.8842, 0.8460, 0.8964]`** — leaving minimal headroom for runtime duration loss.
   - `_ENROLL_MIN_COSINE = 0.35` accepts outlier samples, all 3 prompts share the `"Jarvis, ..."` prefix, and there is no Arabic phonetic coverage or structured diagnostic telemetry.

**Bilingual requirement:** Interaction is **mostly English**, with **occasional natural Arabic** (for familiarity when trying JARVIS with friends). Adding Arabic support must incur **zero English accuracy degradation** and zero new Python package dependencies.

---

## 2. Approaches Considered

| Approach | Summary | Trade-off |
|---|---|---|
| **Approach A — Signal & Gate Overhaul** | Keep `wespeaker_en_voxceleb_resnet34` and existing 3-sample profile; fix contiguous speech spans, boundary-only trimming, 80 Hz HPF, progressive gate, echo/speaking resets, and `_on_voice_rejected` blast radius. | Fastest, zero downloads, zero re-enrollment. Retains heuristic `EnergyVad` (noise-floor poisoning, typing triggers) and the weaker 3-sample base ResNet34 profile. |
| **Approach B — Neural VAD + ResNet34-LM + 5-Sample Bilingual Enrollment *(Selected)*** | Approach A + `sherpa-onnx` Silero VAD (`silero_vad.onnx`, ~2 MB) + upgraded `wespeaker_en_voxceleb_resnet34_LM.onnx` (26.5 MB, 256-dim) + quality-gated 5-sample enrollment (including optional Arabic slot) + role-safe 15 s conversational speaker lease + clean SRP module extraction. | One-time ~28.5 MB download + ~20 s re-enrollment. Fixes every P0/P1 root cause with zero new pip packages and zero English penalty for Arabic support. `ResNet34-LM` is chosen over `CAM++_LM` because community evaluations show `CAM++` `ceil_mode` segment pooling introduces input-length-boundary artifacts whereas `ResNet34-LM` stays uniform across varying utterance lengths. |
| **Approach C — Full Production Biometric Suite** | Approach B + offline AS-Norm imposter cohort calibration, guarded rolling multi-prototype bank, Face+Voice threshold prior, and local FAR/FRR DET benchmark harness. | Highest cross-microphone adaptability over time, but significantly larger schema/calibration scope. Cleanly deferrable as a follow-on built on Approach B's ports. |

**Why chosen:** Approach B resolves all measured P0 and P1 causes while staying inside the existing `sherpa-onnx` + `numpy` stack and preserving clean interfaces (`VadDetector`, `GateConfig`, `VoiceThresholdPolicy`, `SpeakerLease`) for Approach C later.

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals
- **Unified, artifact-free DSP preprocessing** shared identically by enrollment, runtime `VoiceGate`, wake-word verification, and push-to-talk (DC removal, smooth 80 Hz high-pass filter, contiguous speech spans, boundary-only silence trimming).
- **Neural VAD (`SileroVad`)** via existing `sherpa-onnx` (~2 MB `silero_vad.onnx`), eliminating typing/bump triggers and noise-floor poisoning, with a bounded `AdaptiveEnergyVad` fallback for tests and offline environments.
- **Stronger speaker backbone (`wespeaker_en_voxceleb_resnet34_LM`)** — same 26.5 MB footprint, 256-dim output, and CPU cost as base ResNet34, with Large-Margin fine-tuning and length-stable pooling.
- **Zero-penalty Arabic + English support** via a quality-gated 5-sample enrollment where Step 4 captures short/wake-phrase cadence and Step 5 captures an optional Arabic phrase (or English fallback).
- **Progressive multi-stage `VoiceGate`** checking at `0.75 s`, `1.35 s`, and `2.00 s` instead of permanently rejecting on the first `0.65 s`.
- **Role-safe conversational speaker lease (`15.0 s`)** allowing natural short backchannels (*"yes"*, *"stop"*, *"تمام"*) without letting guests or imposters hijack the owner's session.
- **Lifecycle, echo-tail & blast-radius fixes in `main.py`** (`set_speaking(True)` reset, 3-block echo-tail confirmation, and safe `_on_voice_rejected` escalation).
- **Structured diagnostic telemetry** behind an opt-in `voice_lock_debug` config flag.
- **Surgical refactoring** of `core/security/voice_lock_service.py` (currently 1,031 lines) into focused single-responsibility modules following `.agents/skills/refactor`.

### Non-Goals
- Adding any new package to `requirements.txt` (everything uses installed `sherpa-onnx` 2.0.4 and `numpy`).
- Bundling an AS-Norm imposter cohort or online rolling template adaptation (deferred to Approach C).
- Anti-spoofing / replay liveness detection beyond existing biometric matching.

### Anti-Goals (Security & Architectural Invariants)
- **No weakening of multi-person isolation:** A `guest` speaking near the `owner` must never inherit the owner's conversational lease or pass as `owner` (enforced via `person_id` equality, `multi_speaker_margin`, and Face `STRANGER` revocation).
- **No silent cross-model embedding comparison:** Upgrading `MODEL_ID` from `wespeaker_en_voxceleb_resnet34` to `wespeaker_en_voxceleb_resnet34_LM` must fail closed on legacy profiles and clearly surface an upgrade/re-enroll banner in `VoiceLockOverlay`.
- **No Qt thread violations:** All audio, VAD, preprocessing, and ONNX inference stay strictly off the Qt main thread (per `AGENTS.md`).
- **No silent breakage of existing single-owner `ProfileStore` or test contracts:** Existing keyword arguments and exported symbols remain backward-compatible where practical.

---

## 4. Detailed Design

### 4.1 Unified Audio Preprocessing (`core/security/audio_prep.py` — new)

Pure `numpy` DSP module shared across enrollment, live verification, wake-word, and PTT:

- **`preprocess_pcm(pcm: np.ndarray, sample_rate: int = 16000) -> np.ndarray`**
  1. Converts mono `int16` (or `float32`) to 1-D `float32` in `[-1.0, 1.0]`.
  2. Subtracts DC mean.
  3. Applies a smooth zero-phase high-pass filter via `np.fft.rfft` with a cosine taper from **60 Hz (`0.0`) to 90 Hz (`1.0`)** (effective ~80 Hz cutoff) to eliminate laptop fan rumble, AC hum, and desk vibrations in `< 0.1 ms` without phase distortion or ringing.
- **`trim_boundaries(pcm_f32: np.ndarray, sample_rate: int = 16000, *, frame_ms: float = 20.0, pad_frames: int = 2, min_keep_s: float = 0.35) -> np.ndarray`**
  - Computes non-overlapping `frame_ms` (20 ms) frame RMS values.
  - Sets threshold `thr = max(0.004, 0.18 * np.percentile(rms, 85))` — immune to plosive or desk-tap spikes unlike `max(rms)`.
  - Finds the **first** and **last** frames with `rms >= thr`, expands by `pad_frames` (2 frames = 40 ms) on each side, and returns that **single contiguous slice**. **Never deletes interior frames**, eliminating time-domain splice clicks.
  - If the trimmed slice would be shorter than `min_keep_s` (`0.35 s`) or no frame crosses `thr`, returns `pcm_f32` unchanged.
- **`ClipQuality` (frozen dataclass)**
  - Fields: `duration_s: float`, `speech_rms: float`, `noise_floor_rms: float`, `snr_db: float`, `clipped_ratio: float`, `ok: bool`, `reason: str`.
- **`measure_clip_quality(pcm_i16: np.ndarray, sample_rate: int = 16000) -> ClipQuality`**
  - Computes 20 ms frame RMS in int16 scale after DC removal.
  - `speech_rms = np.percentile(rms, 85)`, `noise_floor_rms = max(1.0, np.percentile(rms, 15))`, `snr_db = 20.0 * log10(max(speech_rms, 1.0) / noise_floor_rms)`.
  - `clipped_ratio = mean(abs(x) >= 32700)`.
  - Acceptance gates (evaluated in order with guard clauses):
    - `speech_rms < 250.0` → `ok=False`, reason mentions speaking louder / closer to the mic.
    - `clipped_ratio > 0.01` → `ok=False`, reason mentions clipping / lowering mic gain or stepping back.
    - `snr_db < 8.0` → `ok=False`, reason mentions background noise / quieter room.
    - Otherwise `ok=True`, `reason=""`.

### 4.2 VAD Strategy Port (`core/security/ports.py`, `core/security/vad.py` — new)

- Add `VadDetector(Protocol)` to `core/security/ports.py`:
  - `def is_speech(self, block: np.ndarray) -> bool: ...`
  - `def reset(self) -> None: ...`
- **`SileroVad`** in `core/security/vad.py`:
  - Wraps `sherpa_onnx.VoiceActivityDetector` configured via `sherpa_onnx.SileroVadModelConfig(model=str(model_path), threshold=0.45, min_silence_duration=0.25, min_speech_duration=0.10, max_speech_duration=30.0, window_size=512)` inside `VadModelConfig(silero_vad=..., sample_rate=sample_rate, num_threads=1, provider="cpu", debug=False)`.
  - Buffers incoming mono `int16` samples, converts to `float32 / 32768.0`, and feeds exact `512`-sample windows (so `1024`-sample mic blocks run cleanly as two windows).
  - Returns `bool(self._vad.is_speech_detected())` and drains completed segments (`while not vad.empty(): vad.pop()`) so internal memory stays bounded.
  - `reset()` clears pending window samples and calls `self._vad.reset()`.
- **`AdaptiveEnergyVad`** in `core/security/vad.py` (with `EnergyVad` kept in `core/security/voice_gate.py` as a backward-compatible alias/subclass):
  - Removes DC mean before computing RMS.
  - `floor_init = 220.0`, `ratio = 2.6`, `min_rms = 180.0`, asymmetric EMA (`alpha_up = 0.01`, `alpha_down = 0.08`), and hard cap `max_floor = 900.0` so soft speech can never ratchet the noise floor out of reach.
  - `reset()` restores `_noise_floor` to `floor_init`.
- **`create_vad(sample_rate: int = 16000, *, model_path: Path | str | None = None) -> VadDetector`**:
  - Returns `SileroVad` when `speaker_engine.is_vad_ready(model_path)` is `True` and construction succeeds; otherwise falls back cleanly to `AdaptiveEnergyVad`.

### 4.3 Speaker Engine Upgrade & Dual-Asset Management (`core/security/speaker_engine.py`)

- **Speaker model constants:**
  - `MODEL_ID = "wespeaker_en_voxceleb_resnet34_LM"`
  - `MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"`
  - `MODEL_PATH = paths.data("models", "voice", "wespeaker_en_voxceleb_resnet34_LM.onnx")` (26.5 MB, 256-dim)
  - `LEGACY_MODEL_PATH = paths.data("models", "voice", "wespeaker_en_voxceleb_resnet34.onnx")`
- **VAD model constants:**
  - `VAD_MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"`
  - `VAD_MODEL_PATH = paths.data("models", "voice", "silero_vad.onnx")` (~2 MB)
  - `_MIN_VAD_BYTES = 200_000`
- **Helpers:**
  - `is_vad_ready(vad_model_path: Path | str | None = None) -> bool` (package installed AND file size `>= _MIN_VAD_BYTES`).
  - `has_legacy_model() -> bool` (`LEGACY_MODEL_PATH.is_file()` AND NOT `MODEL_PATH.is_file()`).
  - `_download_file(url: str, target: Path, min_bytes: int, label: str, logger, tell) -> tuple[bool, str]` (generalized atomic `.part` → `os.replace` helper reused by both speaker and VAD downloads).
  - `install_and_download()` ensures `sherpa-onnx` is installed, downloads both `MODEL_PATH` and `VAD_MODEL_PATH` atomically, and trial-loads both extractors.
- **Unified conditioning inside `SherpaSpeakerEmbedder.embed(pcm, sample_rate)`:**
  - Calls `preprocess_pcm(pcm, sample_rate)` followed by `trim_boundaries(..., sample_rate)` before `stream.accept_waveform(...)`.
  - Guarantees enrollment, live `VoiceGate`, wake-word, and PTT embeddings undergo 100% identical conditioning.

### 4.4 Progressive Multi-Stage `VoiceGate` (`core/security/voice_gate.py`)

- **`VerifyOutcome(str, Enum)`:** `ACCEPT = "accept"`, `DEFER = "defer"`, `REJECT = "reject"`.
- **`GateConfig` (frozen dataclass parameter object):**
  - `sample_rate: int = 16000`
  - `preroll_s: float = 0.32`
  - `onset_s: float = 0.12`
  - `verify_checkpoints_s: tuple[float, ...] = (0.75, 1.35, 2.00)`
  - `min_s: float = 0.45`
  - `end_silence_s: float = 0.35`
  - `open_silence_s: float = 2.5`
  - `reject_silence_s: float = 0.45`
  - `max_buffer_s: float = 4.0`
- Backward-compatible `VoiceGate.__init__`: accepts optional `config: GateConfig | None = None` as well as legacy keyword arguments (`sample_rate`, `preroll_s`, `onset_s`, `verify_s`, `min_s`, `end_silence_s`, `open_silence_s`, `reject_silence_s`). When `verify_s` is passed explicitly without `config`, builds `verify_checkpoints_s = (float(verify_s),)`.
- **`Verify` dataclass:**
  - `pcm: np.ndarray` (contiguous span from onset onward — **never** disjoint VAD-only slices)
  - `speech_s: float = 0.0` (accumulated VAD-active speech seconds)
  - `checkpoint_idx: int = 0`
  - `final: bool = True`
- **Contiguous span buffering:**
  - `_speech_span: list[np.ndarray]` captures **every** block from speech onset onward (including natural intra-word dips `< end_silence_s`), bounded by `max_buffer_s` (trimming oldest only if exceeded while keeping pre-roll intact in `_buffer`).
  - `_speech_samples` counts only VAD-active samples so silence does not prematurely trigger checkpoints.
- **Progressive resolution (`resolve(outcome: VerifyOutcome | bool)`):**
  - Maps `True` → `VerifyOutcome.ACCEPT`, `False` → `VerifyOutcome.REJECT`.
  - `ACCEPT`: flushes `_buffer`, clears `_speech_span`, transitions to `GateState.OPEN`, emits `Forward`.
  - `REJECT`: clears all buffers, resets `_next_checkpoint_idx`, transitions to `GateState.REJECTED`, emits `Rejected()`.
  - `DEFER`: valid only when `not _pending_final`. Keeps `_buffer` and `_speech_span` intact, increments `_next_checkpoint_idx`, and returns to `GateState.VERIFYING` so the next checkpoint re-scores on the fuller contiguous utterance. If no checkpoints remain or `_pending_final` is `True`, `DEFER` falls back safely to `REJECT`.
- **Termination paths:**
  - Reaching the final checkpoint (`2.00 s`), hitting `end_silence_s` (`0.35 s`) with `_speech_samples >= min_s`, or `flush_on_release()` (PTT) with `_speech_samples >= min_s` emits `Verify(..., final=True)`.
  - Speech ending below `min_s` (`0.45 s`) resets silently to `IDLE`.
  - `reset()` also calls `self._vad.reset()` so Silero VAD RNN state never leaks across pauses.

### 4.5 Threshold Policies & Role-Safe Conversational Speaker Lease (`core/security/sensitivity.py`, `core/security/speaker_lease.py`)

- **`VoiceThresholdPolicy` (frozen dataclass)** in `core/security/sensitivity.py`:
  - Fields: `accept: float`, `hard_reject: float`, `wake: float`, `lease_short: float`.
- **`VOICE_POLICIES: dict[Sensitivity, VoiceThresholdPolicy]`:**

  | Sensitivity | `accept` (`T_accept`) | `hard_reject` (`T_hard_reject`) | `wake` (`T_wake`) | `lease_short` (`T_lease`, `< 0.85 s`) |
  |---|---:|---:|---:|---:|
  | `STANDARD` | `0.40` | `0.22` | `0.36` | `0.34` |
  | `BALANCED` *(default)* | `0.46` | `0.26` | `0.42` | `0.39` |
  | `STRICT` | `0.54` | `0.32` | `0.50` | `0.47` |

- `VOICE_THRESHOLDS: dict[Sensitivity, float]` is derived directly from `{s: p.accept for s, p in VOICE_POLICIES.items()}` for backward compatibility.
- **Why Arabic works with zero English penalty:**
  - `best_score(emb, profile.samples, profile.centroid)` evaluates `max(cos(emb, centroid), max_i cos(emb, s_i))`.
  - English speech matches the 4 English prototypes + centroid at full strength.
  - Arabic speech matches the optional 5th Arabic prototype directly via `best_score`, recovering the cross-lingual phonetic shift (`~0.08–0.15`) without a second model or any English regression.
- **`SpeakerLease`** (`core/security/speaker_lease.py` — new):
  - Parameters: `lease_s: float = 15.0`, `short_utterance_s: float = 0.85`, `multi_speaker_margin: float = 0.05`.
  - `grant(match: IdentityMatch, *, now: float, second_best_score: float | None = None) -> bool`:
    - Grants (or refreshes) the lease for `match` only when `second_best_score is None` or `(match.score - second_best_score) >= multi_speaker_margin`. Returns whether the lease was granted.
  - `active_speaker(now: float) -> IdentityMatch | None`: returns lease holder if unexpired (`now < expires_at`), else clears and returns `None`.
  - `allows_short_match(match: IdentityMatch, *, speech_s: float, threshold: float, now: float, viewer: IdentityMatch | None = None) -> bool`:
    - True **only** when all hold:
      1. Lease is active and unexpired (`active = self.active_speaker(now)` is not `None`).
      2. `speech_s < self.short_utterance_s`.
      3. `match.person_id == active.person_id` (prevents a guest from hijacking an owner's lease).
      4. `match.score >= threshold` (`policy.lease_short`).
      5. `viewer` is **not** `ANONYMOUS_GUEST` (if Face Lock sees a stranger, no lease shortcut is allowed).
  - `revoke() -> None`: clears the active lease immediately.
  - Lease is revoked on: `REJECT`, speaker change, Face `STRANGER` (`ANONYMOUS_GUEST`), sleep, lock, profile clear/re-enroll, or Voice Lock toggle.

### 4.6 Quality-Gated 5-Sample Bilingual Enrollment (`core/security/voice_enrollment.py` — new)

Extracted cleanly from `core/security/voice_lock_service.py` (with `ENROLL_PROMPTS` and `EnrollmentSession` re-exported from `voice_lock_service.py` for backward compatibility).

- **`EnrollmentStepSpec` (frozen dataclass):** `prompt: str`, `target_speech_s: float`, `min_consistency: float`, `optional_bilingual: bool = False`.
- **`ENROLL_STEPS: tuple[EnrollmentStepSpec, ...]`** (with `ENROLL_PROMPTS = tuple(s.prompt for s in ENROLL_STEPS)`):
  1. `"Check my calendar for tomorrow and show any morning meetings."` (`target_speech_s=2.0`, `min_consistency=0.0`)
  2. `"What is the weather like outside, and do I need a jacket tonight?"` (`target_speech_s=2.0`, `min_consistency=0.55`)
  3. `"Open the browser, search for nearby coffee shops, and read the top result."` (`target_speech_s=2.0`, `min_consistency=0.55`)
  4. `"Hey Jarvis, stop. Jarvis, wake up and listen closely."` (`target_speech_s=1.5`, `min_consistency=0.55`)
  5. `"Speak naturally in Arabic for two seconds (e.g. «يا جارفيس، إيه الأخبار النهاردة وشوفلي جدول بكره») — or read: Jarvis, remind me to take a break at five o'clock."` (`target_speech_s=2.0`, `min_consistency=0.42`, `optional_bilingual=True`)
- **Capture & validation behavior:**
  - Uses injected `vad_factory` (defaulting to `create_vad(sample_rate)`) instead of hardcoded `EnergyVad`.
  - Records a **contiguous** speech span from speech onset through `target_speech_s` of VAD-active speech + `0.25 s` trailing hangover.
  - Runs `measure_clip_quality(pcm, sample_rate)` **before** embedding; returns `(False, quality.reason)` so the user retries *only that step* without losing earlier steps.
  - Extracts embedding via `embedder.embed(pcm, sample_rate)` (which applies `preprocess_pcm` + `trim_boundaries`).
  - For steps `>= 2` (`min_consistency > 0.0`), computes cosine against the running `centroid(self._samples)`. If `< step_spec.min_consistency`, rejects *only that step* with a clear message instead of wiping all prior samples in `finish()`.
  - `finish()` requires `len(self._samples) >= len(ENROLL_STEPS)` (5), persists via `self._service._complete_enrollment(self, samples)`, and enables Voice Lock only for `OWNER_ID`.

### 4.7 `VoiceLockService` Orchestration & Telemetry (`core/security/voice_lock_service.py`, `memory/config_manager.py`)

- Slimmed down into a clean orchestration service delegating DSP (`audio_prep.py`), VAD (`vad.py`), lease policy (`speaker_lease.py`), and enrollment (`voice_enrollment.py`).
- **Progressive evaluation helper `_evaluate_verify(ev: Verify)`:**
  - Scores probe against all active candidates, tracking `(best_match_raw, best_score, second_best_score, best_sample_idx)`.
  - Calls `policy = VOICE_POLICIES[self._sensitivity]`.
  - Full accept: `best_score >= policy.accept` → grant/refresh lease (with `second_best_score`), set active speaker, return `VerifyOutcome.ACCEPT`.
  - Lease short-utterance accept: when `ev.final` and `best_match_raw is not None` and `self._lease.allows_short_match(best_match_raw, speech_s=ev.speech_s, threshold=policy.lease_short, now=now, viewer=viewer)` → accept without extending the lease.
  - Deferral: when `not ev.final` and `best_score >= policy.hard_reject` → return `VerifyOutcome.DEFER`.
  - Reject: revoke lease, record `_last_reject_info = (best_score, thr_used)`, return `VerifyOutcome.REJECT`.
- **`reset_gate(*, keep_lease: bool = False) -> None`:**
  - When `keep_lease=True` (used by `main.py::set_speaking(True)`), resets only the audio gate buffer/state and VAD RNN state while keeping the active conversational lease intact.
  - When `keep_lease=False` (default: sleep, lock, clear profile, toggle), also revokes the lease and clears `active_speaker`.
- **`verify_wake_clip(pcm: np.ndarray) -> bool`:**
  - Scores wake clip against `policy.wake` threshold (does not grant a full lease on a tiny wake phrase unless it meets `policy.accept`).
- **Telemetry (`VerificationTelemetry` frozen dataclass + `config_manager` flag):**
  - Add `get_voice_lock_debug() -> bool` and `save_voice_lock_debug(enabled: bool) -> None` to `memory/config_manager.py` (default `False`).
  - Always log concise rejection line: `SYS: Voice not recognized (score {score:.2f} < {thr:.2f}, {speech_s:.2f}s, {vad_kind}) — ignored.`
  - When `get_voice_lock_debug()` is `True`, log structured single-line telemetry on every `Verify` resolution: `dur_raw_s`, `dur_trim_s`, `speech_s`, `ckpt`, `final`, `snr_db`, `score`, `second_best`, `best_sample`, `thr`, `lease`, `vad`, `decision`.
- **`status()` additions:**
  - `"vad_ready": bool`
  - `"vad_kind": "silero" | "energy"`
  - `"needs_model_upgrade": bool` (`has_legacy_model()` OR legacy speaker model present while `MODEL_PATH` missing).

### 4.8 `main.py` Audio Lifecycle, Echo-Tail & Security Coupling

- **`set_speaking(True)`:** calls `self._voice_lock.reset_gate(keep_lease=True)` so short replies (`< 1.2 s`) never splice pre-reply speech into the next utterance while keeping the active conversational lease.
- **`_ensure_wake_detector`:** updates `verify` callback to `lambda pcm: (not self._voice_lock.active) or self._voice_lock.verify_wake_clip(pcm)`.
- **3-block echo-tail exit in `_listen_audio`:**
  - Maintain `self._tail_user_blocks: list[np.ndarray] = []` (reset when `set_speaking(True)` or `_echo.reset()`).
  - While `_tail_active()`: append blocks where `self._echo.is_user_speech(...)` is `True`; reset the buffer on any echo block. Only after **3 consecutive** user blocks (~192 ms) clear `self._tail_until = 0.0` and feed the buffered blocks + current block through `_voice_lock.feed(...)` (or `emit`) so opening syllables aren't clipped and speaker reverb cannot bleed in.
- **Blast-radius containment in `_on_voice_rejected(score: float, threshold: float)`:**
  - Look up `hard_reject = VOICE_POLICIES[Sensitivity.parse(get_voice_lock_sensitivity())].hard_reject`.
  - If `score >= hard_reject` (borderline): call `face_svc.trigger_verification("unknown_voice", lock_on_stranger=True, lock_on_empty=False)`.
  - If `score < hard_reject` (clear imposter): record `now = time.monotonic()` in `self._hard_reject_times` (pruning entries older than `20.0 s`); pass `lock_on_empty=(len(self._hard_reject_times) >= 2)`.

### 4.9 `VoiceLockOverlay` (`gui/voice_lock_overlay.py`)

- Reads prompt list and step count dynamically from `EnrollmentSession.prompts` (`total = len(prompts)`, `STEP {min(step + 1, total)}/{total}`) instead of hardcoding `3`.
- When `status().get("needs_model_upgrade")` is `True` (and owner overlay, not non-owner enroll-only):
  - Displays `STATUS: UPGRADE AVAILABLE` in `C.AMB`.
  - Shows install button labeled `UPGRADE & RE-ENROLL (~28 MB)` and enables it so one click downloads `wespeaker_en_voxceleb_resnet34_LM.onnx` + `silero_vad.onnx`.
- Displays per-step quality/consistency feedback returned by `session.capture_step()` directly in `_feedback_lbl` without wiping prior steps.

---

## 5. Refactoring & Modularity Strategy

Guided by `.agents/skills/refactor`:

- **Extract Modules (SRP):** Break `core/security/voice_lock_service.py` (1,031 lines) into cohesive modules: `audio_prep.py` (pure DSP + quality metrics), `vad.py` (Silero + bounded energy strategies), `speaker_lease.py` (conversational lease policy), `voice_enrollment.py` (5-step enrollment session), and `voice_lock_service.py` (thin orchestration worker).
- **Strategy Pattern:** `VadDetector` protocol decouples `VoiceGate` and `EnrollmentSession` from concrete VAD implementations (`SileroVad` vs `AdaptiveEnergyVad`).
- **Parameter Object:** `GateConfig` and `VoiceThresholdPolicy` eliminate long parameter lists and scattered magic numbers.
- **Replace Type Code with Enum:** `VerifyOutcome` replaces bare booleans in progressive verification resolution.
- **Guard Clauses & Small Functions:** Every extracted helper stays under ~50 lines with flat early returns.
- **Dead Code Removal:** Delete `_trim_silence_for_embed` once `audio_prep.trim_boundaries` is wired in `SherpaSpeakerEmbedder.embed()`.
- **One Thing at a Time:** Separate pure extractions and behavior changes into small, independently tested commits.

---

## 6. Verification & Rollout Strategy

- **Automated test suite (offscreen, deterministic, `FakeClock`, no hardware):**
  - `tests/security/test_audio_prep.py` — DC removal, 80 Hz HPF attenuation, boundary-only trim (plosive spike & interior dip preservation), `ClipQuality` gates.
  - `tests/security/test_vad.py` — `SileroVad` windowing/draining/reset (mocked `sherpa_onnx`), `AdaptiveEnergyVad` floor non-poisoning and cap, `create_vad` fallback.
  - `tests/security/test_voice_gate.py` — contiguous `_speech_span`, progressive `0.75 → 1.35 → 2.00 s` `DEFER → ACCEPT`, immediate hard `REJECT`, `final=True` at utterance end & PTT release, VAD reset on `gate.reset()`.
  - `tests/security/test_speaker_lease.py` — lease grant/margin, short-utterance pass, expiry, different-speaker rejection, Face `STRANGER` rejection, revoke.
  - `tests/security/test_voice_enrollment.py` — 5-step prompts, quality rejection without wiping earlier steps, bilingual step 5 `0.42` consistency tolerance vs English `0.55`.
  - `tests/security/test_voice_lock_service.py` — dual-asset download/upgrade status, unified `embed()` conditioning, progressive resolution, `reset_gate(keep_lease=True)`, `verify_wake_clip`, telemetry logging.
  - `tests/security/test_main_wiring.py` — `set_speaking(True)` reset with `keep_lease=True`, 3-block echo-tail exit, `verify_wake_clip` hook, `_on_voice_rejected` borderline vs repeated hard-reject escalation.
  - `tests/security/test_voice_lock_overlay.py` — dynamic 5-step flow and upgrade banner.
- **Full regression command:** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v`.
- **Live hardware validation (manual, post-implementation):**
  1. Click `UPGRADE & RE-ENROLL (~28 MB)` in `CONTROLS → VOICE LOCK`.
  2. Complete 5-phrase enrollment (4 English + 1 Arabic phrase).
  3. Test normal English commands, short backchannels (*"yes"*, *"stop"*, *"cancel"*), Arabic phrases, and confirm a friend / YouTube playback is rejected cleanly.
  4. Optionally enable `voice_lock_debug` briefly to confirm genuine score margins stay comfortably above `T_accept`.

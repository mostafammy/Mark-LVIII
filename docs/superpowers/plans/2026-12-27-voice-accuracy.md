# Voice Lock Accuracy & Bilingual Verification Overhaul Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate false rejections in Voice Lock across English commands, short backchannels, and occasional Arabic speech by fixing DSP/segmentation corruption, upgrading to `sherpa-onnx` Silero VAD + `wespeaker_en_voxceleb_resnet34_LM`, adding progressive verification + a role-safe 15 s speaker lease, and refactoring `voice_lock_service.py` into cohesive single-responsibility modules without weakening FAR or multi-person role isolation.

**Architecture:** Decompose `core/security/voice_lock_service.py` (1,031 lines) into four focused modules — `audio_prep.py` (pure DSP + clip quality), `vad.py` (`SileroVad` + bounded `AdaptiveEnergyVad` behind a `VadDetector` protocol), `speaker_lease.py` (role-safe conversational lease), and `voice_enrollment.py` (quality-gated 5-step bilingual enrollment). Upgrade `speaker_engine.py` to download/load both `wespeaker_en_voxceleb_resnet34_LM.onnx` and `silero_vad.onnx` and run unified `preprocess_pcm` + `trim_boundaries` inside `embed()`. Upgrade `VoiceGate` with `GateConfig`, contiguous `_speech_span`, and progressive `VerifyOutcome` checkpoints; tighten `main.py` speaking reset, 3-block echo-tail exit, and `_on_voice_rejected` blast radius; update `VoiceLockOverlay` to render 5 dynamic steps and an upgrade banner.

**Tech Stack:** Python 3.11 (`.venv`), `numpy` 2.4, `sherpa-onnx` 2.0.4 (WeSpeaker ResNet34-LM + Silero VAD), `PyQt6`, stdlib `unittest` (no `pytest`).

**Spec:** [`docs/superpowers/specs/2026-12-27-voice-accuracy-design.md`](../specs/2026-12-27-voice-accuracy-design.md)

---

## Global Constraints

- Follow `AGENTS.md`: no Qt widgets created/touched off the Qt main thread; `config/api_keys.json` written only via `memory/config_manager.py`; no new dependencies added to `requirements.txt` (use installed `sherpa-onnx` 2.0.4 and `numpy`).
- Follow `.agents/skills/refactor`: keep functions small (`< 50` lines) with single responsibility and flat guard clauses; replace magic numbers with named constants; no circular imports; remove dead code (`_trim_silence_for_embed`) once replaced; keep structural extractions separate from behavior changes in clean commits.
- Biometric model contract: `MODEL_ID = "wespeaker_en_voxceleb_resnet34_LM"` (26.5 MB, 256-dim), `VAD_MODEL_PATH = paths.data("models", "voice", "silero_vad.onnx")` (~2 MB). Fail closed on legacy `wespeaker_en_voxceleb_resnet34` profiles — never compare embeddings across models.
- Thresholds (`VOICE_POLICIES`):
  - `STANDARD`: `accept=0.40`, `hard_reject=0.22`, `wake=0.36`, `lease_short=0.34`
  - `BALANCED` (default): `accept=0.46`, `hard_reject=0.26`, `wake=0.42`, `lease_short=0.39`
  - `STRICT`: `accept=0.54`, `hard_reject=0.32`, `wake=0.50`, `lease_short=0.47`
- Security invariants: `SpeakerLease` (`15.0 s`, `short_utterance_s=0.85`, `multi_speaker_margin=0.05`) never allows a different `person_id` or a Face `STRANGER` (`ANONYMOUS_GUEST`) to inherit an active lease.
- Tests use stdlib `unittest` via `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v`. Domain tests inject `FakeClock`; no real mic, camera, network, or sleeps.
- Explicit `git add` only; never `git add -A` or `git commit -a`.

## Design & Refactoring Principles Applied

| Principle / Pattern | Where | Why |
|---|---|---|
| **Single Responsibility (SRP)** | `audio_prep.py`, `vad.py`, `speaker_lease.py`, `voice_enrollment.py`, `voice_lock_service.py` | Splits a 1,031-line module into cohesive, independently testable units |
| **Strategy Pattern** | `VadDetector` protocol (`SileroVad` / `AdaptiveEnergyVad`) | Decouples `VoiceGate` and `EnrollmentSession` from concrete VAD backends |
| **Parameter Object** | `GateConfig`, `VoiceThresholdPolicy`, `EnrollmentStepSpec` | Replaces scattered numeric kwargs and magic numbers with typed frozen dataclasses |
| **Replace Type Code with Enum** | `VerifyOutcome` (`ACCEPT`, `DEFER`, `REJECT`) | Makes progressive multi-stage resolution explicit and type-safe |
| **Guard Clauses & Flat Returns** | `measure_clip_quality`, `SpeakerLease.allows_short_match`, `_evaluate_verify` | Eliminates deep nesting and keeps every function `< 50` lines |
| **Dead Code Removal** | Remove `_trim_silence_for_embed` | Replaced by unified `audio_prep.trim_boundaries` inside `SherpaSpeakerEmbedder.embed` |
| **Backward-Compatible Adapters** | `VoiceGate` kwargs, `EnergyVad` alias, `VOICE_THRESHOLDS`, re-exported `EnrollmentSession` | Existing callers and tests keep working unchanged during incremental migration |

## Review Focus

1. **Loud plosive / desk tap mid-utterance** — must not wipe voiced speech frames or splice interior holes; pinned by `test_plosive_spike_does_not_wipe_speech_or_slice_interior` (Task 1).
2. **Soft conversational speech on `AdaptiveEnergyVad` fallback** — must not poison `_noise_floor` upward past speech RMS; pinned by `test_adaptive_energy_vad_soft_speech_does_not_poison_floor` (Task 2).
3. **Guest speaking a short command during Owner's 15 s lease or while Face Lock sees `STRANGER`** — must be rejected and revoke the lease; pinned by `test_lease_rejects_different_speaker_and_revokes_on_stranger_face` (Tasks 5 & 6).
4. **Existing install upgrading from legacy `wespeaker_en_voxceleb_resnet34` with `voice_lock_enabled=True`** — must fail closed, report `needs_model_upgrade=True`, and display the upgrade banner in `VoiceLockOverlay`; pinned by `test_legacy_model_upgrade_status_and_overlay_banner` (Tasks 6 & 8).
5. **Short JARVIS reply (`< 1.2 s`) + speaker echo tail before user speech** — `set_speaking(True)` must clear stale gate buffers while preserving lease, and echo tail must require 3 consecutive user blocks before opening; pinned by `test_set_speaking_resets_gate_preserving_lease` and `test_echo_tail_requires_consecutive_user_blocks` (Task 7).

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `core/security/audio_prep.py` | Create | `preprocess_pcm`, `trim_boundaries`, `ClipQuality`, `measure_clip_quality` |
| `core/security/ports.py` | Modify | Add `VadDetector` protocol |
| `core/security/vad.py` | Create | `SileroVad`, `AdaptiveEnergyVad`, `create_vad` |
| `core/security/speaker_engine.py` | Modify | Upgrade to `wespeaker_en_voxceleb_resnet34_LM` + `silero_vad.onnx`, unified `embed()` conditioning, `is_vad_ready`, `has_legacy_model` |
| `core/security/voice_gate.py` | Modify | `VerifyOutcome`, `GateConfig`, contiguous `_speech_span`, progressive checkpoints, VAD reset, `EnergyVad` compat alias |
| `core/security/sensitivity.py` | Modify | `VoiceThresholdPolicy`, `VOICE_POLICIES`, derived `VOICE_THRESHOLDS` |
| `core/security/speaker_lease.py` | Create | `SpeakerLease` role-safe conversational lease |
| `memory/config_manager.py` | Modify | `get_voice_lock_debug` / `save_voice_lock_debug` |
| `core/security/voice_enrollment.py` | Create | `EnrollmentStepSpec`, 5 `ENROLL_STEPS`, quality-gated bilingual `EnrollmentSession` |
| `core/security/voice_lock_service.py` | Modify | Slim orchestration worker, progressive verify, `SpeakerLease`, `verify_wake_clip`, `reset_gate(keep_lease=...)`, telemetry, `status()` additions, delete `_trim_silence_for_embed` |
| `main.py` | Modify | `set_speaking(True)` reset, `verify_wake_clip`, 3-block echo-tail exit, blast-radius-safe `_on_voice_rejected` |
| `gui/voice_lock_overlay.py` | Modify | Dynamic 5-step prompts + `needs_model_upgrade` banner/button |
| `AGENTS.md`, `readme.md` | Modify | Document upgraded Voice Lock architecture and `voice_lock_debug` flag |
| `tests/security/test_*.py` | Create/Modify | Unit and offscreen Qt tests covering every task and Review Focus case |

---

### Task 1: Pure DSP Audio Preprocessing & Clip Quality Gates

**Files:**
- Create: `core/security/audio_prep.py`
- Test: `tests/security/test_audio_prep.py`

**Interfaces:**
- Consumes: `numpy` only (no `sherpa_onnx`, no Qt, no config imports).
- Produces:
  - `ClipQuality` (frozen dataclass): `duration_s: float`, `speech_rms: float`, `noise_floor_rms: float`, `snr_db: float`, `clipped_ratio: float`, `ok: bool`, `reason: str`.
  - `preprocess_pcm(pcm: np.ndarray, sample_rate: int = 16000) -> np.ndarray` (float32 1-D in `[-1.0, 1.0]`, DC removed, zero-phase 60–90 Hz cosine-tapered `rfft` high-pass filter).
  - `trim_boundaries(pcm_f32: np.ndarray, sample_rate: int = 16000, *, frame_ms: float = 20.0, pad_frames: int = 2, min_keep_s: float = 0.35) -> np.ndarray` (leading/trailing trim only using `thr = max(0.004, 0.18 * np.percentile(rms, 85))`).
  - `measure_clip_quality(pcm_i16: np.ndarray, sample_rate: int = 16000) -> ClipQuality` (gates: `speech_rms >= 250.0`, `clipped_ratio <= 0.01`, `snr_db >= 8.0`).

- [ ] **Step 1: Write failing tests in `tests/security/test_audio_prep.py`**

```python
def test_preprocess_removes_dc_and_attenuates_low_frequency_rumble(self)
    # 50 Hz rumble + DC offset attenuated > 15 dB; 500 Hz speech preserved within 1 dB.
def test_trim_boundaries_strips_leading_and_trailing_silence(self)
    # 0.5 s silence + 0.8 s 440 Hz tone + 0.5 s silence -> keeps ~0.88 s (tone + 40 ms pads).
def test_plosive_spike_does_not_wipe_speech_or_slice_interior(self)
    # 0.4 s tone + 0.1 s quiet dip + 0.02 s full-scale spike + 0.4 s tone -> interior dip preserved intact (contiguous single slice >= 0.9 s).
def test_trim_boundaries_keeps_short_clip_above_min_keep_floor(self)
def test_measure_clip_quality_rejects_quiet_clipped_and_noisy_clips(self)
    # Assert speech_rms < 250, clipped_ratio > 0.01, snr_db < 8.0 each return ok=False with descriptive reason.
def test_measure_clip_quality_accepts_clean_speech(self)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.security.test_audio_prep -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'core.security.audio_prep'`.

- [ ] **Step 3: Implement `core/security/audio_prep.py`**

Keep each function under 45 lines with named module constants (`_HPF_LOW_HZ = 60.0`, `_HPF_HIGH_HZ = 90.0`, `_TRIM_MIN_THR = 0.004`, `_TRIM_PCT_Q = 85`, `_TRIM_PCT_MULT = 0.18`, `_MIN_SPEECH_RMS = 250.0`, `_MAX_CLIPPED_RATIO = 0.01`, `_CLIP_LEVEL = 32700`, `_MIN_SNR_DB = 8.0`). Handle empty arrays and 2-D mono input safely.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m unittest tests.security.test_audio_prep -v`  
Expected: PASS (all 6 tests).

- [ ] **Step 5: Commit**

```bash
git add core/security/audio_prep.py tests/security/test_audio_prep.py
git commit -m "feat(security): add pure numpy audio_prep DSP and clip quality gates"
```

---

### Task 2: `VadDetector` Strategy Port, `SileroVad`, and Bounded `AdaptiveEnergyVad`

**Files:**
- Modify: `core/security/ports.py`
- Create: `core/security/vad.py`
- Modify: `core/security/voice_gate.py` (re-export `EnergyVad` pointing to `AdaptiveEnergyVad` to preserve backward compatibility)
- Test: `tests/security/test_vad.py`

**Interfaces:**
- Consumes: `core.security.speaker_engine` (lazy import inside `create_vad` to avoid circular imports).
- Produces:
  - `ports.VadDetector(Protocol)`: `is_speech(self, block: np.ndarray) -> bool`, `reset(self) -> None`.
  - `vad.SileroVad(model_path: Path | str, sample_rate: int = 16000, *, threshold: float = 0.45, min_silence_duration: float = 0.25, min_speech_duration: float = 0.10, max_speech_duration: float = 30.0, window_size: int = 512)`.
  - `vad.AdaptiveEnergyVad(sample_rate: int = 16000, floor_init: float = 220.0, ratio: float = 2.6, min_rms: float = 180.0, alpha_up: float = 0.01, alpha_down: float = 0.08, max_floor: float = 900.0, ema_alpha: float | None = None)`.
  - `vad.create_vad(sample_rate: int = 16000, *, model_path: Path | str | None = None) -> VadDetector`.

- [ ] **Step 1: Write failing tests in `tests/security/test_vad.py`**

```python
def test_silero_vad_chunks_1024_blocks_into_512_windows_and_drains(self)
    # Mock sherpa_onnx module; feed 1024-sample block; assert accept_waveform called twice with len 512, pop() drains segments, reset() clears pending buffer & calls vad.reset().
def test_adaptive_energy_vad_soft_speech_does_not_poison_floor(self)
    # Feed 20 blocks of 450 RMS soft speech on default init; assert noise_floor never exceeds max_floor (900.0) and never rises sharply above initial floor while detecting speech cleanly.
def test_adaptive_energy_vad_removes_dc_offset_and_resets(self)
    # Constant DC block of +5000 must return is_speech == False; reset() restores floor_init.
def test_create_vad_falls_back_to_adaptive_energy_when_model_missing(self)
def test_create_vad_returns_silero_when_ready(self)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.security.test_vad -v`  
Expected: FAIL with `ModuleNotFoundError: No module named 'core.security.vad'`.

- [ ] **Step 3: Implement `VadDetector` in `core/security/ports.py`, `core/security/vad.py`, and compat alias in `core/security/voice_gate.py`**

If a caller passes legacy `ema_alpha`, apply it to both `alpha_up` and `alpha_down` for compatibility. `SileroVad` must keep `sherpa_onnx` imported lazily inside `__init__` and satisfy `VadDetector`.

- [ ] **Step 4: Run tests to verify pass (including existing `test_voice_gate`)**

Run: `.venv/bin/python -m unittest tests.security.test_vad tests.security.test_voice_gate -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add core/security/ports.py core/security/vad.py core/security/voice_gate.py tests/security/test_vad.py
git commit -m "refactor(security): extract VadDetector port with SileroVad and bounded AdaptiveEnergyVad"
```

---

### Task 3: Upgrade `speaker_engine.py` to ResNet34-LM + Silero VAD & Unified `embed()`

**Files:**
- Modify: `core/security/speaker_engine.py`
- Modify: `tests/security/test_voice_lock_service.py` (update/add `speaker_engine` tests)

**Interfaces:**
- Consumes: `core.security.audio_prep.preprocess_pcm`, `core.security.audio_prep.trim_boundaries`.
- Produces:
  - `MODEL_ID = "wespeaker_en_voxceleb_resnet34_LM"`
  - `MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"`
  - `MODEL_PATH = paths.data("models", "voice", "wespeaker_en_voxceleb_resnet34_LM.onnx")`
  - `LEGACY_MODEL_PATH = paths.data("models", "voice", "wespeaker_en_voxceleb_resnet34.onnx")`
  - `VAD_MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"`
  - `VAD_MODEL_PATH = paths.data("models", "voice", "silero_vad.onnx")`
  - `is_vad_ready(vad_model_path: Path | str | None = None) -> bool`
  - `has_legacy_model() -> bool`
  - `install_and_download(logger=print, notify=None) -> tuple[bool, str]` (downloads both speaker + VAD models atomically via shared `_download_file` helper and trial-loads both).

- [ ] **Step 1: Write/update failing tests in `tests/security/test_voice_lock_service.py`**

```python
def test_speaker_engine_targets_resnet34_lm_and_silero_vad(self)
    # Assert MODEL_ID == "wespeaker_en_voxceleb_resnet34_LM", VAD_MODEL_PATH name == "silero_vad.onnx", has_legacy_model() True only when legacy exists and new model missing.
def test_embed_runs_preprocess_and_trim_boundaries_before_extractor(self)
    # Spy on preprocess_pcm and trim_boundaries during SherpaSpeakerEmbedder.embed(); assert both invoked once in order with sample_rate.
def test_install_and_download_fetches_both_speaker_and_vad_models(self)
    # Patch _download_file and trial-load; assert both MODEL_PATH and VAD_MODEL_PATH requested.
```

- [ ] **Step 2: Run targeted tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.security.test_voice_lock_service -k "resnet34_lm or preprocess_and_trim or fetches_both" -v`  
Expected: FAIL.

- [ ] **Step 3: Refactor and update `core/security/speaker_engine.py`**

Generalize `_download_model` into `_download_file(url, target, min_bytes, label, logger, tell)` (preserving `_download_model` if any test imports it directly). Call `preprocess_pcm` + `trim_boundaries` inside `SherpaSpeakerEmbedder.embed()`. Add `is_vad_ready`, `has_legacy_model`, and VAD download + trial-load inside `install_and_download`.

- [ ] **Step 4: Run `speaker_engine` tests to verify pass**

Run: `.venv/bin/python -m unittest tests.security.test_voice_lock_service -k "resnet34_lm or preprocess_and_trim or fetches_both" -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add core/security/speaker_engine.py tests/security/test_voice_lock_service.py
git commit -m "feat(security): upgrade speaker engine to ResNet34-LM, Silero VAD, and unified embed preprocessing"
```

---

### Task 4: Progressive Multi-Stage `VoiceGate` with Contiguous `_speech_span`

**Files:**
- Modify: `core/security/voice_gate.py`
- Modify: `tests/security/test_voice_gate.py`

**Interfaces:**
- Consumes: `core.security.ports.VadDetector`.
- Produces:
  - `VerifyOutcome(str, Enum)`: `ACCEPT = "accept"`, `DEFER = "defer"`, `REJECT = "reject"`.
  - `GateConfig` (frozen dataclass): `sample_rate: int = 16000`, `preroll_s: float = 0.32`, `onset_s: float = 0.12`, `verify_checkpoints_s: tuple[float, ...] = (0.75, 1.35, 2.00)`, `min_s: float = 0.45`, `end_silence_s: float = 0.35`, `open_silence_s: float = 2.5`, `reject_silence_s: float = 0.45`, `max_buffer_s: float = 4.0`.
  - `Verify` (frozen dataclass): `pcm: np.ndarray`, `speech_s: float = 0.0`, `checkpoint_idx: int = 0`, `final: bool = True`.
  - `VoiceGate.resolve(outcome: VerifyOutcome | bool) -> list[GateEvent]`.
  - `VoiceGate.reset()` clears all buffers, resets checkpoint index, and calls `self._vad.reset()` (if present).

- [ ] **Step 1: Add failing tests in `tests/security/test_voice_gate.py`**

```python
def test_verify_emits_contiguous_speech_span_preserving_short_dips(self)
    # Feed 0.4 s speech + 0.15 s silence dip + 0.45 s speech; assert Verify.pcm length includes the 0.15 s dip intact (not spliced out).
def test_progressive_defer_keeps_buffering_until_accept(self)
    # GateConfig(verify_checkpoints_s=(0.75, 1.35, 2.00)):
    #   ckpt 0 (0.75 s, final=False) -> resolve(VerifyOutcome.DEFER) returns [] and state is VERIFYING
    #   ckpt 1 (1.35 s, final=False) -> Verify.pcm is longer than ckpt 0; resolve(VerifyOutcome.ACCEPT) forwards full buffer from preroll onward.
def test_progressive_defer_on_final_checkpoint_becomes_reject(self)
    # At ckpt 2 (2.00 s, final=True), resolve(VerifyOutcome.DEFER) emits [Rejected()] and enters REJECTED.
def test_hard_reject_at_first_checkpoint_drops_immediately(self)
def test_end_silence_and_ptt_release_emit_final_verify(self)
def test_reset_calls_vad_reset(self)
```

- [ ] **Step 2: Run test to verify new tests fail**

Run: `.venv/bin/python -m unittest tests.security.test_voice_gate -v`  
Expected: FAIL (`VerifyOutcome` / `GateConfig` missing).

- [ ] **Step 3: Implement `VerifyOutcome`, `GateConfig`, contiguous `_speech_span`, and progressive resolution in `core/security/voice_gate.py`**

Preserve existing `VoiceGate(vad=..., sample_rate=..., verify_s=...)` constructor kwargs: when `config is None`, construct `GateConfig` from kwargs (setting `verify_checkpoints_s=(float(verify_s),)` if `verify_s` is passed). Cap `_speech_span` and `_buffer` at `max_buffer_s`. Keep helper methods focused (`< 45` lines each).

- [ ] **Step 4: Run test to verify all old and new `test_voice_gate` tests pass**

Run: `.venv/bin/python -m unittest tests.security.test_voice_gate -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add core/security/voice_gate.py tests/security/test_voice_gate.py
git commit -m "feat(security): progressive multi-stage VoiceGate with contiguous speech span"
```

---

### Task 5: `VoiceThresholdPolicy`, `SpeakerLease`, and `voice_lock_debug` Config Flag

**Files:**
- Modify: `core/security/sensitivity.py`
- Create: `core/security/speaker_lease.py`
- Modify: `memory/config_manager.py`
- Create: `tests/security/test_speaker_lease.py`

**Interfaces:**
- Consumes: `core.security.identity.IdentityMatch`, `core.security.identity.ANONYMOUS_GUEST`, `core.security.person_store.Role`.
- Produces:
  - `sensitivity.VoiceThresholdPolicy` (frozen dataclass): `accept: float`, `hard_reject: float`, `wake: float`, `lease_short: float`.
  - `sensitivity.VOICE_POLICIES: dict[Sensitivity, VoiceThresholdPolicy]` with exact spec values (`STANDARD`, `BALANCED`, `STRICT`).
  - `sensitivity.VOICE_THRESHOLDS: dict[Sensitivity, float]` derived from `VOICE_POLICIES`.
  - `speaker_lease.SpeakerLease(lease_s: float = 15.0, short_utterance_s: float = 0.85, multi_speaker_margin: float = 0.05)`:
    - `grant(match: IdentityMatch, *, now: float, second_best_score: float | None = None) -> bool`
    - `active_speaker(now: float) -> IdentityMatch | None`
    - `allows_short_match(match: IdentityMatch, *, speech_s: float, threshold: float, now: float, viewer: IdentityMatch | None = None) -> bool`
    - `revoke() -> None`
  - `config_manager.get_voice_lock_debug() -> bool` (default `False`), `config_manager.save_voice_lock_debug(enabled: bool) -> None`.

- [ ] **Step 1: Write failing tests in `tests/security/test_speaker_lease.py`**

```python
def test_voice_policies_match_spec_and_drive_voice_thresholds(self)
def test_lease_grants_and_allows_short_same_speaker_until_expiry(self)
def test_lease_rejects_grant_when_multi_speaker_margin_too_small(self)
def test_lease_rejects_different_speaker_and_revokes_on_stranger_face(self)
    # Owner holds lease; guest match fails allows_short_match; viewer=ANONYMOUS_GUEST fails and revokes lease.
def test_lease_rejects_long_utterance_shortcut(self)
    # speech_s >= 0.85 returns False.
def test_config_manager_voice_lock_debug_flag(self)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m unittest tests.security.test_speaker_lease -v`  
Expected: FAIL.

- [ ] **Step 3: Update `core/security/sensitivity.py`, create `core/security/speaker_lease.py`, and add debug flag helpers in `memory/config_manager.py`**

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/python -m unittest tests.security.test_speaker_lease tests.security.test_vectors -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add core/security/sensitivity.py core/security/speaker_lease.py memory/config_manager.py tests/security/test_speaker_lease.py
git commit -m "feat(security): add VoiceThresholdPolicy, role-safe SpeakerLease, and debug telemetry flag"
```

---

### Task 6: Extract `voice_enrollment.py` (5-Step Bilingual) & Slim Down `VoiceLockService`

**Files:**
- Create: `core/security/voice_enrollment.py`
- Modify: `core/security/voice_lock_service.py`
- Create: `tests/security/test_voice_enrollment.py`
- Modify: `tests/security/test_voice_lock_service.py`

**Interfaces:**
- Consumes: `audio_prep.measure_clip_quality`, `vad.create_vad`, `sensitivity.VOICE_POLICIES`, `speaker_lease.SpeakerLease`, `voice_gate.GateConfig`, `voice_gate.VerifyOutcome`, `speaker_engine.has_legacy_model`, `speaker_engine.is_vad_ready`, `config_manager.get_voice_lock_debug`.
- Produces:
  - `voice_enrollment.EnrollmentStepSpec` (frozen dataclass): `prompt: str`, `target_speech_s: float`, `min_consistency: float`, `optional_bilingual: bool = False`.
  - `voice_enrollment.ENROLL_STEPS: tuple[EnrollmentStepSpec, ...]` (5 exact spec prompts; step 4 `target_speech_s=1.5`; step 5 `min_consistency=0.42`, `optional_bilingual=True`; steps 2–4 `min_consistency=0.55`).
  - `voice_enrollment.ENROLL_PROMPTS: tuple[str, ...]` (re-exported in `voice_lock_service.py`).
  - `voice_enrollment.EnrollmentSession` (re-exported in `voice_lock_service.py`; contiguous speech capture via `vad_factory`, per-step quality + running-centroid consistency checks without wiping prior samples).
  - `voice_lock_service.VerificationTelemetry` (frozen dataclass).
  - `VoiceLockService`:
    - `reset_gate(*, keep_lease: bool = False) -> None`
    - `verify_wake_clip(pcm: np.ndarray) -> bool`
    - `status()` includes `"vad_ready"`, `"vad_kind"`, `"needs_model_upgrade"`.
    - Progressive `_evaluate_verify(ev: Verify) -> tuple[VerifyOutcome, IdentityMatch | None, float, float, float | None, int]` using `VOICE_POLICIES` and `SpeakerLease`.
    - Dead code `_trim_silence_for_embed` removed.

- [ ] **Step 1: Write failing tests in `tests/security/test_voice_enrollment.py` and update `tests/security/test_voice_lock_service.py`**

In `test_voice_enrollment.py`:
```python
def test_enroll_steps_has_five_prompts_with_short_and_bilingual_specs(self)
def test_capture_step_rejects_poor_quality_without_losing_prior_steps(self)
def test_capture_step_enforces_055_english_and_042_bilingual_consistency(self)
    # Step 2 rejects cosine 0.45 while preserving step 1; step 5 accepts cosine 0.45 (Arabic shift) and rejects cosine 0.25 (imposter).
def test_finish_requires_all_five_samples(self)
```
In `test_voice_lock_service.py`:
```python
def test_progressive_defer_then_accept_forwards_full_utterance(self)
def test_lease_rejects_different_speaker_and_revokes_on_stranger_face(self)
def test_reset_gate_keep_lease_preserves_short_backchannel_but_sleep_revokes(self)
def test_verify_wake_clip_uses_wake_threshold(self)
def test_legacy_model_upgrade_status_and_debug_telemetry(self)
```
Also update existing 3-step enrollment assertions in `test_voice_lock_service.py` to use 5 steps.

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m unittest tests.security.test_voice_enrollment tests.security.test_voice_lock_service -v`  
Expected: FAIL.

- [ ] **Step 3: Create `core/security/voice_enrollment.py` and refactor `core/security/voice_lock_service.py`**

Extract `EnrollmentSession` and step specs into `core/security/voice_enrollment.py` with contiguous speech capture, `measure_clip_quality`, and live per-step consistency checks. Remove `_trim_silence_for_embed` from `voice_lock_service.py`. Wire `create_vad`, `GateConfig`, `VerifyOutcome`, `VOICE_POLICIES`, `SpeakerLease`, `verify_wake_clip`, `reset_gate(keep_lease=...)`, `VerificationTelemetry`, and `status()` upgrade/VAD fields in `VoiceLockService`. Re-export `ENROLL_PROMPTS` and `EnrollmentSession` from `voice_lock_service.py`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/python -m unittest tests.security.test_voice_enrollment tests.security.test_voice_lock_service tests.security.test_voice_gate -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add core/security/voice_enrollment.py core/security/voice_lock_service.py tests/security/test_voice_enrollment.py tests/security/test_voice_lock_service.py
git commit -m "refactor(security): extract 5-step bilingual voice_enrollment and wire progressive VoiceLockService"
```

---

### Task 7: `main.py` Speaking Reset, 3-Block Echo-Tail Exit, and Blast-Radius Containment

**Files:**
- Modify: `main.py`
- Modify: `tests/security/test_main_wiring.py`

**Interfaces:**
- Consumes: `VoiceLockService.reset_gate(keep_lease=...)`, `VoiceLockService.verify_wake_clip(pcm)`, `VOICE_POLICIES`, `get_voice_lock_sensitivity()`.
- Produces:
  - `set_speaking(True)` resets gate with `keep_lease=True` and clears `_tail_user_blocks`.
  - `_ensure_wake_detector` passes `verify_wake_clip`.
  - `_listen_audio` requires 3 consecutive `EchoGuard.is_user_speech() == True` blocks before clearing `_tail_until = 0.0`, flushing buffered blocks through `_voice_lock.feed(...)` / `emit`.
  - `_on_voice_rejected(score, threshold)` passes `lock_on_empty=False` for borderline rejects (`score >= hard_reject`), and only passes `lock_on_empty=True` after `>= 2` hard rejects (`score < hard_reject`) within `20.0 s`.

- [ ] **Step 1: Add failing tests in `tests/security/test_main_wiring.py`**

```python
def test_set_speaking_resets_gate_preserving_lease(self)
    # Call JarvisLive.set_speaking(fake_self, True); assert reset_gate called with keep_lease=True.
def test_echo_tail_requires_consecutive_user_blocks(self)
    # Assert _tail_user_blocks logic waits for 3 consecutive is_user_speech==True blocks before clearing _tail_until and resets on False.
def test_on_voice_rejected_contains_borderline_blast_radius(self)
    # Borderline score (0.35, hard_reject=0.26) -> lock_on_empty=False.
    # Single hard reject (0.10) -> lock_on_empty=False.
    # Second hard reject (0.12) within 20 s -> lock_on_empty=True.
def test_wake_detector_uses_verify_wake_clip(self)
```

- [ ] **Step 2: Run test to verify new tests fail**

Run: `.venv/bin/python -m unittest tests.security.test_main_wiring -v`  
Expected: FAIL.

- [ ] **Step 3: Apply surgical edits to `main.py`**

Initialize `self._tail_user_blocks: list = []` and `self._hard_reject_times: list[float] = []` in `JarvisLive.__init__`. Update `set_speaking`, `_ensure_wake_detector`, `_listen_audio` echo-tail block, and `_on_voice_rejected`.

- [ ] **Step 4: Run tests to verify pass**

Run: `.venv/bin/python -m unittest tests.security.test_main_wiring -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add main.py tests/security/test_main_wiring.py
git commit -m "fix(main): reset voice gate on speaking, confirm echo-tail exit, and contain false-reject lockouts"
```

---

### Task 8: `VoiceLockOverlay` Dynamic 5-Step Bilingual UX & Upgrade Banner

**Files:**
- Modify: `gui/voice_lock_overlay.py`
- Modify: `tests/security/test_voice_lock_overlay.py`

**Interfaces:**
- Consumes: `EnrollmentSession.prompts` (5 prompts), `VoiceLockService.status()["needs_model_upgrade"]`.
- Produces: Dynamic `STEP X/N` UI using `ENROLL_PROMPTS` (fallback when no active session) and `STATUS: UPGRADE AVAILABLE` + `UPGRADE & RE-ENROLL (~28 MB)` button when `needs_model_upgrade` is `True` (owner mode only).

- [ ] **Step 1: Add/update failing tests in `tests/security/test_voice_lock_overlay.py`**

```python
def test_legacy_model_upgrade_status_and_overlay_banner(self)
    # status()["needs_model_upgrade"] = True -> status label shows "UPGRADE AVAILABLE", install button visible with "UPGRADE & RE-ENROLL (~28 MB)".
def test_overlay_renders_dynamic_five_step_enrollment(self)
    # FakeEnrollmentSession with 5 prompts -> STEP 1/5 .. STEP 5/5 -> finish() called after 5th capture_step().
```

- [ ] **Step 2: Run offscreen Qt tests to verify failure**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest tests.security.test_voice_lock_overlay -v`  
Expected: FAIL.

- [ ] **Step 3: Update `gui/voice_lock_overlay.py`**

Import `ENROLL_PROMPTS` from `core.security.voice_enrollment` for the default `PROMPTS` class attribute; replace hardcoded `3` with `len(prompts)` helper `_prompts(self)`. In `_refresh_ui()`, handle `needs_upgrade = bool(st.get("needs_model_upgrade"))` cleanly (show install button with `"UPGRADE & RE-ENROLL (~28 MB)"`, status `"STATUS: UPGRADE AVAILABLE"` in `C.AMB`).

- [ ] **Step 4: Run offscreen Qt tests to verify pass**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest tests.security.test_voice_lock_overlay -v`  
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add gui/voice_lock_overlay.py tests/security/test_voice_lock_overlay.py
git commit -m "feat(ui): dynamic 5-step bilingual Voice Lock enrollment and model-upgrade banner"
```

---

### Task 9: Full Regression Sweep & Documentation Update

**Files:**
- Modify: `AGENTS.md`, `readme.md`

- [ ] **Step 1: Run the entire test suite**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v`  
Expected: PASS with 0 failures and 0 errors.

- [ ] **Step 2: Verify `git diff` hygiene & module sizes**

Check that `_trim_silence_for_embed` has zero remaining references (`grep -rn "_trim_silence_for_embed" core/ tests/ main.py gui/`) and that `core/security/voice_lock_service.py` is cleanly reduced.

- [ ] **Step 3: Update `AGENTS.md` and `readme.md`**

Briefly document the upgraded Voice Lock architecture (`wespeaker_en_voxceleb_resnet34_LM`, `silero_vad.onnx`, 5-step bilingual enrollment, `SpeakerLease`, `voice_lock_debug`).

- [ ] **Step 4: Commit documentation**

```bash
git add AGENTS.md readme.md
git commit -m "docs: document Voice Lock ResNet34-LM, Silero VAD, and bilingual enrollment"
```

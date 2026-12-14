# Owner Security Design: Face Lock + Voice Verification

**Date:** 2026-12-14
**Status:** Ready for user approval
**Scope:** Two-part project — Part 1: Face Lock plugin with auto-lock when away; Part 2: Local speaker Voice Verification gating the microphone.

---

## 1. Intent & Why

The owner wants to prevent anyone other than themselves from talking to JARVIS or asking JARVIS to perform actions on their Mac.

Two distinct real-world threats must both be closed:
1. **Unattended Mac access:** Someone walks up to the Mac while the owner is away and talks to JARVIS, types in the HUD window, clicks controls, or triggers commands via the web dashboard.
2. **Shared-room voice access:** While the owner is unlocked at or near the Mac, another person in the same room speaks to JARVIS and gets it to respond or execute tools.

---

## 2. Approaches Considered

### Approach 1: Face Lock Only
Build `plugins/face_lock.py` on top of the existing lock screen (`core/inputlock.py`, `gui/lock_screen.py`), `core/cameras.py`, and the YuNet + SFace models already in `models/face/` (zero new packages).
- **Trade-off:** Blocks unattended Mac access (mic, UI, routines, dashboard), but once unlocked, anyone else speaking in the room can still talk to JARVIS.

### Approach 2: Voice Verification Only
Enroll an owner voiceprint using a local speaker-embedding model (`sherpa-onnx` + WeSpeaker ONNX) and gate `_listen_audio` in `main.py` before audio reaches Gemini or local STT.
- **Trade-off:** Blocks other people's voices in the room, but does not lock the HUD text box, buttons, routines, or web dashboard if someone sits at an unlocked Mac.

### Approach 3: Face Lock + Voice Verification Together *(Selected)*
Layer both protections:
- **Part 1 (Face Lock)** locks the Mac's JARVIS input (mic, wake word, window, proactive routines, and dashboard commands/audio) at startup, on demand, and automatically when the owner steps away, unlocking when the camera recognizes the owner (or via the existing `UNLOCK PIN`).
- **Part 2 (Voice Verification)** gates the microphone while unlocked so only utterances matching the owner's enrolled voiceprint are forwarded to Gemini / local STT (and can wake JARVIS when Wake Word is enabled).

**Why chosen:** Only Approach 3 closes both threats (physical access while away + third-party speech in the room). Building Part 1 first delivers immediate physical protection using models and UI infrastructure already present in the repository; Part 2 then adds room-level voice isolation on top.

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals
- **Part 1 — Face Lock (`plugins/face_lock.py`):**
  - Enroll the owner's face locally into normalized 128-D SFace embeddings stored in `config/owner_face.json` (no raw photos saved on disk).
  - Lock JARVIS on startup (when enrolled and an `UNLOCK PIN` is set), on manual request, and **automatically when the owner steps away** from the camera.
  - Display live camera feedback and status messages on the existing `LockScreen` (`core/inputlock.py` + `gui/lock_screen.py`) while locked, and release the lock automatically upon recognizing the owner.
  - Ensure no input path bypasses the lock while held (including checking `inputlock.held()` in `_relay_phone_audio` alongside `_process_dashboard_commands`, `_listen_audio`, and `_routine_ready`).
- **Part 2 — Voice Verification (`core/voice_lock.py` + `main.py` + `gui/overlays.py` + `gui/window.py`):**
  - Install `sherpa-onnx` and download a compact speaker-embedding ONNX model (`wespeaker_en_voxceleb_resnet34.onnx`) on demand via a one-click UI action (zero startup or install cost when disabled, matching `core/wake_word.py`).
  - Enroll the owner's voice locally from 3 short spoken prompts (~3.5 seconds each) stored as normalized embedding vectors in `config/owner_voice.json` (no raw audio saved on disk).
  - Gate microphone audio in `_listen_audio` (`main.py`) so non-owner speech (and too-short unverified clips under 0.5 s) is dropped locally before reaching Gemini Live or any local STT engine.
  - When Wake Word ("Hey Jarvis") is also enabled, verify the speaker on the wake-word audio buffer so another person saying "Hey Jarvis" cannot wake JARVIS, and seamlessly hand off an open gate when the owner does wake it.

### Non-Goals
- Replacing macOS system authentication (Touch ID / FileVault / OS screen lock); this guards JARVIS only.
- Defending against a local attacker who has full shell/filesystem access as the same macOS user (consistent with `core/inputlock.py`).
- Supporting multiple authorized users or role-based permissions (single owner profile; re-enrolling replaces the stored profile).
- Hardware-grade anti-spoofing (3D depth / active challenge-response liveness against printed photos or deepfake voice clones).

### Anti-Goals (Failure Modes to Prevent)
- **Owner lockout:** Neither startup lock nor auto-lock may ever engage unless `inputlock.fallback_available()` (an `UNLOCK PIN`) is configured. Unlocking via `UNLOCK PIN` pauses auto-lock until the owner's face is next recognized (or until manually locked), preventing an infinite re-lock loop in bad lighting.
- **Voice bypass of security controls:** Security-weakening or profile-overwriting actions (clearing face/voice profiles, disabling auto-lock or Voice Lock, re-enrolling) must never be executable via LLM voice tool calls.
- **Breaking JARVIS's own camera vision (`screen_process` / `start_camera_stream`):** Auto-lock monitoring must yield the camera immediately whenever JARVIS's webcam vision tool or HUD camera stream is active.
- **Audio or UI thread stalls:** No face detection, camera I/O, or speaker-embedding inference may ever run on the real-time `sounddevice` callback thread or the Qt main thread (`AGENTS.md`).
- **Committing biometric data to git:** `config/owner_face.json`, `config/owner_voice.json`, and `models/voice/` must be added to `.gitignore`.

---

## 4. Detailed Design

### Part 1: Face Lock (`plugins/face_lock.py`)

#### Models & Recognition Pipeline
- Uses the two ONNX models already shipped in `models/face/` via `core.paths.resource("models", "face", ...)`:
  - Detection: `face_detection_yunet_2023mar.onnx` (`cv2.FaceDetectorYN.create`)
  - Recognition: `face_recognition_sface_2021dec_int8.onnx` (`cv2.FaceRecognizerSF.create`)
- Matching uses cosine similarity (`FaceRecognizerSF.match(..., cv2.FaceRecognizerSF_FR_COSINE)`).
- **Similarity threshold presets (designer call):** Configurable via `PLUGIN_SETTINGS`:
  - `Standard` (`0.38`)
  - `Balanced` (`0.42`, default — tighter than SFace's `0.363` baseline for owner-only precision while reliable indoors)
  - `Strict` (`0.48`)
- To avoid single-frame false positives, unlocking requires **2 consecutive matching frames** within ~1.5 s.

#### Enrollment & Profile Management (UI-Only)
- Triggered **only from the UI** via `PLUGIN_SETTINGS` (`⚙ PLUGIN SETTINGS` → `"ENROLL / RE-ENROLL FACE"` action button; `"CLEAR FACE PROFILE"` action/toggle is also UI-only). Not exposed to voice/LLM tool calls so nobody can overwrite or erase the owner's profile by voice.
- Opens the camera (`core.cameras.Camera(cameras.chosen())`) on a background thread and takes a temporary non-fallback hold (`inputlock.hold("face_lock_enroll", ..., fallback=False)`) so the owner sees live camera framing and step guidance on the lock overlay (`"Look at the camera — sample 1/5"`, `"Turn slightly left — 2/5"`, etc.), ending cleanly after 5 samples or a 30 s timeout.
- Captures **5 distinct embeddings** spaced ~0.6 s apart (rejecting frames with 0 faces, >1 face, or low detection confidence).
- Stores L2-normalized embedding vectors + metadata (model name, timestamp) in `config/owner_face.json` (`0o600` permissions). Raw images are discarded immediately.

#### Locking, Unlocking & Auto-Lock When Away
- **Startup lock:** When `plugins/face_lock.py` loads at startup, if `config/owner_face.json` exists AND `lock_on_startup` is enabled (default `True`):
  - Checks `inputlock.fallback_available()`.
  - If **no PIN is set**, does **not** lock; waits for `inputlock.interface()` and writes one notice to the activity log: `"Face Lock did not lock at startup — set an UNLOCK PIN in Setup first."`
  - If a **PIN is set**, calls `inputlock.hold("face_lock", ...)` immediately and starts the locked camera scan loop on a daemon thread.
- **Locked scan loop:**
  - Streams live JPEG frames to `inputlock.frame("face_lock", jpeg)` at ~8–10 FPS and updates status text (`"Scanning for owner..."`, `"Face not recognized"`, `"Welcome back"`).
  - Releases `inputlock.release("face_lock")` once 2 consecutive owner frames match, then transitions cleanly into the unlocked watcher state.
  - Detects external unlock via `UNLOCK PIN` (`not inputlock.holds("face_lock")` when Face Lock did not self-release): exits the scan loop immediately and **pauses auto-lock** until the owner's face is next recognized (or until manually locked again) so bad lighting or a covered camera never triggers an infinite re-lock loop. *(Designer call.)*
- **Auto-lock when away (user-selected behavior):**
  - Enabled by default once enrolled (`auto_lock_enabled = True`, configurable in `PLUGIN_SETTINGS`).
  - Default away timeout: **60 seconds** (`away_timeout`, configurable in `PLUGIN_SETTINGS`: `"30"`, `"60"`, `"120"`, `"300"` seconds).
  - **Steady low-FPS presence watch (~2 FPS) with automatic yield to vision (designer call):**
    - Keeps a single camera handle open at ~2 FPS (~0.5 s sleep between frames) to avoid macOS AVFoundation open/close warm-up latency and webcam LED blinking.
    - Coordinates through a lightweight reservation/yield mechanism in `core/cameras.py` (`reserve_camera()` context manager + `yield_requested()`): whenever `actions/screen_processor.py` or `gui/window.py`'s HUD camera stream needs the webcam, Face Lock immediately releases its `VideoCapture`, resets its away timer, and waits until the reservation ends before resuming.
  - **Watcher state rules:**
    1. **Owner recognized:** Resets `last_seen_owner = now`, clears `stranger_since`, and (if auto-lock was paused after a PIN unlock) re-arms auto-lock.
    2. **Unrecognized face alone (no owner in frame):** Starts/advances a continuous **`stranger_since` dwell timer** (tolerant of brief 1–2 frame detection misses within 1.5 s). Once an unrecognized face persists continuously for **10 seconds** (`now - stranger_since >= 10.0`) with `inputlock.fallback_available()`, engages Face Lock immediately rather than waiting the full 60 s. *(Designer call.)*
    3. **Empty frame (no face detected):** Clears `stranger_since` (after >1.5 s without a stranger). Once `now - last_seen_owner >= away_timeout` (default 60 s) with `inputlock.fallback_available()`, engages Face Lock.
    4. **Camera unavailable / occluded / clamshell mode (user decision — fail-open):** When `Camera.read()` returns `None` (no usable live picture), **pause the away and stranger timers** and log one rate-limited notice (`"SYS: Face Lock — camera unavailable, auto-lock paused."`) rather than locking the owner out. Timers resume cleanly when live frames return.
- **Phone audio consistency (`main.py`) (designer call):**
  - Add `if inputlock.held(): continue` to `_relay_phone_audio` (`main.py`), matching `_process_dashboard_commands` so no dashboard audio can bypass Face Lock while locked.
- **Plugin Tool Interface (`PLUGIN`) (designer call — security boundary):**
  - Tool name: `face_lock`
  - Allowed voice/LLM actions: **only non-weakening actions** — `"lock"`, `"status"`, and `"enable_auto_lock"`.
  - `"enroll"`, `"clear"`, and `"disable_auto_lock"` are **UI-only** (`PLUGIN_SETTINGS`), never exposed to the LLM tool schema.
  - `run()` returns short spoken strings immediately and never blocks.
- **Plugin Settings (`PLUGIN_SETTINGS`):**
  - Rendered automatically in `⚙ PLUGIN SETTINGS`:
    - `lock_on_startup` (toggle, default `True`)
    - `auto_lock_enabled` (toggle, default `True`)
    - `away_timeout` (choice: `"30"`, `"60"`, `"120"`, `"300"` seconds, default `"60"`)
    - `sensitivity` (choice: `"Standard"`, `"Balanced"`, `"Strict"`, default `"Balanced"`)
    - `clear_profile` (toggle/reset option or secondary button handled cleanly on Save / Action — builder may either include a `"CLEAR FACE PROFILE"` action or a `"Clear saved face on save"` toggle, resetting to `False` after clearing)
    - Action button: `"ENROLL / RE-ENROLL FACE"` (starts the enrollment scan flow).

---

### Part 2: Local Voice Verification (`core/voice_lock.py` + `main.py` + `gui/`)

#### Model & Dependency Pattern (Zero-Cost Optional)
- Mirrors [`core/wake_word.py`](file:///Users/mac/Documents/Mark-LVIII/core/wake_word.py):
  - `sherpa-onnx` is **never** imported at startup unless Voice Lock is enabled.
  - Model: `wespeaker_en_voxceleb_resnet34.onnx` (~25 MB, downloaded from the official `k2-fsa/sherpa-onnx` GitHub release `speaker-recongition-models` into `models/voice/wespeaker_en_voxceleb_resnet34.onnx`, verified before marking ready).
  - Helpers: `is_installed()`, `is_ready()`, `is_enrolled()`, `install_and_download(logger, notify)`, `clear_profile()`.
- Config settings stored via `memory/config_manager.py`:
  - `voice_lock_enabled: bool` (default `False` until installed & enrolled)
  - `voice_lock_sensitivity: str` (`"standard"` → `0.48`, `"balanced"` → `0.55` default, `"strict"` → `0.62`).
- Voiceprint stored in `config/owner_voice.json` (`0o600` permissions):
  - Stores the 3 individual L2-normalized enrollment embeddings plus their L2-normalized centroid, model ID, and timestamp.
  - Matching score: `max(cosine(emb, centroid), max(cosine(emb, sample_i)))`.
- **Security boundary (designer call):** Voice Lock exposes **no LLM/voice tool**. All controls (install, enroll/re-enroll, toggle ON/OFF, sensitivity, clear voiceprint) are **UI-only** inside the Voice Lock overlay.

#### Real-Time Microphone Gate (`main.py` `_listen_audio`)
- Placed inside `_listen_audio` **after** `inputlock.held()`, `jarvis_speaking`, `EchoGuard`, and `push_to_talk`, and **before** `self.out_queue.put_nowait(...)`.
- Because both Gemini Live and local providers read from `self.out_queue`, gating here automatically protects **every** speech engine.
- **State machine (`VoiceGate` in `core/voice_lock.py`):**
  - All ONNX inference runs on a dedicated daemon worker thread (`VoiceLockThread`); the `sounddevice` callback only pushes copied int16 frames onto a bounded `queue.Queue` (non-blocking, never stalls audio).
  - States:
    1. `IDLE`: Maintains a ~320 ms pre-roll ring buffer. Monitors frame RMS against an adaptive noise floor + minimum speech floor. When sustained speech starts (~160 ms above threshold) → transitions to `VERIFYING`.
    2. `VERIFYING`: Accumulates pre-roll + speech frames.
       - Once **1.0 s of active speech** is collected — OR once speech ends (>400 ms silence) with **at least 0.5 s of active speech** — computes the speaker embedding on `VoiceLockThread` and scores against `config/owner_voice.json`:
         - **Owner verified (`score >= threshold`):** Flushes all buffered PCM frames in order to `out_queue` and transitions to `VERIFIED_OPEN`.
         - **Rejected (`score < threshold`):** Discards the buffered frames completely, transitions to `REJECTED` until ~0.8 s of silence returns state to `IDLE`, and emits a rate-limited log notice (`SYS: Voice not recognized — ignored.`, at most once every 5 s).
       - **Strict short-clip rule (user decision):** If speech ends with **less than 0.5 s** of active speech, **discard it silently** (fail-closed) and return to `IDLE` without forwarding anything to Gemini or local STT. This ensures a stranger cannot shout `"Yes"` or `"Stop"` to approve or interrupt an action.
    3. `VERIFIED_OPEN`: Streams incoming PCM frames straight to `out_queue` with zero extra latency while the owner keeps speaking. Once silence lasts **1.2 seconds**, returns to `IDLE` so the next speaker/utterance is verified fresh.
  - **Interaction with Wake Word (`openwakeword`) (designer call):**
    - `WakeWordDetector` keeps a rolling 1.5 s audio ring buffer. When both Wake Word and Voice Lock are enabled and `"Hey Jarvis"` fires, `VoiceLock` verifies that 1.5 s clip before calling `self.wake(reason="wake word")`.
    - If **rejected**, JARVIS stays asleep and logs a rate-limited notice.
    - If **verified**, JARVIS wakes AND immediately transitions `VoiceGate` into `VERIFIED_OPEN` (with a fresh silence timer), so a follow-on command like `"Hey Jarvis, stop"` or `"Hey Jarvis, what time is it?"` streams immediately with zero extra delay.
  - **Interaction with Push-to-Talk:**
    - While PTT is held, speech still passes through `VoiceGate`. Releasing PTT while in `VERIFYING` triggers verification if >= 0.5 s of active speech was captured (flushing to `out_queue` + local engine flush if matched), or drops silently if < 0.5 s or rejected.
  - **Enrollment pause:** While voice enrollment is recording, `_enrolling_voice = True` diverts mic frames strictly to the enrollment recorder so JARVIS never hears or answers the enrollment prompts.

#### Voice Lock UI (`gui/window.py`, `gui/overlays.py`, `ui.py`)
- **Drawer placement (designer call):** A `🎙  VOICE LOCK` button lives in the **CONTROLS** drawer (`_build_controls_drawer` in `gui/window.py`), right beside `🎙 WAKE WORD` and `PUSH TO TALK`, showing current status (`OFF` / `ON` / `NOT SET UP`).
- **Dedicated Modal Overlay (`VoiceLockOverlay` in `gui/overlays.py`) (designer call):**
  - Matches existing modal overlays (`CustomizeOverlay`, `AudioDevicesOverlay`) using `gui/theme.py` `C` colors and `gui/style.py` fonts, wired via `pyqtSignal`s on `MainWindow` / thin methods on `JarvisUI` (`ui.py`).
  - Contains:
    1. **Setup / Model Status:** If `sherpa-onnx` or the ONNX model is missing, shows an `INSTALL & DOWNLOAD (~25 MB)` button (runs `install_and_download()` in a background worker thread with live progress text).
    2. **Voice Lock Toggle (`ON / OFF`):** Enabled only once a voiceprint is enrolled.
    3. **Sensitivity Selector:** `Standard` / `Balanced` / `Strict` (persisted via `config_manager.py` and applied live to `VoiceGate`).
    4. **Enrollment Panel (`ENROLL / RE-ENROLL VOICE`):** Runs a 3-step guided recording flow (~3.5 s active speech per step) with a **live RMS level meter bar**, prompt text for each step, and **Retry / Cancel** buttons. Checks internal consistency across the 3 samples before saving `config/owner_voice.json`.
    5. **Clear Voiceprint Button:** Deletes `config/owner_voice.json` and turns Voice Lock off.

---

## 5. Constraints & Files Touched

- **Threading (`AGENTS.md`):** No Qt widgets touched from worker threads; all UI updates go through `core/inputlock.py` or `pyqtSignal` on `MainWindow` / thin methods on `JarvisUI` (`ui.py`).
- **Config (`AGENTS.md`):** `config/api_keys.json` updated only through `memory/config_manager.py`; biometric embeddings kept in separate gitignored files (`config/owner_face.json`, `config/owner_voice.json`).
- **Expected files:**
  - `.gitignore` — ignore `config/owner_face.json`, `config/owner_voice.json`, and `models/voice/`
  - `core/cameras.py` — lightweight camera-reservation / yield API (`reserve_camera`, `yield_requested`) so Face Lock's auto-lock monitor yields cleanly to `screen_process` and HUD camera stream
  - `actions/screen_processor.py` & `gui/window.py` — wrap webcam captures/streams with `cameras.reserve_camera()`
  - `plugins/face_lock.py` — Part 1: Face Lock plugin (enrollment, startup lock, locked scan loop, auto-lock when away, `PLUGIN_SETTINGS`)
  - `core/voice_lock.py` — Part 2: `sherpa-onnx` install/download, voiceprint enrollment & storage, `VoiceGate` worker & wake-word clip verification
  - `core/wake_word.py` — rolling 1.5 s int16 ring buffer helper (`recent_audio()`) for wake-word speaker verification
  - `memory/config_manager.py` — `get/save_voice_lock_enabled`, `get/save_voice_lock_sensitivity`
  - `main.py` — check `inputlock.held()` in `_relay_phone_audio`, wire `VoiceGate` + enrollment tap into `_listen_audio` and `_on_wake_detected`, expose UI callbacks
  - `gui/overlays.py`, `gui/window.py`, `ui.py` — CONTROLS drawer `VOICE LOCK` button + `VoiceLockOverlay` modal with live RMS enrollment bar
  - Tests covering Face Lock matching/auto-lock/PIN-pause/camera-unavailable rules and VoiceGate state machine (including strict `< 0.5 s` drop and wake-word handoff).

---

## 6. Explicit Calls Made (for User Review)

1. **Security boundary on LLM tools:** Voice/LLM can only call `"lock"`, `"status"`, and `"enable_auto_lock"` on `face_lock`; all weakening/overwrite actions (enroll, clear, disable auto-lock, and all Voice Lock controls) are UI-only.
2. **Steady ~2 FPS presence watch (yielding to vision)** for auto-lock on macOS, avoiding webcam LED blinking and AVFoundation warm-up stutter.
3. **10-second continuous dwell timer for an unrecognized face** (vs 60 s default empty-desk away timeout), tolerant of brief 1–2 frame misses.
4. **PIN unlock pauses auto-lock** until your face is next recognized (or you manually lock), preventing infinite re-lock loops in poor lighting.
5. **Block phone audio relay when locked** (`inputlock.held()` in `_relay_phone_audio`), matching `_process_dashboard_commands`.
6. **Wake-Word-to-VoiceGate handoff:** When `"Hey Jarvis"` passes voice verification, `VoiceGate` immediately opens so `"Hey Jarvis, <command>"` streams with zero extra delay.
7. **Dedicated `VoiceLockOverlay` modal** opened from a `🎙 VOICE LOCK` button in the **CONTROLS** drawer (beside Wake Word & Push-to-Talk), with live RMS meter bar, sensitivity picker, enroll/re-enroll, and clear voiceprint.
8. **On-demand `sherpa-onnx` + WeSpeaker ResNet-34 ONNX (~25 MB)** downloaded on first setup, keeping default installs lightweight.

## 7. Left to the Builder

- Exact JPEG quality/resize dimensions for `inputlock.frame` preview frames.
- Exact RMS/energy adaptive noise-floor constants for the VoiceGate speech detector.
- Exact phrasing of the 3 spoken enrollment prompts.
- Unit test file layout and mock implementations for `cv2` / `sherpa_onnx` in automated tests.

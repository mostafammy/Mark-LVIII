# Owner Security (Face Lock + Voice Lock) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Only the owner can talk to or command JARVIS: Face Lock locks all input when the owner is away or unrecognized; Voice Lock drops any speech that is not the owner's voice.

**Architecture:** A new `core/security/` package holds pure, clock-injected domain logic (`PresenceMonitor`, `VoiceGate`, vector math, profile storage) behind small `Protocol` ports (`FaceEngine`, `SpeakerEmbedder`, `LockPort`, `Clock`). Thin adapters bind those ports to real infrastructure (OpenCV YuNet/SFace, sherpa-onnx, `core.inputlock`, `core.cameras`). Two service facades (`FaceLockService`, `VoiceLockService`) own the threads; `plugins/face_lock.py`, `main.py` and the GUI only talk to the facades.

**Tech Stack:** Python 3.11, OpenCV 4.14 (`cv2.FaceDetectorYN`, `cv2.FaceRecognizerSF`), numpy, sounddevice, PyQt6, `sherpa-onnx` (optional, installed on demand), stdlib `unittest` (pytest is **not** installed and must not be added).

**Spec:** [`docs/superpowers/specs/2026-12-14-owner-security-design.md`](../specs/2026-12-14-owner-security-design.md)

---

## Global Constraints

- Follow `AGENTS.md` verbatim: no Qt widget is created or touched outside the Qt thread; plugins never raise and `run()` returns within a few seconds; cross-thread UI goes through a `pyqtSignal` on `MainWindow` + a thin `JarvisUI` method in `ui.py`.
- `config/api_keys.json` is written **only** through `memory/config_manager.py`. Biometric data lives in `config/owner_face.json` and `config/owner_voice.json` (mode `0o600`, atomic write), never in `api_keys.json`.
- No new hard dependency in `requirements.txt`. `sherpa-onnx` is listed only as a commented optional extra (same style as `openwakeword`) and is imported lazily inside functions, never at module import.
- Tests use `unittest` and run with: `.venv/bin/python -m unittest discover -s tests -v`. Every domain test injects a fake clock; no test sleeps, opens a camera, or opens a microphone.
- Face thresholds (cosine): Standard `0.38`, Balanced `0.42` (default), Strict `0.48`. Unlock needs **2 consecutive** matching frames within `1.5 s`.
- Voice thresholds (cosine): standard `0.48`, balanced `0.55` (default), strict `0.62`. Score = `max(cos(emb, centroid), max_i cos(emb, sample_i))`.
- Auto-lock: away timeout default `60 s` (choices `30/60/120/300`); stranger dwell `10 s`; miss tolerance `1.5 s`; presence watch `~2 FPS`.
- VoiceGate: pre-roll `320 ms`; speech onset `160 ms`; verify at `1.0 s` speech, or at end-of-speech (`>400 ms` silence) if speech `>= 0.5 s`; **speech `< 0.5 s` is dropped silently**; open gate closes after `1.2 s` silence; rejected state returns to idle after `0.8 s` silence; "not recognized" notice at most once per `5 s`.
- Startup lock and auto-lock **never** engage unless `inputlock.fallback_available()` is True.
- LLM tool `face_lock` exposes only `lock`, `status`, `enable_auto_lock`. Voice Lock exposes **no** LLM tool.
- `.gitignore` must contain `config/owner_face.json`, `config/owner_voice.json`, `models/voice/` (one rule per line, no trailing comments — see readme fix note).
- `main.py` and `core/gemini.py` already have uncommitted user edits. Always `git add` explicit paths (use `git add -p main.py` to stage only this plan's hunks); never `git add -A` / `git commit -a`.

## Design Principles Applied (where, and why)

| Principle / Pattern | Where | Why |
|---|---|---|
| **SRP** | One responsibility per module in `core/security/` | Each file is testable in isolation and < ~250 lines |
| **DIP / Ports & Adapters** | `ports.py` Protocols; `OpenCvFaceEngine`, `SherpaSpeakerEmbedder`, `InputLockAdapter` | Domain logic never imports cv2/sherpa/Qt; tests use fakes |
| **OCP / Strategy** | `FaceEngine`, `SpeakerEmbedder`, `Sensitivity` presets | Swap models or thresholds without touching state machines |
| **LSP / ISP** | Narrow Protocols (2–7 methods each); fakes are drop-in substitutes | Clients depend only on what they use |
| **State pattern (explicit FSM)** | `PresenceMonitor`, `VoiceGate` | Every transition is a pure function of (state, event, time) — exhaustively unit-tested |
| **Repository** | `ProfileStore` | One audited place for biometric persistence (atomic, `0o600`, schema-versioned) shared by face & voice (DRY) |
| **Facade** | `FaceLockService`, `VoiceLockService` | Plugin, `main.py` and GUI see a handful of methods, not threads and models |
| **Observer** | `cameras.reserve_camera()` / `yield_requested()` | Presence watch yields the webcam to vision without either knowing the other |
| **Command** | `EnrollmentSession` (capture/retry/finish/cancel) | UI drives enrollment as discrete undoable steps |
| **Factory (lazy)** | `engine_factory`, `embedder_factory`, `store_factory` | Heavy models load only when used; zero startup cost |
| **Command/Query separation** | Services expose `status()` queries separately from commands | UI can poll state without side effects |
| **Fail-safe defaults** | PIN guard, strict short-clip drop, camera-unavailable pause, fail-closed missing model | Encodes the spec's anti-goals in code, each with a test |

## Review Focus

1. **Owner lockout when no PIN is set** — startup lock and auto-lock must be no-ops with a single log line; pinned by `test_no_pin_never_locks` (Task 4) and `test_startup_without_pin_does_not_hold` (Task 5).
2. **Camera taken by JARVIS vision mid-watch** — presence watch must release the device and not count the gap as "away"; pinned by `test_reservation_pauses_timers` (Task 4) and `test_reserve_camera_signals_yield` (Task 3).
3. **Corrupt or foreign `owner_face.json` / `owner_voice.json`** (truncated JSON, wrong dim, other model id) — treated as "not enrolled", never a crash or a match; pinned by `test_corrupt_profile_is_not_enrolled` and `test_model_mismatch_is_not_enrolled` (Task 1).
4. **Stranger says a short word ("yes") while the owner is unlocked** — dropped without reaching `out_queue`; pinned by `test_short_utterance_dropped` (Task 6).
5. **Voice Lock enabled but model missing/deleted** — gate must fail **closed** for mic audio with one notice (never silently open); pinned by `test_unready_embedder_fails_closed` (Task 7).

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `core/security/__init__.py` | Create | Package marker (explicit imports only) |
| `core/security/ports.py` | Create | `Clock`, `FaceEngine`, `SpeakerEmbedder`, `LockPort` Protocols + `Face` dataclass + `MonotonicClock` |
| `core/security/vectors.py` | Create | `l2_normalize`, `cosine`, `centroid`, `best_score` |
| `core/security/sensitivity.py` | Create | `Sensitivity` enum + face/voice threshold tables + `parse()` |
| `core/security/profile_store.py` | Create | `BiometricProfile` dataclass, `ProfileStore` repository |
| `core/security/presence.py` | Create | `PresenceMonitor` FSM (pure) |
| `core/security/face_engine.py` | Create | `OpenCvFaceEngine` (YuNet + SFace adapter) |
| `core/security/lock_adapter.py` | Create | `InputLockAdapter(LockPort)` over `core.inputlock` |
| `core/security/face_lock_service.py` | Create | `FaceLockService` facade: enrollment, locked scan, presence watch |
| `core/security/voice_gate.py` | Create | `EnergyVad`, `VoiceGate` FSM (pure) |
| `core/security/speaker_engine.py` | Create | `SherpaSpeakerEmbedder`, `is_installed/is_ready/install_and_download` |
| `core/security/voice_lock_service.py` | Create | `VoiceLockService` facade: worker thread, enrollment, wake verification |
| `core/cameras.py` | Modify (append) | `reserve_camera()`, `camera_reserved()`, `yield_requested()` |
| `actions/screen_processor.py` | Modify `_capture_camera` (~L158) | Wrap capture in `reserve_camera("vision")` |
| `gui/window.py` | Modify `_cam_loop` (~L507), `_build_controls_drawer` (~L1701) | Reserve camera during HUD stream; VOICE LOCK button + overlay opener |
| `gui/voice_lock_overlay.py` | Create | `VoiceLockOverlay` modal (Qt thread only) |
| `ui.py` | Modify (~L204 pattern) | `voice_lock` property forwarding to `MainWindow.voice_lock` |
| `plugins/face_lock.py` | Create | Thin plugin: `PLUGIN`, `PLUGIN_SETTINGS`, `run()` → `FaceLockService` |
| `core/wake_word.py` | Modify | Rolling `1.5 s` buffer + `recent_audio()`; `verify` hook before `on_detect` |
| `memory/config_manager.py` | Modify (after ~L188) | `get/save_voice_lock_enabled`, `get/save_voice_lock_sensitivity` |
| `main.py` | Modify ~L754-775, L785-799, L1306-1325, L1878-1890, L2544 | Wire services into lock, mic, wake, PTT, phone relay |
| `.gitignore`, `requirements.txt` | Modify | Ignore biometric files; document optional `sherpa-onnx` |
| `tests/__init__.py`, `tests/security/__init__.py`, `tests/security/fakes.py` | Create | Test package + shared fakes |
| `tests/security/test_*.py` | Create | One test module per domain module |

---

### Task 1: Security foundation — ports, vectors, sensitivity, profile repository

**Files:**
- Create: `core/security/__init__.py`, `core/security/ports.py`, `core/security/vectors.py`, `core/security/sensitivity.py`, `core/security/profile_store.py`
- Create: `tests/__init__.py`, `tests/security/__init__.py`, `tests/security/fakes.py`, `tests/security/test_vectors.py`, `tests/security/test_profile_store.py`
- Modify: `.gitignore`

**Interfaces:**
- Produces:
  - `ports.Clock(Protocol)`: `now() -> float`; `ports.MonotonicClock` implements it with `time.monotonic`.
  - `ports.Face` (frozen dataclass): `box: tuple[int,int,int,int]`, `score: float`, `raw: Any`.
  - `ports.FaceEngine(Protocol)`: `detect(frame: np.ndarray) -> list[Face]`; `embed(frame: np.ndarray, face: Face) -> np.ndarray` (128-D float32, L2-normalized).
  - `ports.SpeakerEmbedder(Protocol)`: `ready() -> bool`; `embed(pcm: np.ndarray, sample_rate: int) -> np.ndarray | None`.
  - `ports.LockPort(Protocol)`: `hold(title: str, line: str) -> None`, `release() -> None`, `held_by_me() -> bool`, `any_held() -> bool`, `fallback_available() -> bool`, `show(line: str, tone: str) -> None`, `frame(jpeg: bytes) -> None`.
  - `vectors.l2_normalize(v) -> np.ndarray`, `vectors.cosine(a, b) -> float`, `vectors.centroid(vs: list) -> np.ndarray` (normalized mean), `vectors.best_score(emb, samples, centroid) -> float`.
  - `sensitivity.Sensitivity` (`str` Enum: `STANDARD="standard"`, `BALANCED="balanced"`, `STRICT="strict"`), `Sensitivity.parse(value: str|None) -> Sensitivity` (case-insensitive, unknown → `BALANCED`), `FACE_THRESHOLDS = {STANDARD: 0.38, BALANCED: 0.42, STRICT: 0.48}`, `VOICE_THRESHOLDS = {STANDARD: 0.48, BALANCED: 0.55, STRICT: 0.62}`.
  - `profile_store.BiometricProfile` (frozen dataclass): `kind: str`, `model_id: str`, `dim: int`, `samples: tuple[np.ndarray, ...]`, `centroid: np.ndarray`, `created_at: float`, `schema: int = 1`.
  - `profile_store.ProfileStore(path: Path, kind: str, model_id: str, dim: int)`: `load() -> BiometricProfile | None`, `save(samples: list[np.ndarray]) -> BiometricProfile`, `clear() -> bool`, `exists() -> bool`.
- Consumes: nothing.

- [ ] **Step 1: Write the failing tests**

`tests/security/fakes.py`: `FakeClock(now=0.0)` with `now()` / `advance(dt)`; `FakeLock(fallback=True)` implementing `LockPort` and recording `held`, `releases`, `lines`, `frames`.

```python
# tests/security/test_vectors.py
class VectorTests(unittest.TestCase):
    def test_cosine_identical_is_one(self):
        v = l2_normalize(np.array([3.0, 4.0]))
        self.assertAlmostEqual(cosine(v, v), 1.0, places=6)
    def test_cosine_orthogonal_is_zero(self):
        self.assertAlmostEqual(cosine(np.array([1.0, 0]), np.array([0, 1.0])), 0.0, places=6)
    def test_zero_vector_normalizes_without_nan(self):
        self.assertFalse(np.isnan(l2_normalize(np.zeros(4))).any())
    def test_best_score_takes_max_of_centroid_and_samples(self):
        s = [l2_normalize(np.array([1.0, 0])), l2_normalize(np.array([0, 1.0]))]
        self.assertAlmostEqual(best_score(s[0], s, centroid(s)), 1.0, places=6)
    def test_sensitivity_parse_unknown_defaults_balanced(self):
        self.assertIs(Sensitivity.parse("weird"), Sensitivity.BALANCED)
        self.assertEqual(FACE_THRESHOLDS[Sensitivity.parse("Strict")], 0.48)
        self.assertEqual(VOICE_THRESHOLDS[Sensitivity.BALANCED], 0.55)
```

```python
# tests/security/test_profile_store.py  (tempfile.TemporaryDirectory)
def test_round_trip_normalizes_and_computes_centroid(self)  # save 3 random 128-D → load: samples unit-norm, centroid unit-norm, dim==128
def test_file_mode_is_0600(self)                            # skip on win32; stat mode & 0o777 == 0o600
def test_save_is_atomic_no_tmp_left(self)                   # directory contains only the json after save
def test_corrupt_profile_is_not_enrolled(self)              # "{not json" → load() None, exists() False
def test_model_mismatch_is_not_enrolled(self)               # saved model "a", store "b" → None
def test_wrong_dim_is_not_enrolled(self)                    # dim 64 file vs store 128 → None
def test_save_rejects_empty_samples(self)                   # assertRaises(ValueError)
def test_clear_removes_file(self)                           # clear() True, exists() False, clear() False
```

- [ ] **Step 2: Run tests — expect FAIL (ModuleNotFoundError: core.security)**
Run: `.venv/bin/python -m unittest discover -s tests -v`

- [ ] **Step 3: Implement the five modules**
`ProfileStore.save`: normalize samples, compute centroid, serialize `{"schema":1,"kind","model_id","dim","created_at","samples":[[...]],"centroid":[...]}`; write to `path.with_suffix(".tmp")` via `os.open(..., O_WRONLY|O_CREAT|O_TRUNC, 0o600)`, `fsync`, then `os.replace`. `load` returns `None` (one `print("[Security] ...")`) on any parse/validation failure — never raises. `exists()` == `load() is not None`.
Add to `.gitignore` (own lines): `config/owner_face.json`, `config/owner_voice.json`, `models/voice/`.

- [ ] **Step 4: Run tests — expect PASS**; `git check-ignore config/owner_face.json config/owner_voice.json models/voice/x.onnx` prints all three.

- [ ] **Step 5: Commit**
```bash
git add core/security tests/__init__.py tests/security .gitignore
git commit -m "feat(security): ports, vector math, sensitivity presets, biometric profile store"
```

---

### Task 2: Face engine adapter (YuNet + SFace)

**Files:** Create `core/security/face_engine.py`, `tests/security/test_face_engine.py`

**Interfaces:**
- Consumes: `ports.Face`, `ports.FaceEngine`, `vectors.l2_normalize`.
- Produces: `OpenCvFaceEngine(det_path: Path | None = None, rec_path: Path | None = None, min_score: float = 0.8)` implementing `FaceEngine`; class attrs `MODEL_ID = "sface_2021dec_int8"`, `DIM = 128`. Defaults via `core.paths.resource("models","face","face_detection_yunet_2023mar.onnx")` / `("models","face","face_recognition_sface_2021dec_int8.onnx")`. `__init__` raises `FileNotFoundError` if a model is missing.

- [ ] **Step 1: Failing tests**
```python
def test_blank_frame_has_no_faces(self):
    self.assertEqual(OpenCvFaceEngine().detect(np.zeros((480, 640, 3), np.uint8)), [])
def test_missing_model_raises_file_not_found(self):
    with self.assertRaises(FileNotFoundError):
        OpenCvFaceEngine(det_path=Path("/nonexistent.onnx"))
def test_detect_handles_frame_size_change(self):
    eng = OpenCvFaceEngine()
    eng.detect(np.zeros((240, 320, 3), np.uint8)); eng.detect(np.zeros((720, 1280, 3), np.uint8))
```
- [ ] **Step 2: Run — expect FAIL** (`.venv/bin/python -m unittest tests.security.test_face_engine -v`)
- [ ] **Step 3: Implement** — lazy `import cv2` in `__init__`; `cv2.FaceDetectorYN.create(str(det), "", (320, 320))`, `cv2.FaceRecognizerSF.create(str(rec), "")`. `detect`: `setInputSize((w,h))` when changed; `_, rows = det.detect(frame)`; rows `None` → `[]`; keep `row[-1] >= min_score`; `Face(box=tuple(int(x) for x in row[:4]), score=float(row[-1]), raw=row)`. `embed`: `alignCrop(frame, face.raw)` → `feature()` → flatten float32 → `l2_normalize`.
- [ ] **Step 4: Run — expect PASS**
- [ ] **Step 5: Commit** — `git add core/security/face_engine.py tests/security/test_face_engine.py && git commit -m "feat(security): OpenCV YuNet/SFace face engine adapter"`

---

### Task 3: Camera reservation (Observer) + vision/HUD integration

**Files:** Modify `core/cameras.py` (append), `actions/screen_processor.py` (`_capture_camera` ~L158), `gui/window.py` (`_cam_loop` ~L507-538); Create `tests/security/test_camera_reservation.py`

**Interfaces — Produces (in `core/cameras.py`):**
- `@contextmanager reserve_camera(owner: str) -> Iterator[None]` — re-entrant counter under the module `_lock`; sets module `threading.Event` `_yield_evt` on enter; clears it when count returns to 0 (also on exception).
- `camera_reserved() -> bool`
- `yield_requested() -> threading.Event` (same object every call).

- [ ] **Step 1: Failing tests**
```python
def test_reserve_camera_signals_yield(self):
    self.assertFalse(cameras.camera_reserved())
    with cameras.reserve_camera("vision"):
        self.assertTrue(cameras.camera_reserved()); self.assertTrue(cameras.yield_requested().is_set())
    self.assertFalse(cameras.camera_reserved()); self.assertFalse(cameras.yield_requested().is_set())
def test_nested_reservations_count(self):
    with cameras.reserve_camera("a"):
        with cameras.reserve_camera("b"): pass
        self.assertTrue(cameras.camera_reserved())
def test_reservation_released_on_exception(self):
    with self.assertRaises(RuntimeError):
        with cameras.reserve_camera("x"): raise RuntimeError
    self.assertFalse(cameras.camera_reserved())
```
- [ ] **Step 2: Run — expect FAIL (AttributeError)**
- [ ] **Step 3: Implement + integrate** — `_capture_camera`: wrap open→read→release in `with cameras.reserve_camera("vision"):` (function-local `from core import cameras`), then `time.sleep(0.3)` before `cv2.VideoCapture` so the watcher (polls ≤0.5 s) releases first. `_cam_loop`: wrap body in `with cameras.reserve_camera("hud-stream"):` with the same 0.3 s settle.
- [ ] **Step 4: Run — expect PASS**; `.venv/bin/python -c "import actions.screen_processor, gui.window"` exits 0.
- [ ] **Step 5: Commit** — `git add core/cameras.py actions/screen_processor.py gui/window.py tests/security/test_camera_reservation.py && git commit -m "feat(cameras): reservation API so background watchers yield to vision"`

---

### Task 4: PresenceMonitor — pure auto-lock state machine

**Files:** Create `core/security/presence.py`, `tests/security/test_presence.py`

**Interfaces:**
- Consumes: `ports.Clock`.
- Produces: `Observation` (str Enum: `OWNER`, `STRANGER`, `EMPTY`, `UNAVAILABLE`, `RESERVED`); `Decision` (str Enum: `NONE`, `LOCK`, `NOTIFY_CAMERA_PAUSED`); `PresenceMonitor(clock: Clock, can_lock: Callable[[], bool], away_timeout: float = 60.0, stranger_dwell: float = 10.0, miss_tolerance: float = 1.5)` with `observe(obs) -> Decision`, `pause_until_owner()`, `reset()`, `armed: bool` property, `set_away_timeout(seconds)`.

Rules (exact): `OWNER` → `last_seen=now`, clear stranger, un-pause → `NONE`. `STRANGER` → start `stranger_since` if None (stranger seen again within `miss_tolerance` keeps the same start); if `armed` and `now - stranger_since >= stranger_dwell` and `can_lock()` → `LOCK`. `EMPTY` → clear `stranger_since` only if last stranger frame older than `miss_tolerance`; if `armed` and `now - last_seen >= away_timeout` and `can_lock()` → `LOCK`. `UNAVAILABLE`/`RESERVED` → paused time is excluded: on the next live observation shift `last_seen` and `stranger_since` forward by the paused duration; the first `UNAVAILABLE` after a live frame returns `NOTIFY_CAMERA_PAUSED`, later ones `NONE`; `RESERVED` never notifies. After returning `LOCK`, call `reset()` internally so it is emitted once.

- [ ] **Step 1: Failing tests** (`FakeClock`; `can_lock=lambda: True` unless noted)
```python
def test_empty_desk_locks_at_away_timeout(self)      # EMPTY t=59.9 → NONE; t=60.0 → LOCK
def test_owner_resets_away_timer(self)               # EMPTY t=50, OWNER t=55, EMPTY t=110 → NONE, t=115 → LOCK
def test_stranger_locks_after_10s_dwell(self)        # STRANGER every 0.5s; t=9.5 → NONE; t=10.0 → LOCK
def test_stranger_brief_miss_keeps_dwell(self)       # STRANGER 0..4, EMPTY 4.5 & 5.0, STRANGER 5.5..10 → LOCK at 10.0
def test_stranger_long_miss_restarts_dwell(self)     # STRANGER 0..4, EMPTY 4.5..6.5, STRANGER from 7 → no LOCK before 17
def test_owner_with_stranger_never_locks(self)       # alternating OWNER/STRANGER 120s → never LOCK
def test_no_pin_never_locks(self)                    # can_lock False; EMPTY to 600 + stranger dwell → never LOCK
def test_pin_unlock_pauses_until_owner(self)         # pause_until_owner(); EMPTY to 600 → NONE; OWNER; EMPTY +60 → LOCK
def test_camera_unavailable_pauses_timers(self)      # EMPTY 0..30, UNAVAILABLE 30..300 (first → NOTIFY_CAMERA_PAUSED), EMPTY 300 → NONE, 330 → LOCK
def test_reservation_pauses_timers(self)             # as above with RESERVED, never NOTIFY
def test_lock_emitted_once(self)                     # after LOCK, EMPTY +1s → NONE
def test_set_away_timeout_applies(self)              # set_away_timeout(30); EMPTY t=30 → LOCK
```
- [ ] **Step 2: Run — expect FAIL** (`.venv/bin/python -m unittest tests.security.test_presence -v`)
- [ ] **Step 3: Implement** (no threads, no I/O).
- [ ] **Step 4: Run — expect PASS (12)**
- [ ] **Step 5: Commit** — `git add core/security/presence.py tests/security/test_presence.py && git commit -m "feat(security): PresenceMonitor auto-lock state machine"`

---

### Task 5: FaceLockService facade + lock adapter + `plugins/face_lock.py` + phone-relay guard

**Files:** Create `core/security/lock_adapter.py`, `core/security/face_lock_service.py`, `plugins/face_lock.py`, `tests/security/test_face_lock_service.py`, `tests/security/test_face_lock_plugin.py`; Modify `main.py` `_relay_phone_audio` (~L2544): add `if inputlock.held(): continue` right after `self._phone_active = True`.

**Interfaces:**
- Consumes: `FaceEngine`, `LockPort`, `Clock`, `ProfileStore`, `PresenceMonitor`/`Observation`/`Decision`, `Sensitivity`/`FACE_THRESHOLDS`, `cameras.Camera`, `cameras.chosen`, `cameras.yield_requested`, `cameras.camera_reserved`, `memory.config_manager.get_plugin_config/save_plugin_config`.
- Produces:
  - `InputLockAdapter(owner: str = "face_lock")` implementing `LockPort` over `core.inputlock` (`hold(owner,title,line,fallback=True)`, `release(owner)`, `holds(owner)`, `held()`, `fallback_available()`, `show(owner, line=..., tone=...)`, `frame(owner, jpeg)`).
  - `FaceLockSettings` dataclass: `lock_on_startup=True`, `auto_lock_enabled=True`, `away_timeout=60.0`, `sensitivity=Sensitivity.BALANCED`; `from_plugin_config(d: dict) -> FaceLockSettings` (tolerates `"60"`, `"Balanced"`, bools, missing keys).
  - `FaceLockService(engine_factory, store: ProfileStore, lock: LockPort, clock: Clock, camera_factory, settings: FaceLockSettings, log: Callable[[str], None], enroll_lock: LockPort)`:
    `start()`, `lock_now(reason: str) -> str`, `enroll() -> tuple[bool, str]` (blocking; 5 samples 0.6 s apart; 30 s timeout; rejects 0 or >1 faces; shows progress on `enroll_lock` = `InputLockAdapter("face_lock_enroll")` held with `fallback=False`), `clear_profile() -> bool`, `set_auto_lock(enabled: bool)`, `apply_settings(s)`, `status() -> dict` (`enrolled, locked, auto_lock, armed, camera`), `classify(frame) -> Observation` (0 faces → EMPTY; any face ≥ threshold → OWNER; else STRANGER). Loop bodies exposed as `_scan_step() -> bool` (False = loop should exit) and `_watch_step()` so tests drive single iterations.
  - Store for face: `ProfileStore(paths.config_dir()/"owner_face.json", "face", OpenCvFaceEngine.MODEL_ID, 128)`.
  - `plugins/face_lock.py`: lazy singleton `_service()`; `PLUGIN = {"name":"face_lock","description": <says: locks JARVIS until the owner's face is seen; use for "lock yourself", "face lock status", "turn on auto lock"; cannot enroll, clear or disable — those are only in Plugin Settings>, "parameters":{"type":"OBJECT","properties":{"action":{"type":"STRING","enum":["lock","status","enable_auto_lock"],"description":...}},"required":["action"]}}`. `PLUGIN_SETTINGS = {"namespace":"face_lock","title":"FACE LOCK","fields":[{"key":"lock_on_startup","type":"toggle","label":"Lock on startup","default":True},{"key":"auto_lock_enabled","type":"toggle","label":"Auto-lock when away","default":True},{"key":"away_timeout","type":"choice","label":"Away timeout (seconds)","options":["30","60","120","300"],"default":"60"},{"key":"sensitivity","type":"choice","label":"Sensitivity","options":["Standard","Balanced","Strict"],"default":"Balanced"},{"key":"clear_profile","type":"toggle","label":"Delete saved face (applied on ENROLL click)","default":False}],"action":{"label":"ENROLL / RE-ENROLL FACE","run":_settings_action}}`. `_settings_action(values)`: apply settings; if `clear_profile` → `clear_profile()`, `save_plugin_config("face_lock", {"clear_profile": False})`, return `(True, "Saved face deleted.")`; else `return _service().enroll()`. `run()` never raises; unknown action → `"Face Lock can only lock, report status, or turn auto-lock on by voice. Other changes are in Plugin Settings."`.
  - Import side effect: `threading.Thread(target=_service().start, daemon=True).start()` inside `try/except`, skipped when `os.environ.get("JARVIS_NO_AUTOSTART") == "1"`.
- Thread behavior: **Locked scan** (~8–10 FPS): read → classify → `lock.frame(jpeg)` (resize 480 px wide, JPEG q=70) + lines `"Scanning for owner..."` / `"Face not recognized"` / `"Welcome back"`; exit on 2 consecutive OWNER within 1.5 s (self-release → `monitor.reset()`) or `not lock.held_by_me()` (PIN unlock → `monitor.pause_until_owner()`). **Presence watch** (~2 FPS using `yield_requested().wait(0.5)` as the sleep): reserved → release camera, `observe(RESERVED)`; frame `None` → `observe(UNAVAILABLE)`; else `observe(classify(frame))`. `LOCK` → `lock.hold("FACE LOCK", "Away — locked")`, switch to scan. `NOTIFY_CAMERA_PAUSED` → `log("SYS: Face Lock — camera unavailable, auto-lock paused.")`. Only one thread owns the camera at a time (`threading.Lock`). Startup: enrolled + `lock_on_startup` + no PIN → no hold, log `"SYS: Face Lock did not lock at startup — set an UNLOCK PIN in Setup first."` (after `inputlock.interface(timeout=30)`).

- [ ] **Step 1: Failing tests** (fakes: `FakeEngine`, `FakeCamera` scripted frames/None, `FakeLock`, `FakeClock`)
```python
def test_startup_without_pin_does_not_hold(self)       # fallback False, enrolled → not held, log has "set an UNLOCK PIN"
def test_startup_with_pin_holds(self)
def test_startup_not_enrolled_does_not_hold(self)
def test_two_consecutive_owner_frames_release(self)    # OWNER, OWNER → release once, armed True
def test_single_owner_frame_does_not_release(self)     # OWNER, STRANGER, OWNER(+2s) → still held
def test_pin_release_pauses_auto_lock(self)            # external release → _scan_step False, status()["armed"] False
def test_watch_locks_when_away(self)                   # EMPTY to t=60 → held
def test_watch_camera_none_pauses_and_logs_once(self)  # None x10 → exactly one "camera unavailable" log, no lock
def test_classify_threshold_uses_sensitivity(self)     # cos 0.45: BALANCED → OWNER, STRICT → STRANGER
def test_enroll_saves_five_samples(self)
def test_enroll_rejects_multiple_faces(self)           # (False, msg), no profile written
def test_settings_from_plugin_config_tolerates_strings(self)
```
```python
# test_face_lock_plugin.py  (os.environ["JARVIS_NO_AUTOSTART"]="1" before import)
def test_plugin_schema_exposes_only_safe_actions(self):
    self.assertEqual(set(face_lock.PLUGIN["parameters"]["properties"]["action"]["enum"]), {"lock","status","enable_auto_lock"})
def test_run_unknown_action_returns_string_never_raises(self):
    self.assertIsInstance(face_lock.run({"action": "clear"}), str)
def test_run_with_none_player(self):
    self.assertIsInstance(face_lock.run({"action": "status"}, player=None), str)
def test_plugin_validates_with_loader(self):
    rec = plugin_loader._validate(face_lock, "face_lock.py"); self.assertTrue(rec.valid, rec.error)
```
- [ ] **Step 2: Run — expect FAIL**
- [ ] **Step 3: Implement** adapter, service, plugin, phone-relay guard.
- [ ] **Step 4: Run all tests — expect PASS**; then `JARVIS_NO_AUTOSTART=1 .venv/bin/python core/_smoke_harness.py . '{"imports":["core.security.face_lock_service"],"plugins":["face_lock"]}'` → report shows no error for `face_lock`.
- [ ] **Step 5: Commit** — `git add core/security/lock_adapter.py core/security/face_lock_service.py plugins/face_lock.py tests/security/test_face_lock_service.py tests/security/test_face_lock_plugin.py`, then `git add -p main.py` staging **only** the `_relay_phone_audio` hunk (verify with `git diff --cached main.py`). `git commit -m "feat(face-lock): Face Lock plugin with auto-lock when away"`

---

### Task 6: VoiceGate — pure per-utterance verification state machine

**Files:** Create `core/security/voice_gate.py`, `tests/security/test_voice_gate.py`

**Interfaces — Produces:**
- `EnergyVad(sample_rate=16000, floor_init=300.0, ratio=3.0, min_rms=200.0)`: `is_speech(block: np.ndarray) -> bool` (int16 RMS > `max(min_rms, ratio * noise_floor)`; floor = slow EMA over non-speech blocks).
- `GateState` (str Enum): `IDLE`, `VERIFYING`, `PENDING`, `OPEN`, `REJECTED`.
- Events (dataclasses): `Forward(blocks: list[np.ndarray])`, `Verify(pcm: np.ndarray)`, `Rejected()`.
- `VoiceGate(vad, sample_rate=16000, preroll_s=0.32, onset_s=0.16, verify_s=1.0, min_s=0.5, end_silence_s=0.4, open_silence_s=1.2, reject_silence_s=0.8)`: `push(block) -> list[event]` (time from sample counts, no clock); `resolve(accepted: bool) -> list[event]` (True → `Forward(all buffered in order)` + `OPEN`; False → `Rejected()` + `REJECTED`, buffer dropped); `open_now()`; `flush_on_release() -> list[event]` (VERIFYING with speech ≥ `min_s` → `Verify`, else drop → IDLE); `state`; `reset()`. In `PENDING`, blocks are buffered, never forwarded.

- [ ] **Step 1: Failing tests** (`speech(sec)` = loud 440 Hz int16, 512-sample blocks; `silence(sec)` = zeros)
```python
def test_silence_produces_no_events(self)               # 3 s → [] IDLE
def test_speech_onset_enters_verifying(self)            # 0.2 s → VERIFYING
def test_verify_emitted_after_one_second_speech(self)   # one Verify; pcm ≥ 1.0 s
def test_short_utterance_dropped(self)                  # 0.4 s speech + 0.6 s silence → no Verify/Forward, IDLE
def test_half_second_utterance_verified_at_end(self)    # 0.6 s speech + 0.5 s silence → one Verify
def test_accept_forwards_buffer_in_order_then_streams(self)
def test_reject_drops_and_blocks_until_silence(self)    # Rejected; more speech → nothing; 0.8 s silence → IDLE
def test_open_closes_after_1_2s_silence(self)           # 1.1 s → OPEN; +0.2 s → IDLE
def test_pending_buffers_audio_without_forwarding(self)
def test_open_now_handoff(self)                         # open_now(); 0.3 s speech → Forward immediately
def test_ptt_release_short_clip_dropped(self)           # 0.3 s + flush_on_release() → [] IDLE
def test_ptt_release_long_clip_verifies(self)           # 0.7 s + flush_on_release() → [Verify]
```
- [ ] **Step 2: Run — expect FAIL**
- [ ] **Step 3: Implement** (pure; numpy only).
- [ ] **Step 4: Run — expect PASS (12)**
- [ ] **Step 5: Commit** — `git add core/security/voice_gate.py tests/security/test_voice_gate.py && git commit -m "feat(security): VoiceGate per-utterance speaker gate"`

---

### Task 7: Speaker engine + VoiceLockService + config + wake-word hook

**Files:** Create `core/security/speaker_engine.py`, `core/security/voice_lock_service.py`, `tests/security/test_voice_lock_service.py`; Modify `memory/config_manager.py` (after `save_push_to_talk_enabled` ~L189), `core/wake_word.py`, `requirements.txt` (optional-extras comment only).

**Interfaces — Produces:**
- `config_manager`: `get_voice_lock_enabled() -> bool` (default False), `save_voice_lock_enabled(enabled)`, `get_voice_lock_sensitivity() -> str` (default `"balanced"`), `save_voice_lock_sensitivity(value)` — via `_save_flag`, keys `voice_lock_enabled`, `voice_lock_sensitivity`.
- `speaker_engine`: `MODEL_ID = "wespeaker_en_voxceleb_resnet34"`; `MODEL_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/wespeaker_en_voxceleb_resnet34.onnx"`; `MODEL_PATH = paths.data("models","voice","wespeaker_en_voxceleb_resnet34.onnx")`; `is_installed()` (`importlib.util.find_spec("sherpa_onnx")`), `is_ready()` (installed and file ≥ 1 MB), `install_and_download(logger, notify=None) -> tuple[bool, str]` (pip via `paths.pip_install_argv("sherpa-onnx")`, capture output and log tail on failure; stream download with `requests` to `.part` then rename; trial-load; never raises). `SherpaSpeakerEmbedder(model_path=MODEL_PATH, num_threads=2)`: lazy-loads `sherpa_onnx.SpeakerEmbeddingExtractor`; `embed` converts int16→float32 `/32768`, returns L2-normalized vector or `None`; `dim` property.
- `VoiceLockService(embedder_factory, store_factory: Callable[[int], ProfileStore], log, clock, sample_rate=16000)`:
  - `enabled` (config flag AND enrolled AND ready; but see fail-closed), `enrolling: bool`.
  - `feed(block, emit: Callable[[bytes], None])` — called from the sounddevice callback; only copies onto `queue.Queue(maxsize=200)` (drop on Full). Worker thread runs `VoiceGate.push`, runs `Verify` through the embedder (`best_score` vs `VOICE_THRESHOLDS[sensitivity]`), calls `resolve`, calls `emit(b.tobytes())` per forwarded block; logs `"SYS: Voice not recognized — ignored."` at most once per 5 s.
  - Fail-closed: config flag True but embedder unready or profile unloadable → drop every block, log `"SYS: Voice Lock is on but its model is missing — open VOICE LOCK to repair."` at most once per 60 s. (So `main.py` must route through `feed` whenever the **config flag** is on — expose `active: bool` = config flag, and `enabled` = fully working; main uses `active or enrolling`.)
  - `verify_clip(pcm) -> bool`, `open_after_wake()`, `ptt_released()` (both delivered to the worker as queue sentinels).
  - `begin_enrollment() -> EnrollmentSession`: `prompts: tuple[str,str,str]`, `step: int`, `level() -> float` (0..1), `capture_step(timeout_s=8.0) -> tuple[bool,str]` (blocks until 3.5 s of VAD speech), `retry_step()`, `finish() -> tuple[bool,str]` (needs 3 samples; every pairwise cosine ≥ 0.35 else `(False, "Samples were too different — please re-record in a quiet room.")`; on success save profile and enable), `cancel()`. During a session `feed` routes blocks to the session; nothing is emitted.
  - `set_enabled(bool)`, `set_sensitivity(Sensitivity)`, `clear_profile() -> bool` (also disables), `status() -> dict` (`installed, ready, enrolled, enabled, active, sensitivity`).
- `core/wake_word.py`: `WakeWordDetector.__init__(..., verify: Callable[[np.ndarray], bool] | None = None)`; `collections.deque` ring of the last 1.5 s (24000 samples) appended on the detector thread; `recent_audio() -> np.ndarray`; on detection, if `verify` and not `verify(recent_audio())` → log `"Wake word: voice not recognized — staying asleep."` and skip `on_detect`.

- [ ] **Step 1: Failing tests** (`FakeEmbedder` maps tagged PCM to fixed vectors; `emit` collects; tests call a `_drain()` helper that processes the queue synchronously)
```python
def test_owner_speech_is_emitted(self)              # 1.2 s owner → emitted ≥ 1.0 s
def test_stranger_speech_is_never_emitted(self)     # 2 s stranger → []
def test_short_owner_word_dropped(self)             # 0.4 s → []
def test_unready_embedder_fails_closed(self)        # active, ready()=False → [] and one log line
def test_enrollment_session_suppresses_emit(self)   # 3 s during session → []
def test_enrollment_consistency_check(self)         # 3 orthogonal samples → (False, "Samples were too different…")
def test_enrollment_success_saves_profile(self)     # 3 similar → True, store has 3 samples
def test_verify_clip_threshold_by_sensitivity(self) # cos 0.58: BALANCED True, STRICT False
def test_wake_verify_rejects_stranger(self)         # stub model predict {"hey_jarvis":0.9}, verify→False → on_detect not called
def test_config_voice_lock_defaults(self)           # patch load_api_keys → {} : False, "balanced"
```
For the wake test: build `WakeWordDetector` without `start()`, set `_model` stub, `_running=True`, queue one frame + `None`, call `_loop()` directly.
- [ ] **Step 2: Run — expect FAIL**
- [ ] **Step 3: Implement** all of the above; append to `requirements.txt` optional section:
```
# ── Optional: Voice Lock (only your voice is heard) ───────────────────────────
# Installed with one click from CONTROLS → VOICE LOCK, or: pip install sherpa-onnx
```
- [ ] **Step 4: Run all tests — expect PASS**
- [ ] **Step 5: Commit** — `git add core/security/speaker_engine.py core/security/voice_lock_service.py tests/security/test_voice_lock_service.py memory/config_manager.py core/wake_word.py requirements.txt && git commit -m "feat(voice-lock): speaker verification service, config flags, wake-word verification"`

---

### Task 8: Wire Voice Lock into `main.py`

**Files:** Modify `main.py` (`__init__` ~L754-775, `_ensure_wake_detector` ~L785-795, `_on_wake_detected` ~L797-799, `_on_ptt` ~L1306-1325, `_listen_audio.callback` ~L1878-1890); Create `tests/security/test_main_wiring.py` (source/regex checks — importing `main` is too heavy).

Exact changes:
1. `__init__` after the wake-word block: `self._voice_lock = VoiceLockService(embedder_factory=SherpaSpeakerEmbedder, store_factory=lambda dim: ProfileStore(paths.config_dir()/"owner_voice.json", "voice", speaker_engine.MODEL_ID, dim), log=self.ui.write_log, clock=MonotonicClock(), sample_rate=SEND_SAMPLE_RATE)`; `self.ui.voice_lock = self._voice_lock`. No sherpa import at construction.
2. `_ensure_wake_detector`: pass `verify=lambda pcm: (not self._voice_lock.active) or self._voice_lock.verify_clip(pcm)`.
3. `_on_wake_detected`: after `self.wake(...)`, `if self._voice_lock.active: self._voice_lock.open_after_wake()`.
4. `_on_ptt`: when released and `self._voice_lock.active`, call `self._voice_lock.ptt_released()` before the engine flush.
5. `_listen_audio.callback`, inside `if not self.ui.muted and not self._phone_active:` replace direct enqueue with:
```python
emit = lambda b: loop.call_soon_threadsafe(self.out_queue.put_nowait, {"data": b, "mime_type": "audio/pcm"})
if self._voice_lock.active or self._voice_lock.enrolling:
    self._voice_lock.feed(indata, emit)
else:
    emit(indata.tobytes())
```
Keep `set_audio_level` unchanged.

- [ ] **Step 1: Failing tests**
```python
SRC = Path("main.py").read_text(encoding="utf-8")
def test_voice_lock_constructed(self):        self.assertIn("VoiceLockService(", SRC)
def test_mic_routes_through_voice_lock(self): self.assertIn("self._voice_lock.feed(indata, emit)", SRC)
def test_wake_detector_gets_verify(self):     self.assertRegex(SRC, r"WakeWordDetector\((?:.|\n)*?verify=")
def test_phone_relay_respects_lock(self):
    body = SRC.split("async def _relay_phone_audio")[1].split("def _on_phone_connected")[0]
    self.assertIn("inputlock.held()", body)
```
- [ ] **Step 2: Run — expect FAIL (3 of 4)**
- [ ] **Step 3: Apply the five edits**
- [ ] **Step 4: Verify** — full test suite PASS; `.venv/bin/python -m py_compile main.py` exit 0; `grep -rn "^import sherpa_onnx\|^from sherpa_onnx" core/security` → no output.
- [ ] **Step 5: Commit** — `git add -p main.py` (only this task's hunks) + `git add tests/security/test_main_wiring.py`; `git commit -m "feat(voice-lock): gate microphone, wake word and push-to-talk through Voice Lock"`

---

### Task 9: Voice Lock UI — CONTROLS drawer button + `VoiceLockOverlay`

**Files:** Create `gui/voice_lock_overlay.py`, `tests/security/test_voice_lock_overlay.py`; Modify `gui/window.py` (`voice_lock = None` in `MainWindow.__init__`; button after `_ptt_btn` in `_build_controls_drawer` ~L1733; `_open_voice_lock()`, `_refresh_voice_lock_btn()`), `ui.py` (`voice_lock` property/setter, same pattern as `wake_get_state` ~L204-209).

**Interfaces:**
- Consumes: `VoiceLockService.status/set_enabled/set_sensitivity/clear_profile/begin_enrollment`, `EnrollmentSession`, `speaker_engine.install_and_download`.
- Produces: `VoiceLockOverlay(service, parent)` with `PROMPTS` class attr, signals `_progress(str)`, `_step_done(bool, str)`, `_install_done(bool, str)`, `closed()`; 100 ms `QTimer` polls `session.level()` into a `QProgressBar`. Blocking calls run on daemon threads and report back only via signals. Shown with `MainWindow._show_popup(ov, ov._OW, 560)`, `_OW = 460`; colors from `C` (`gui/theme.py`), fonts from `hud_font` (`gui/style.py`).

Overlay sections: status line (`NOT INSTALLED`/`NOT ENROLLED`/`ON`/`OFF`); `INSTALL & DOWNLOAD (~25 MB)` (only when not ready); `VOICE LOCK: ON/OFF` toggle (enabled only if enrolled and ready); Sensitivity combo [`Standard`,`Balanced`,`Strict`]; Enrollment panel (prompt label, meter, `RECORD`, `RETRY`, `CANCEL`, step `n/3`); `CLEAR VOICEPRINT` (first click → `CONFIRM CLEAR`, second click clears); `CLOSE`.
Prompts (exact): `"Jarvis, check my schedule and open my workspace."`, `"Jarvis, what is the weather like this afternoon?"`, `"Jarvis, remind me to call home at seven tonight."`
Drawer label: `"🔐  VOICE LOCK: ON"` (`btn_css("on")`), `"🔐  VOICE LOCK: OFF"` (`btn_css("off")`), `"🔐  VOICE LOCK: SET UP"` (`self._BTN_DIM`). Status read must not import sherpa (drawer build stays fast — see note ~L1689).

- [ ] **Step 1: Failing tests** (`QT_QPA_PLATFORM=offscreen`, single `QApplication`, `FakeVoiceLockService`)
```python
def test_overlay_builds_offscreen(self)          # ready=False → install visible, toggle disabled
def test_toggle_enabled_when_enrolled(self)      # click → set_enabled(True)
def test_sensitivity_change_calls_service(self)  # "Strict" → Sensitivity.STRICT
def test_clear_requires_two_clicks(self)
def test_prompts_match_spec_copy(self)
```
- [ ] **Step 2: Run — expect FAIL** (`QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest tests.security.test_voice_lock_overlay -v`)
- [ ] **Step 3: Implement** overlay, drawer button, `ui.py` property.
- [ ] **Step 4: Verify** — `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v` all PASS; `.venv/bin/python -c "import ui"` exit 0.
- [ ] **Step 5: Commit** — `git add gui/voice_lock_overlay.py gui/window.py ui.py tests/security/test_voice_lock_overlay.py && git commit -m "feat(voice-lock): CONTROLS drawer button and Voice Lock setup overlay"`

---

### Task 10: End-to-end manual verification + docs

**Files:** Modify `readme.md` (short "🔐 Owner Security: Face Lock + Voice Lock" subsection after the Face Lock section ~L150), `AGENTS.md` (one line under Plugins: biometric profiles live in `config/owner_*.json` via `core.security.profile_store`, never in `api_keys.json`).

Run `.venv/bin/python main.py`; record PASS/FAIL per line in the commit body.
- [ ] **Face Lock**
  1. No PIN: Plugin Settings → FACE LOCK → ENROLL → overlay shows camera + "sample n/5" → "Face saved". Restart → not locked; log shows "set an UNLOCK PIN" once.
  2. Set PIN; restart → lock screen; unlocks within ~2 s of looking at camera.
  3. Leave view 60 s → locks; return → unlocks.
  4. Another person alone in view ≥ 10 s → locks.
  5. Cover camera 2 min → no lock; "camera unavailable, auto-lock paused" logged once.
  6. PIN unlock while covered → stays unlocked until your face is seen again.
  7. "Jarvis, look through the camera" while unlocked → vision works, no camera errors.
  8. "Jarvis, clear face lock" → refused; `config/owner_face.json` still exists.
  9. While locked, phone dashboard text and mic → refused.
- [ ] **Voice Lock**
  10. CONTROLS → VOICE LOCK → INSTALL → RECORD 3 prompts → ON.
  11. Owner question → answered, extra delay < ~1 s.
  12. Other person → no answer; "Voice not recognized — ignored." ≤ once/5 s.
  13. Owner says "Stop" alone → ignored; "Jarvis, stop" → works.
  14. Wake Word on: other person "Hey Jarvis" → stays asleep; owner "Hey Jarvis, what time is it?" → wakes and answers in one go.
  15. Delete `models/voice/*.onnx` with Voice Lock ON, restart → mic ignored, one repair notice.
- [ ] `git status --short` shows no `config/owner_*.json` or `models/voice/`.
- [ ] `git add readme.md AGENTS.md && git commit -m "docs: owner security (Face Lock + Voice Lock)"`

---

## Re-plan if

- `cv2.FaceRecognizerSF.alignCrop`/`feature` reject the int8 SFace model in this OpenCV build (Task 2 fails on load).
- sherpa-onnx has no wheel for this Python/macOS arch, or the WeSpeaker URL 404s — choose another embedder before Task 7.
- macOS AVFoundation still refuses vision's `VideoCapture` after the watcher releases (manual check 7 fails) — reservation design needs rethinking.
- VoiceGate adds > ~1.2 s perceived latency for the owner (manual check 11) — needs a design decision, not executor tuning.
- Any change would require writing `config/api_keys.json` directly or touching Qt widgets off the Qt thread.

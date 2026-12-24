# Multi-Person Profiles (Owner + Guest / Trusted Roles) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the Owner authorize JARVIS (by voice or UI) to recognize additional people's faces and voices with `owner`, `trusted`, and `guest` roles, optional expiry, a default-deny tool allowlist for guests, and PIN-protected security UI controls.

**Architecture:** Extend `core/security/` with three pure domain modules — `PersonStore` (multi-person repository with one-time migration from `owner_face.json`/`owner_voice.json`), `IdentityContext` (thread-safe active viewer/speaker/source tracker), and `ToolAccessPolicy` (role-based tool gate). Adapt `FaceLockService` and `VoiceLockService` to accept optional `PersonStore` + `IdentityContext` while staying backward-compatible with single-owner `ProfileStore` callers. Wire `ToolAccessPolicy` at the top of `JarvisLive._execute_tool()`, add the owner-only `plugins/people_access.py` plugin, add `inputlock.verify_pin()`, and add `PeopleOverlay` + PIN-gated security UI controls in `gui/`.

**Tech Stack:** Python 3.11, OpenCV 4.14, numpy, PyQt6, optional `sherpa-onnx`, stdlib `unittest` (no `pytest`).

**Spec:** [`docs/superpowers/specs/2026-12-15-multi-person-profiles-design.md`](../specs/2026-12-15-multi-person-profiles-design.md)

---

## Global Constraints

- Follow `AGENTS.md`: no Qt widget created/touched outside the Qt thread; cross-thread UI uses `pyqtSignal` on `MainWindow` + thin `JarvisUI` methods in `ui.py`; plugins never raise and `run()` returns within a few seconds; `config/api_keys.json` written only via `memory/config_manager.py`.
- Biometric profiles live in `config/security_profiles.json` (atomic `.tmp` + `0o600` + `fsync` + `os.replace`, gitignored in `.gitignore`), never in `config/api_keys.json`. Legacy `config/owner_face.json` / `config/owner_voice.json` are read once for migration and left untouched as backup.
- Roles: `Role.OWNER = "owner"`, `Role.TRUSTED = "trusted"`, `Role.GUEST = "guest"`. The `"owner"` record can never be deleted or demoted via `PersonStore.remove_person()`, `set_role()`, `people_access`, or `PeopleOverlay`.
- `GUEST_ALLOWED_TOOLS = frozenset({"web_search", "weather_report", "youtube_video", "video_player", "flight_finder", "system_status", "close_camera"})`; `OWNER_ONLY_TOOLS = frozenset({"people_access"})`.
- Modality prerequisite: enrolling a non-owner in Face or Voice requires `"owner"` to already have that modality enrolled. `VoiceLockService` only auto-enables `voice_lock_enabled` when enrolling `"owner"`.
- PIN-protected UI: `inputlock.verify_pin(typed)` checks the PBKDF2 hash in constant time with shared `_tries` backoff without releasing active locks. Whenever `inputlock.has_pin()` is True AND (`PersonStore` has any non-owner OR `effective_identity.role != Role.OWNER`), security UI changes require PIN verification.
- Tests use `unittest` via `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v`. Domain tests inject `FakeClock`; no sleeps, no real camera or mic.
- Explicit `git add` only; never `git add -A` or `git commit -a` (working tree may contain user/runtime files).

## Design Principles Applied

| Principle / Pattern | Where | Why |
|---|---|---|
| **SRP** | `person_store.py`, `identity.py`, `access_policy.py`, `pin_dialog.py`, `people_overlay.py` | Storage, identity resolution, authorization, PIN prompt, and people UI each have one clear job |
| **OCP / Strategy** | `ToolAccessPolicy` + `GUEST_ALLOWED_TOOLS` / `OWNER_ONLY_TOOLS` | Adding new tools defaults safely to deny-for-guest without modifying policy logic |
| **DIP / Backward-Compatible Adapters** | Optional `person_store` / `identity_ctx` in `FaceLockService` & `VoiceLockService` | Existing single-owner `ProfileStore` tests and callers continue working unchanged |
| **Repository** | `PersonStore` | Single atomic, `0o600`, schema-validated store with transparent legacy migration & expiry pruning |
| **Belt-and-Suspenders Security** | `ToolAccessPolicy` in `main.py` + owner checks in `people_access.py` + `PersonStore` invariants + UI PIN gate | Defense in depth against voice or GUI privilege escalation |

## Review Focus

1. **Guest leans out of camera frame (`EMPTY`) when Voice Lock is OFF** — `active_viewer` must stay sticky (`guest`) and never revert to `owner`; pinned by `test_empty_frame_does_not_escalate_guest_to_owner` (Task 3).
2. **Guest tries to call `save_memory`, `file_controller`, or `people_access`** — blocked at top of `_execute_tool` before `save_memory` runs; pinned by `test_guest_blocked_from_memory_and_system_tools` (Task 2) and `test_execute_tool_checks_policy_before_save_memory` (Task 6).
3. **Owner not enrolled in Voice/Face yet, tries to enroll a friend** — rejected cleanly so Owner is never locked out; pinned by `test_enroll_requires_owner_modality` (Tasks 3, 4, 5).
4. **Guest sits at unlocked Mac and clicks `👥 PEOPLE`, `VOICE LOCK: OFF`, or `FACE LOCK` settings** — blocked unless `UNLOCK PIN` verifies; pinned by `test_pin_gate_blocks_when_non_owner_present` (Task 7).
5. **Stage 1 Face succeeds, Stage 2 Voice is cancelled/closed while Voice Lock is ON** — Face profile kept, `VoiceLockOverlay` cancels cleanly (`enrolling=False`), warning logged; pinned by `test_two_stage_voice_cancel_keeps_face_and_warns` (Task 5) and `test_enrollment_only_mode_hides_global_controls` (Task 7).

---

## File Structure

| File | Status | Responsibility |
|---|---|---|
| `.gitignore` | Modify | Add `config/security_profiles.json` on its own line |
| `core/security/person_store.py` | Create | `Role`, `PersonRecord`, `PersonStore`, legacy migration, expiry & `session_only` handling |
| `core/security/identity.py` | Create | `InputSource`, `IdentityMatch`, `IdentityContext` |
| `core/security/access_policy.py` | Create | `GUEST_ALLOWED_TOOLS`, `OWNER_ONLY_TOOLS`, `ToolAccessPolicy` |
| `core/inputlock.py` | Modify | Add `verify_pin(typed: str) -> tuple[bool, int]` |
| `core/security/face_lock_service.py` | Modify | Multi-person matching, `enroll_person`, sticky viewer + `STRANGER` downgrade |
| `core/security/voice_lock_service.py` | Modify | Multi-person matching, `identify_clip`, `begin_enrollment(person_id=...)`, owner-only auto-enable |
| `plugins/face_lock.py` | Modify | Share `PersonStore` + `IdentityContext`; PIN-gate weakening settings when non-owners exist/active |
| `plugins/people_access.py` | Create | Owner-only `people_access` tool (`enroll`, `list`, `remove`, `set_role`) + 2-stage orchestrator |
| `main.py` | Modify | Wire shared `PersonStore`, `IdentityContext`, `ToolAccessPolicy` at top of `_execute_tool`, `InputSource` attribution, `open_voice_enroll` |
| `gui/pin_dialog.py` | Create | Reusable Qt `require_owner_pin(parent, *, has_non_owner, is_owner_active)` dialog |
| `gui/voice_lock_overlay.py` | Modify | Enrollment-only mode for non-owner `target_person`, PIN gate on security mutations |
| `gui/people_overlay.py` | Create | `PeopleOverlay` (list, Add Person, Guest/Trusted toggle, Re-enroll Face/Voice, two-click Remove) |
| `gui/window.py` & `ui.py` | Modify | `👥  PEOPLE` button in CONTROLS drawer, `_open_people`, `_open_voice_enroll_sig` + `JarvisUI` forwarding |
| `readme.md`, `AGENTS.md` | Modify | Document Multi-Person Profiles, roles, `security_profiles.json`, and PIN-protected security UI |
| `tests/security/test_*.py` | Create/Modify | Unit + offscreen Qt tests for every module above |

---

### Task 1: Multi-person data model, repository & legacy migration

**Files:**
- Create: `core/security/person_store.py`, `tests/security/test_person_store.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: `core.security.profile_store.BiometricProfile`, `ProfileStore`, `core.security.vectors.l2_normalize`, `centroid`, `core.security.ports.Clock`, `MonotonicClock`.
- Produces:
  - `Role` (`str`, Enum): `OWNER = "owner"`, `TRUSTED = "trusted"`, `GUEST = "guest"`; `Role.parse(v) -> Role`.
  - `PersonRecord` (frozen dataclass): `person_id: str`, `name: str`, `role: Role`, `created_at: float`, `expires_at: float | None = None`, `session_only: bool = False`, `face: BiometricProfile | None = None`, `voice: BiometricProfile | None = None`.
  - `PersonStore(path: Path, *, legacy_face_path: Path | None = None, legacy_voice_path: Path | None = None, face_model_id: str, face_dim: int = 128, voice_model_id: str, voice_dim: int = 256, clock: Clock | None = None)`:
    - `active_people(now: float | None = None) -> list[PersonRecord]` (persisted + in-memory `session_only`, excluding expired)
    - `get(person_id: str, now: float | None = None) -> PersonRecord | None`
    - `find_by_name(name: str, now: float | None = None) -> PersonRecord | None` (case-insensitive)
    - `has_non_owner(now: float | None = None) -> bool`
    - `upsert_person(name: str, role: Role = Role.GUEST, *, person_id: str | None = None, expires_at: float | None = None, session_only: bool = False) -> PersonRecord` (rejects `role == Role.OWNER` or reserved id `"owner"` for non-owner creation; generates unique slug if needed)
    - `set_face(person_id: str, samples: list[np.ndarray], *, name: str = "Owner", role: Role = Role.OWNER, expires_at: float | None = None, session_only: bool = False) -> PersonRecord`
    - `set_voice(person_id: str, samples: list[np.ndarray], *, dim: int | None = None, name: str = "Owner", role: Role = Role.OWNER, expires_at: float | None = None, session_only: bool = False) -> PersonRecord`
    - `clear_modality(person_id: str, kind: str) -> bool` (`"face"` or `"voice"`)
    - `set_role(person_id: str, role: Role) -> PersonRecord` (raises `ValueError` if `person_id == "owner"` or `role == Role.OWNER`)
    - `remove_person(person_id: str) -> bool` (raises `ValueError` if `person_id == "owner"`)
    - `slugify(name: str) -> str`

- [ ] **Step 1: Write failing tests** (`tests/security/test_person_store.py`)
```python
def test_migrates_legacy_owner_face_and_voice_without_deleting_legacy_files(self)
def test_round_trip_multiple_people_atomic_0600(self)
def test_expired_profile_hidden_and_pruned_on_save(self)
def test_session_only_profile_active_in_memory_never_written_to_disk(self)
def test_owner_cannot_be_removed_or_demoted(self)
def test_corrupt_security_profiles_json_falls_back_cleanly(self)
def test_duplicate_name_generates_unique_slug_and_find_by_name_matches(self)
```
- [ ] **Step 2: Run — expect FAIL** (`.venv/bin/python -m unittest tests.security.test_person_store -v`)
- [ ] **Step 3: Implement** `core/security/person_store.py` (thread-safe via `threading.RLock`, atomic `.tmp` + `0o600` + `fsync` + `os.replace`, schema v1); add `config/security_profiles.json` to `.gitignore` on its own line.
- [ ] **Step 4: Run tests — expect PASS**; verify `git check-ignore config/security_profiles.json` prints the path.
- [ ] **Step 5: Commit** — `git add core/security/person_store.py tests/security/test_person_store.py .gitignore && git commit -m "feat(security): multi-person PersonStore with legacy migration and expiry"`

---

### Task 2: IdentityContext, ToolAccessPolicy & `inputlock.verify_pin`

**Files:**
- Create: `core/security/identity.py`, `core/security/access_policy.py`, `tests/security/test_identity_and_policy.py`
- Modify: `core/inputlock.py` (add `verify_pin(typed: str) -> tuple[bool, int]` beside `unlock_with_licence`)

**Interfaces:**
- Consumes: `core.security.person_store.Role`.
- Produces:
  - `identity.InputSource` (`str`, Enum): `MIC`, `HUD_TEXT`, `PHONE`, `ROUTINE`.
  - `identity.IdentityMatch` (frozen dataclass): `person_id: str`, `name: str`, `role: Role`, `score: float = 1.0`.
  - `identity.OWNER_DEFAULT = IdentityMatch("owner", "Owner", Role.OWNER, 1.0)`; `identity.ANONYMOUS_GUEST = IdentityMatch("guest", "Guest", Role.GUEST, 0.0)`.
  - `identity.IdentityContext`: `set_viewer(match)`, `set_speaker(match)`, `clear_speaker()`, `set_last_source(source: InputSource)`, `last_source() -> InputSource`, `viewer() -> IdentityMatch | None`, `speaker() -> IdentityMatch | None`, `effective_identity(voice_lock_active: bool, source: InputSource | None = None) -> IdentityMatch` (implements exact §4.2 rules for `PHONE`, `ROUTINE`, `HUD_TEXT`, `MIC`).
  - `access_policy.GUEST_ALLOWED_TOOLS: frozenset[str]`, `OWNER_ONLY_TOOLS: frozenset[str]`, `ToolAccessPolicy.check(tool_name: str, args: dict, identity: IdentityMatch, *, source: InputSource = InputSource.MIC) -> tuple[bool, str]` (returns `(True, "")` for `InputSource.ROUTINE`; applies `OWNER`/`TRUSTED`/`GUEST` rules).
  - `inputlock.verify_pin(typed: str) -> tuple[bool, int]`: constant-time check via `_pin_matches`, enforces `_tries` / `_FREE_TRIES` exponential backoff identical to `unlock_with_licence`, does **not** clear `_holds` or call `_unlocked()`.

- [ ] **Step 1: Write failing tests** (`tests/security/test_identity_and_policy.py`)
```python
def test_effective_identity_mic_with_voice_lock_active_defaults_guest(self)
def test_effective_identity_mic_with_voice_lock_off_uses_viewer_or_owner(self)
def test_effective_identity_phone_and_routine_always_owner(self)
def test_effective_identity_hud_text_uses_non_owner_viewer_first(self)
def test_guest_allowed_tools_pass_and_blocked_from_memory_and_system_tools(self)
def test_trusted_allowed_normal_tools_blocked_from_people_access(self)
def test_owner_allowed_all_tools(self)
def test_routine_source_bypasses_policy(self)
def test_verify_pin_validates_without_releasing_holds_and_applies_backoff(self)
```
- [ ] **Step 2: Run — expect FAIL**
- [ ] **Step 3: Implement** `identity.py`, `access_policy.py`, and `inputlock.verify_pin()`.
- [ ] **Step 4: Run full test suite — expect PASS**.
- [ ] **Step 5: Commit** — `git add core/security/identity.py core/security/access_policy.py core/inputlock.py tests/security/test_identity_and_policy.py && git commit -m "feat(security): IdentityContext, ToolAccessPolicy, and inputlock.verify_pin"`

---

### Task 3: Multi-person Face Lock & PIN-gated Face Lock settings

**Files:**
- Modify: `core/security/face_lock_service.py`, `plugins/face_lock.py`, `tests/security/test_face_lock_service.py`, `tests/security/test_face_lock_plugin.py`

**Interfaces:**
- Consumes: `PersonStore`, `Role`, `IdentityContext`, `IdentityMatch`, `ANONYMOUS_GUEST`, `OWNER_DEFAULT`, `inputlock.has_pin`, `inputlock.verify_pin`.
- Produces:
  - `FaceLockService.__init__(..., person_store: PersonStore | None = None, identity_ctx: IdentityContext | None = None)` — when `person_store` is provided, reads/writes all active face profiles from `person_store` (legacy single `store` still works when `person_store is None`).
  - `FaceLockService.classify_identity(frame) -> tuple[Observation, IdentityMatch | None]`: matches every detected face against all active people with `face`; if `owner` and a non-owner are both matched in the same frame, prefers `owner` as viewer. `classify(frame)` delegates to `classify_identity(frame)[0]`.
  - `_scan_step()`: requires 2 consecutive frames matching the **same** `person_id` within `1.5 s`, shows `"Welcome back, {match.name}"`, sets `identity_ctx.set_viewer(match)` on unlock; on external PIN unlock, sets `identity_ctx.set_viewer(OWNER_DEFAULT)`.
  - `_watch_step()`: updates `identity_ctx.set_viewer(match)` on recognized face; **never** resets `active_viewer` back to `owner` on `EMPTY` frames; sets `identity_ctx.set_viewer(ANONYMOUS_GUEST)` on `STRANGER` frames; clears `identity_ctx.set_viewer(None)` & `identity_ctx.clear_speaker()` when engaging Face Lock.
  - `FaceLockService.enroll_person(person_id: str, name: str, role: Role, *, expires_at: float | None = None, session_only: bool = False) -> tuple[bool, str]`: requires `"owner"` to already have a face enrolled when `person_id != "owner"`; runs 5-sample capture showing `"Enrolling {name} — sample n/5"` on `enroll_lock`; saves via `person_store.set_face(...)`.
  - `plugins/face_lock.py`: accepts shared `configure(person_store, identity_ctx, pin_prompt=None)` called by `main.py` (with lazy default `PersonStore` if standalone); `_on_save` / `_settings_action` call `pin_prompt()` when `inputlock.has_pin()` and (`person_store.has_non_owner()` or `effective_identity.role != Role.OWNER`) before applying weakening/clear/re-enroll actions.

- [ ] **Step 1: Write failing tests**
```python
def test_multi_person_unlock_requires_same_person_two_consecutive_frames(self)
def test_multi_person_prefers_owner_when_owner_and_guest_both_visible(self)
def test_empty_frame_does_not_escalate_guest_to_owner(self)
def test_stranger_frame_downgrades_viewer_to_anonymous_guest(self)
def test_enroll_person_requires_owner_face_first(self)
def test_enroll_person_saves_guest_face_with_expiry(self)
def test_face_lock_plugin_requires_pin_when_non_owner_present(self)
```
- [ ] **Step 2: Run — expect FAIL**
- [ ] **Step 3: Implement** multi-person matching, viewer rules, `enroll_person`, and plugin PIN gate.
- [ ] **Step 4: Run full test suite — expect PASS** (including all existing single-owner Face Lock tests).
- [ ] **Step 5: Commit** — `git add core/security/face_lock_service.py plugins/face_lock.py tests/security/test_face_lock_service.py tests/security/test_face_lock_plugin.py && git commit -m "feat(face-lock): multi-person face matching, guest enrollment, and PIN gate"`

---

### Task 4: Multi-person Voice Lock

**Files:**
- Modify: `core/security/voice_lock_service.py`, `tests/security/test_voice_lock_service.py`

**Interfaces:**
- Consumes: `PersonStore`, `Role`, `IdentityContext`, `IdentityMatch`.
- Produces:
  - `VoiceLockService.__init__(..., person_store: PersonStore | None = None, identity_ctx: IdentityContext | None = None)` — backward-compatible with single `store_factory`.
  - `VoiceLockService.identify_clip(pcm: np.ndarray) -> IdentityMatch | None`: computes one embedding and scores against all active people with `voice` profiles; returns highest match `>= VOICE_THRESHOLDS[sensitivity]` or `None`. `verify_clip(pcm)` calls `identify_clip(pcm)`, sets `identity_ctx.set_speaker(match)` if matched, and returns `match is not None`.
  - `_reset_gate()`: clears `identity_ctx.clear_speaker()`.
  - `begin_enrollment(*, person_id: str = "owner", name: str = "Owner", role: Role = Role.OWNER, expires_at: float | None = None, session_only: bool = False) -> EnrollmentSession`: validates owner-first voice prerequisite when `person_id != "owner"` (raises `ValueError` or returns clear error on `finish()`/`begin_enrollment()`).
  - `_complete_enrollment(...)`: saves to `person_store.set_voice(...)` when `person_store` is set, and **only** auto-enables `voice_lock_enabled = True` when `person_id == "owner"`.
  - `on_speaker_change` optional callback `Callable[[IdentityMatch], None]` so `main.py` logs `SYS: Speaker recognized — {name} ({role})` when the recognized speaker changes.

- [ ] **Step 1: Write failing tests**
```python
def test_identify_clip_matches_guest_and_sets_speaker_context(self)
def test_reset_gate_clears_active_speaker(self)
def test_enroll_guest_voice_requires_owner_voice_first(self)
def test_enroll_guest_voice_does_not_auto_enable_voice_lock(self)
def test_expired_guest_voice_is_rejected(self)
def test_face_only_guest_without_voice_is_still_rejected_by_voice_lock(self)
```
- [ ] **Step 2: Run — expect FAIL**
- [ ] **Step 3: Implement** multi-person matching, `IdentityContext` updates, and owner-first / owner-only auto-enable guards.
- [ ] **Step 4: Run full test suite — expect PASS** (including all existing Voice Lock tests).
- [ ] **Step 5: Commit** — `git add core/security/voice_lock_service.py tests/security/test_voice_lock_service.py && git commit -m "feat(voice-lock): multi-person speaker identification and guest enrollment"`

---

### Task 5: Owner-authorized `people_access` plugin (2-stage enrollment)

**Files:**
- Create: `plugins/people_access.py`, `tests/security/test_people_access_plugin.py`

**Interfaces:**
- Consumes: `PersonStore`, `Role`, `IdentityContext`, `FaceLockService`, `VoiceLockService`, `speaker_engine.is_ready()`, `JarvisUI.open_voice_enroll(person_id, name, role, expires_at, session_only)`.
- Produces:
  - `plugins/people_access.py`:
    - `configure(person_store, identity_ctx, face_service_getter, voice_service_getter, open_voice_enroll_cb=None)`
    - `PLUGIN = {"name": "people_access", "description": ..., "parameters": {"type": "OBJECT", "properties": {"action": {"type": "STRING", "enum": ["enroll", "list", "remove", "set_role"]}, "name": {"type": "STRING"}, "role": {"type": "STRING", "enum": ["guest", "trusted"]}, "duration": {"type": "STRING", "enum": ["permanent", "24h", "session"]}, "modalities": {"type": "STRING", "enum": ["both", "face", "voice"]}}, "required": ["action"]}}`
    - `run(parameters, player=None, session_memory=None) -> str`:
      - Never raises, returns quickly (< 1 s).
      - Refuses any action targeting `"owner"`.
      - Checks owner-first modality prerequisites before starting background enrollment.
      - Two-stage background worker (`_run_two_stage_enroll`): Stage 1 runs `face_svc.enroll_person(...)`; if Stage 1 fails/times out, logs failure and aborts (does NOT open Stage 2). If Stage 1 succeeds (or `modalities == "voice"`), Stage 2 checks `speaker_engine.is_ready()` and calls `open_voice_enroll_cb(...)` (or logs that Voice Lock can be installed in `CONTROLS → VOICE LOCK`).
      - `list`: returns concise spoken list of active people + roles.
      - `remove`: removes non-owner by name; returns spoken confirmation or not-found.
      - `set_role`: updates non-owner to `guest` or `trusted`; refuses `"owner"`.

- [ ] **Step 1: Write failing tests** (`tests/security/test_people_access_plugin.py`)
```python
def test_plugin_validates_with_loader(self)
def test_refuses_targeting_owner_on_enroll_remove_and_set_role(self)
def test_enroll_requires_owner_modality_enrolled_first(self)
def test_two_stage_aborts_voice_when_face_fails(self)
def test_two_stage_opens_voice_overlay_after_face_succeeds(self)
def test_two_stage_voice_cancel_keeps_face_and_warns(self)
def test_list_remove_and_set_role_roundtrip(self)
```
- [ ] **Step 2: Run — expect FAIL**
- [ ] **Step 3: Implement** `plugins/people_access.py`.
- [ ] **Step 4: Run full test suite + smoke harness** (`JARVIS_NO_AUTOSTART=1 .venv/bin/python core/_smoke_harness.py . '{"profile":"jarvis","plugins":["plugins/people_access.py"]}'`) — expect PASS.
- [ ] **Step 5: Commit** — `git add plugins/people_access.py tests/security/test_people_access_plugin.py && git commit -m "feat(security): owner-only people_access plugin with two-stage enrollment"`

---

### Task 6: Wire `PersonStore`, `IdentityContext`, `InputSource` & `ToolAccessPolicy` into `main.py`

**Files:**
- Modify: `main.py`, `tests/security/test_main_wiring.py`

**Interfaces:**
- Consumes: `PersonStore`, `IdentityContext`, `InputSource`, `ToolAccessPolicy`, `plugins.face_lock.configure`, `plugins.people_access.configure`, `JarvisUI.open_voice_enroll`.
- Exact changes in `main.py`:
  1. `JarvisLive.__init__`: instantiate shared `self._person_store = PersonStore(...)`, `self._identity_ctx = IdentityContext()`, `self._access_policy = ToolAccessPolicy()`; pass `person_store=self._person_store, identity_ctx=self._identity_ctx, on_speaker_change=self._on_speaker_change` into `VoiceLockService(...)`; call `face_lock.configure(...)` and `people_access.configure(...)` if loaded; attach `self.ui.person_store = self._person_store`, `self.ui.identity_ctx = self._identity_ctx`.
  2. `_on_speaker_change(match)`: logs `f"SYS: Speaker recognized — {match.name} ({match.role.value})"`.
  3. `InputSource` attribution: set `self._identity_ctx.set_last_source(InputSource.MIC)` on verified mic audio, `InputSource.HUD_TEXT` in `_on_text_command`, `InputSource.PHONE` in `_process_dashboard_commands` and `_relay_phone_audio`, and `InputSource.ROUTINE` in `_routine_say` / `_routine_builtin`.
  4. Top of `JarvisLive._execute_tool(fc)` (BEFORE `if name == "save_memory":`):
     ```python
     identity = self._identity_ctx.effective_identity(self._voice_lock.active)
     allowed, denial = self._access_policy.check(
         name, args, identity, source=self._identity_ctx.last_source()
     )
     if not allowed:
         self.ui.write_log(f"SYS: Blocked {name} for {identity.name} ({identity.role.value}).")
         if not self.ui.muted:
             self.ui.set_state("LISTENING")
         return types.FunctionResponse(id=fc.id, name=name, response={"result": denial})
     ```

- [ ] **Step 1: Write failing wiring tests** in `tests/security/test_main_wiring.py`
```python
def test_execute_tool_checks_policy_before_save_memory(self)
def test_main_wires_person_store_and_identity_context(self)
def test_main_sets_input_sources_for_phone_hud_and_routines(self)
```
- [ ] **Step 2: Run — expect FAIL**
- [ ] **Step 3: Apply edits to `main.py`**.
- [ ] **Step 4: Run full test suite + `py_compile main.py` — expect PASS**.
- [ ] **Step 5: Commit** — `git add -p main.py` (stage only this task's hunks) + `git add tests/security/test_main_wiring.py && git commit -m "feat(security): enforce role-based ToolAccessPolicy and IdentityContext in main"`

---

### Task 7: PIN dialog, `VoiceLockOverlay` enrollment-only mode & `PeopleOverlay`

**Files:**
- Create: `gui/pin_dialog.py`, `gui/people_overlay.py`, `tests/security/test_people_overlay.py`
- Modify: `gui/voice_lock_overlay.py`, `gui/window.py`, `ui.py`

**Interfaces:**
- Consumes: `inputlock.has_pin`, `inputlock.verify_pin`, `PersonStore`, `Role`, `IdentityContext`, `VoiceLockService`, `FaceLockService`.
- Produces:
  - `gui/pin_dialog.py`: `needs_owner_pin(person_store, identity_ctx, voice_lock_active) -> bool` (True when `inputlock.has_pin()` and (`person_store.has_non_owner()` or `effective_identity.role != Role.OWNER`)); `prompt_owner_pin(parent) -> bool` (modal `QDialog` using `C` colors + `hud_font`, masked `QLineEdit`, calls `inputlock.verify_pin(typed)` and shows wait seconds on backoff).
  - `gui/voice_lock_overlay.py`: `VoiceLockOverlay(service, parent, *, target_person: dict | None = None, pin_check: Callable[[], bool] | None = None)`:
    - When `target_person` is non-owner (`person_id != "owner"`): shows `"ENROLLING VOICE FOR {NAME}"`, hides global `_toggle_btn`, `_sens_combo`, `_clear_btn`, and calls `service.begin_enrollment(person_id=..., name=..., role=..., expires_at=..., session_only=...)`. If cancelled/closed while Voice Lock is ON, logs warning.
    - When `target_person is None` (owner settings mode): calls `pin_check()` before turning Voice Lock OFF, changing sensitivity, or clearing voiceprint.
  - `gui/people_overlay.py`: `PeopleOverlay(person_store, face_enroll_cb, voice_enroll_cb, parent)`: lists all active people (Name, Role badge, Face ✓/—, Voice ✓/—, Expiry), with `ADD PERSON` form (name, role `Guest`/`Trusted`, duration `Permanent`/`24h`/`Session`), per-person `GUEST/TRUSTED` toggle, `FACE` / `VOICE` re-enroll buttons, and two-click `REMOVE` (disabled for `"owner"`).
  - `gui/window.py` & `ui.py`:
    - `MainWindow`: `_open_voice_enroll_sig = pyqtSignal(object)` connected to `_open_voice_enroll_for_person(spec)`; `self.person_store = None`, `self.identity_ctx = None`; `👥  PEOPLE` button in `_build_controls_drawer` beside `VOICE LOCK`; `_open_people()` checks `needs_owner_pin` + `prompt_owner_pin` before showing `PeopleOverlay`; `_open_voice_lock()` passes `pin_check` to `VoiceLockOverlay`.
    - `JarvisUI`: `person_store` / `identity_ctx` properties + `open_voice_enroll(person_id, name, role, expires_at=None, session_only=False)` emitting `_open_voice_enroll_sig`.

- [ ] **Step 1: Write failing offscreen Qt tests** (`tests/security/test_people_overlay.py`)
```python
def test_pin_gate_blocks_when_non_owner_present(self)
def test_enrollment_only_mode_hides_global_controls(self)
def test_voice_lock_overlay_requires_pin_before_turning_off_when_guarded(self)
def test_people_overlay_lists_people_and_protects_owner_from_removal(self)
def test_people_overlay_toggle_role_and_two_click_remove(self)
def test_window_controls_drawer_has_people_button_and_voice_enroll_signal(self)
```
- [ ] **Step 2: Run — expect FAIL** (`QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest tests.security.test_people_overlay -v`)
- [ ] **Step 3: Implement** `pin_dialog.py`, `voice_lock_overlay.py` updates, `people_overlay.py`, `window.py`, `ui.py`.
- [ ] **Step 4: Run full test suite + `QT_QPA_PLATFORM=offscreen .venv/bin/python -c "import ui"` — expect PASS**.
- [ ] **Step 5: Commit** — `git add gui/pin_dialog.py gui/people_overlay.py gui/voice_lock_overlay.py gui/window.py ui.py tests/security/test_people_overlay.py && git commit -m "feat(ui): PIN-gated PeopleOverlay and non-owner voice enrollment mode"`

---

### Task 8: End-to-end verification & documentation

**Files:**
- Modify: `readme.md`, `AGENTS.md`

- [ ] **Step 1:** Update `readme.md` under `### 🔐 Owner Security: Face Lock + Voice Lock` to document Multi-Person Profiles (`Owner`, `Trusted`, `Guest` roles, `people_access` voice command, `CONTROLS → 👥 PEOPLE`, PIN-protected security UI, and `config/security_profiles.json` migration).
- [ ] **Step 2:** Update `AGENTS.md` under `## Plugins` to mention `config/security_profiles.json` (`core.security.person_store`) alongside `config/owner_*.json`.
- [ ] **Step 3:** Run full automated verification:
  - `QT_QPA_PLATFORM=offscreen .venv/bin/python -m unittest discover -s tests -v`
  - `JARVIS_NO_AUTOSTART=1 .venv/bin/python core/_smoke_harness.py . '{"profile":"jarvis","imports":["core.security.person_store","core.security.identity","core.security.access_policy"],"plugins":["plugins/face_lock.py","plugins/people_access.py"]}'`
  - `.venv/bin/python -m py_compile main.py ui.py gui/window.py gui/people_overlay.py gui/voice_lock_overlay.py gui/pin_dialog.py plugins/face_lock.py plugins/people_access.py`
  - `git check-ignore config/security_profiles.json`
  - `git status --short` (no biometric files tracked).
- [ ] **Step 4:** Commit — `git add readme.md AGENTS.md && git commit -m "docs: multi-person profiles (Owner, Trusted, Guest roles)"`.
- [ ] **Live hardware checklist (for user sign-off on Mac):**
  1. Existing owner Face/Voice migrates into `config/security_profiles.json` automatically without re-enrolling.
  2. Owner says *"Jarvis, recognize my friend Alex as a guest"* → Stage 1 Face enrolls Alex → Stage 2 opens enrollment-only `VoiceLockOverlay` for Alex.
  3. Alex asks a weather/web search question → answered; Alex asks to delete a file or save memory → refused politely.
  4. Alex tries to open `CONTROLS → 👥 PEOPLE` or turn `VOICE LOCK` off → prompted for Owner's `UNLOCK PIN`.
  5. Owner upgrades Alex to `Trusted` (by voice or via PIN in `👥 PEOPLE`) → Alex can run normal tools, still refused `people_access`.

---

## Re-plan if

- `PluginSettingsOverlay` in `gui/overlays.py` cannot cleanly prompt for a modal PIN dialog during `_save_ns` / `_run_action` (since `_run_action` runs on a background thread and Qt dialogs must run on the Qt main thread) — if so, route the PIN check through a Qt-thread signal/callback in `PluginSettingsOverlay` before spawning the worker thread.
- Existing `main.py` uncommitted edits (e.g. `cursor_glow` or other concurrent features) conflict with the `_execute_tool` or `JarvisLive.__init__` hooks — inspect the live lines before editing and stage only this plan's hunks.

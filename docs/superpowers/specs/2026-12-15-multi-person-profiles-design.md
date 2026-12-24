# Multi-Person Profiles Design: Owner + Guest / Trusted Roles

**Date:** 2026-12-15
**Status:** Ready for user approval
**Extends:** [`docs/superpowers/specs/2026-12-14-owner-security-design.md`](2026-12-14-owner-security-design.md)

---

## 1. Intent & Why

The owner wants to be able to ask JARVIS by voice (e.g., *"Jarvis, recognize my friend Alex and work with him"*) to learn another person's face and voice so JARVIS recognizes them and works with them — while ensuring:
1. Only the **Owner** can authorize adding, removing, or upgrading other people (and security UI controls are protected by the owner's `UNLOCK PIN`).
2. Friends added as **Guests** can talk to JARVIS and use safe conversational/info tools without being able to delete files, run shell/dev commands, change system settings, or tamper with security.
3. Close friends explicitly marked **Trusted** can use JARVIS with full Mac-tool access (still without security-admin privileges).

---

## 2. Approaches Considered

### Approach 1: Owner + Trusted People (Full Access)
Multi-person store where every enrolled person gets full Mac tool access.
- **Trade-off:** Simplest, but any friend can run destructive Mac tools (file delete, shell/dev agent, settings).

### Approach 2: Owner + Guest / Trusted Roles *(Selected)*
Multi-person store with three roles (`owner`, `trusted`, `guest`), optional expiry (`permanent`, `24h`, `session`), a default-deny tool allowlist for `guest` in `main.py`, owner-authorized voice enrollment (`people_access` tool), and PIN-protected UI management.
- **Trade-off:** Adds a role-based tool gate in `main.py` and PIN checks on security UI actions, in exchange for safe guest collaboration without risking the owner's Mac.

### Approach 3: Owner-Present Only (Companion Mode)
Friends can only speak while the owner is already unlocked and present; they cannot unlock Face Lock alone.
- **Trade-off:** Prevents a mate from using JARVIS if the owner steps out of the room.

**Why chosen:** Approach 2 lets a mate unlock and talk to JARVIS naturally while protecting sensitive Mac tools by default (`guest`), with an explicit `trusted` upgrade when the owner wants to grant full access and PIN protection over security UI controls.

---

## 3. Goals, Non-Goals & Anti-Goals

### Goals
- **Multi-person biometric repository (`PersonStore` in `core/security/person_store.py`):**
  - Stores all enrolled people in `config/security_profiles.json` (atomic write, `0o600`, gitignored), never in `config/api_keys.json`.
  - Automatically migrates existing `config/owner_face.json` and `config/owner_voice.json` into the `"owner"` entry on first load (leaving legacy files untouched as backup).
  - Supports multiple named people (`person_id`, `name`, `role: owner | trusted | guest`, `expires_at: float | None`, `session_only: bool`, optional `face` profile, optional `voice` profile).
- **Multi-person Face Lock & Voice Lock matching:**
  - `FaceLockService` matches detected faces against all valid (non-expired) enrolled people, unlocking on 2 consecutive matching frames (`"Welcome back, {name}"`) and updating `active_viewer`.
  - `VoiceLockService` matches utterances (and wake-word clips) against all valid enrolled people, forwarding audio for any match and updating `active_speaker`.
  - Expired profiles (`expires_at <= now`) are ignored during matching and pruned on load/save; `session_only` profiles live only in memory for the current run and are never written to disk.
- **Role-Based Tool Access Policy (`ToolAccessPolicy` in `core/security/access_policy.py`):**
  - Enforced at the top of `JarvisLive._execute_tool()` in `main.py` before any inline tool, action, or plugin executes (except system-initiated background routines).
  - `owner`: all tools allowed (including `people_access` management).
  - `trusted`: all normal tools allowed; `people_access` management (`enroll`, `remove`, `set_role`) remains `owner`-only.
  - `guest`: default-deny **allowlist** of safe conversational/info tools (`web_search`, `weather_report`, `youtube_video`, `video_player`, `flight_finder`, `system_status`, `close_camera`). All other tools (including `save_memory`, `recall_memory`, `file_controller`, `file_processor`, `computer_control`, `computer_settings`, `desktop_control`, `window_control`, `open_app`, `browser_control`, `send_message`, `dev_agent`, `code_helper`, `routines`, `reminder`, `background_tasks`, `game_updater`, `screen_process`, `undo`, `shutdown_jarvis`, `people_access`, and third-party plugins) return a polite refusal string without executing.
- **Owner-Authorized Voice Enrollment (`plugins/people_access.py`):**
  - Lets the verified `owner` say *"Jarvis, recognize my friend Alex"* → guides a 2-stage enrollment (Face → Voice) for `"Alex"` (default `role="guest"`, `duration="permanent"`, configurable to `"24h"` or `"session"`).
  - Enforces modality prerequisites: enrolling a non-owner in Face or Voice requires `"owner"` to already have that modality enrolled (preventing accidental owner lockout).
  - Also supports `list`, `remove`, and `set_role` (`guest` ↔ `trusted`), strictly `owner`-only, never modifying or deleting the `owner` profile.
- **PIN-Protected People & Security UI (`gui/people_overlay.py`, `gui/voice_lock_overlay.py`, `plugins/face_lock.py`):**
  - Lists all enrolled people (Name, Role, Face ✓/—, Voice ✓/—, Expiry), with UI controls to Add Person, Re-enroll Face/Voice, Toggle Guest/Trusted, and Remove (two-click confirm; Owner protected).
  - Whenever an `UNLOCK PIN` is set and any non-owner profile exists (or `effective_identity.role != Role.OWNER`), security-mutating UI actions require verifying the `UNLOCK PIN` first.

### Non-Goals
- Separate per-person long-term memory silos or per-person Gemini API keys (guests simply cannot read/write `save_memory`/`recall_memory`).
- OS-level macOS user switching.
- Anti-spoofing / liveness detection beyond existing multi-frame face matching and speaker embeddings.

### Anti-Goals (Failure Modes to Prevent)
- **Privilege escalation by a guest or trusted person:** Neither `guest` nor `trusted` may enroll new people, upgrade their own role, remove people, or overwrite the `owner` profile — by voice or tool call, nor change security settings in the UI without the `UNLOCK PIN` when a non-owner profile exists or is active.
- **Breaking existing single-owner installs:** Existing `config/owner_face.json` and `config/owner_voice.json` must migrate seamlessly with zero re-enrollment required.
- **Accidental owner lockout via partial modalities:** Enrolling a guest before the owner has enrolled that modality must never auto-enable Voice Lock or Face Lock against the owner.
- **Ambiguous identity when two people are near the Mac:** If `owner` and `guest` are both in the room, Voice Lock's verified `active_speaker` determines the speaker's role for that utterance (never trusting `owner` on camera to let a `guest`'s voice run `owner` tools), and `EMPTY` frames never reset a `guest` viewer back to `owner`.
- **Stranding enrollment UI or mic routing:** Cancelling mid-enrollment (face or voice) restores normal Face Lock and Voice Lock state cleanly without leaving `enrolling=True` or a lock held.

---

## 4. Detailed Design

### 4.1 Multi-Person Data Model & Storage (`core/security/person_store.py`)

- `Role` (`str` Enum): `OWNER = "owner"`, `TRUSTED = "trusted"`, `GUEST = "guest"`.
- `PersonRecord` (frozen dataclass):
  - `person_id: str` (slug/UUID; `"owner"` is reserved for the owner)
  - `name: str` (display name, e.g. `"Owner"`, `"Alex"`)
  - `role: Role`
  - `created_at: float`
  - `expires_at: float | None` (`None` = permanent; Unix timestamp for `"24h"`)
  - `session_only: bool` (`True` = kept in memory only, never persisted to disk)
  - `face: BiometricProfile | None`
  - `voice: BiometricProfile | None`
- `PersonStore`:
  - Path: `config/security_profiles.json` (atomic write via `.tmp` + `os.open(..., 0o600)` + `fsync` + `os.replace`; added to `.gitignore`).
  - Schema version `1`: `{"schema": 1, "people": [...]}`.
  - **One-time automatic migration:** If `config/security_profiles.json` does not exist yet, loads `config/owner_face.json` and/or `config/owner_voice.json` via existing `ProfileStore` validation and constructs the initial `"owner"` record (`name="Owner"`, `role=Role.OWNER`), saving `security_profiles.json` if either legacy profile exists.
  - **Expiry filtering:** `active_people(now: float)` returns all persisted + in-memory `session_only` records where `expires_at is None or expires_at > now`. Expired persisted records are pruned on next write.
  - **Invariant:** The `"owner"` record cannot be deleted or demoted via `remove_person()` or `set_role()`. Updating the owner's own face/voice still goes through the existing UI flows (`Plugin Settings → FACE LOCK` and `CONTROLS → VOICE LOCK`).

### 4.2 Identity Resolution & Active Context (`core/security/identity.py`)

- `IdentityMatch` (frozen dataclass): `person_id: str`, `name: str`, `role: Role`, `score: float`.
- `InputSource` (`str` Enum): `MIC = "mic"`, `HUD_TEXT = "hud_text"`, `PHONE = "phone"`, `ROUTINE = "routine"`.
- `IdentityContext` (thread-safe holder shared between `FaceLockService`, `VoiceLockService`, and `main.py`):
  - `set_viewer(match: IdentityMatch | None)` — updated by `FaceLockService` on unlock and presence watch.
  - `set_speaker(match: IdentityMatch | None)` — updated by `VoiceLockService` whenever an utterance or wake clip is verified; cleared on `reset_gate()` / lock / sleep.
  - `effective_identity(voice_lock_active: bool, source: InputSource = InputSource.MIC) -> IdentityMatch`:
    1. `InputSource.PHONE`: returns `owner` (authenticated via the owner's paired dashboard key; still refused while `inputlock.held()`).
    2. `InputSource.ROUTINE`: returns `owner` / system (background check-ins, news watch, reminders).
    3. `InputSource.HUD_TEXT`: if Face Lock has identified a non-owner `active_viewer`, returns `active_viewer`; otherwise if `voice_lock_active`, returns `active_speaker` (or anonymous `GUEST` sentinel if unset); otherwise defaults to `owner`.
    4. `InputSource.MIC`:
       - If `voice_lock_active` is True: returns `active_speaker` if set; otherwise returns an anonymous `GUEST`-level sentinel (fail-safe: never escalate to `owner` when speaker is unknown).
       - If `voice_lock_active` is False: returns `active_viewer` if set; otherwise (e.g., neither lock is enrolled/active, or explicit PIN-unlocked desktop) defaults to `owner`.
  - **Context hint to Gemini:** When the recognized speaker changes (e.g. from `Owner` to `Alex (guest)`), `main.py` logs `SYS: Speaker recognized — Alex (guest)` so the activity log shows who is active (while `ToolAccessPolicy` is always enforced in Python code, never relying on the LLM prompt).

### 4.3 Multi-Person Face & Voice Matching

- **Face (`FaceLockService`):**
  - `classify_identity(frame) -> tuple[Observation, IdentityMatch | None]`:
    - Scores every detected face against every active person who has a `face` profile (`best_score(emb, p.face.samples, p.face.centroid)`).
    - Picks the highest-scoring person `>= FACE_THRESHOLDS[sensitivity]`.
    - If matched: returns `(Observation.OWNER, match)` (so `PresenceMonitor` treats any authorized person as present and doesn't auto-lock while an authorized mate is sitting there) AND updates `IdentityContext.set_viewer(match)`.
    - If multiple faces are in frame and **both** `owner` and a `guest` are present, prefers `owner` as the viewer (while Voice Lock still identifies whoever actually speaks).
    - Unlock requires 2 consecutive frames matching the **same** `person_id` within `1.5 s`, showing `"Welcome back, {match.name}"`.
  - **`active_viewer` rules when Voice Lock is OFF and Face Lock is active:**
    - `active_viewer` remains **sticky** while unlocked until Face Lock re-locks or unlocks via `UNLOCK PIN`. It is **never** cleared back to `owner` on `EMPTY` frames (closing any "lean out of camera to escalate" loophole).
    - On `STRANGER` frames in `_watch_step()`, `active_viewer` immediately downgrades to an anonymous `GUEST` sentinel.
    - Only an explicit `UNLOCK PIN` unlock (or Face Lock not enrolled/active) sets/defaults `active_viewer` to `owner`.
- **Voice (`VoiceLockService`):**
  - `identify_clip(pcm) -> IdentityMatch | None`:
    - Computes speaker embedding once, scores against every active person who has a `voice` profile, and picks the highest-scoring person `>= VOICE_THRESHOLDS[sensitivity]`.
    - On match: updates `IdentityContext.set_speaker(match)` and forwards audio.
    - On wake-word match: updates `IdentityContext.set_speaker(match)` and opens the gate.
    - On `reset_gate()` / `sleep()` / lock: clears `active_speaker` so a previous speaker's role never leaks to the next person.
  - **Modality rule:** When Voice Lock is active, speaking always requires a matching voiceprint — a face-verified guest without an enrolled voiceprint is still rejected at the mic (`VoiceLockService` does not bypass speaker verification using `active_viewer`).
  - **Auto-enable guard:** `VoiceLockService._complete_enrollment()` only sets `voice_lock_enabled = True` automatically when enrolling `"owner"`, never when enrolling a guest/trusted person.

### 4.4 Role-Based Tool Permission Gate (`core/security/access_policy.py`)

- `GUEST_ALLOWED_TOOLS: frozenset[str]` = `frozenset({"web_search", "weather_report", "youtube_video", "video_player", "flight_finder", "system_status", "close_camera"})`.
- `OWNER_ONLY_TOOLS: frozenset[str]` = `frozenset({"people_access"})`.
- `ToolAccessPolicy.check(tool_name: str, args: dict, identity: IdentityMatch) -> tuple[bool, str]`:
  - `Role.OWNER`: `(True, "")` for all tools.
  - `Role.TRUSTED`: `(False, "Only the owner can manage recognized people.")` if `tool_name in OWNER_ONLY_TOOLS`, else `(True, "")`.
  - `Role.GUEST`: `(True, "")` if `tool_name in GUEST_ALLOWED_TOOLS`, else `(False, f"Sorry {identity.name}, only the owner can use {tool_name}.")`.
- Wired at the very top of `JarvisLive._execute_tool(fc)` in `main.py` (even **before** `save_memory`), so guests cannot mutate owner memory either. Background routines (`InputSource.ROUTINE`) bypass `ToolAccessPolicy`.

### 4.5 Owner-Authorized Voice Enrollment (`plugins/people_access.py`)

- Tool name: `people_access` (registered as a plugin in `plugins/people_access.py`, `OWNER_ONLY_TOOLS`).
- Parameters:
  - `action`: enum `["enroll", "list", "remove", "set_role"]`
  - `name`: string (person's name, e.g. `"Alex"`)
  - `role`: enum `["guest", "trusted"]` (default `"guest"`)
  - `duration`: enum `["permanent", "24h", "session"]` (default `"permanent"`)
  - `modalities`: enum `["both", "face", "voice"]` (default `"both"`)
- **Authorization & prerequisite checks:**
  - First blocked by `ToolAccessPolicy` in `main.py` unless `effective_identity.role == Role.OWNER`.
  - Second, inside `people_access.run()`, refuses if `name.lower() == "owner"` or if targeting `person_id == "owner"`.
  - Requires `"owner"` to already have Face enrolled before enrolling a guest's Face, and `"owner"` to already have Voice enrolled before enrolling a guest's Voice (returns a clear message explaining which owner modality must be enrolled first).
- **Two-Stage Enrollment Execution (non-blocking `run()`):**
  - `run()` validates arguments, starts a background orchestration thread, and returns immediately: `"Starting enrollment for Alex as a guest. Have Alex look at the camera first."`
  - **Stage 1 (Face):** If `modalities in ("both", "face")` and Face Lock models exist, runs `FaceLockService.enroll_person(person_id, name, role, ...)` using `enroll_lock` (`"Enrolling Alex — sample 1/5"`). If Stage 1 fails or times out, abort cleanly and **do not** open Stage 2.
  - **Stage 2 (Voice):** If `modalities in ("both", "voice")` and `speaker_engine.is_ready()`, emits a Qt signal on `JarvisUI` to open `VoiceLockOverlay` in **enrollment-only mode** (`ENROLLING VOICE FOR {NAME}`, hiding global `VOICE LOCK: ON/OFF`, `SENSITIVITY`, and `CLEAR VOICEPRINT`) pre-targeted at `person_id` / `name`, so Alex clicks `RECORD` and reads the 3 prompts with the live RMS meter. If Stage 2 is cancelled or closed after Stage 1 succeeded, keep the saved face profile so the owner can finish voice later via `RE-ENROLL VOICE` in `👥 PEOPLE` — and log/show a clear warning if Voice Lock is ON (`"Alex's face is saved, but Voice Lock is ON so Alex cannot speak until voice is enrolled."`).

### 4.6 PIN-Protected Security UI (`core/inputlock.py`, `gui/people_overlay.py`, `gui/voice_lock_overlay.py`, `plugins/face_lock.py`)

- **`inputlock.verify_pin(typed: str) -> tuple[bool, int]` (`core/inputlock.py`):**
  - Constant-time PBKDF2 check sharing `_pin_matches` and `_tries` exponential backoff, **without** releasing any active locks.
- **UI PIN gate:**
  - Triggered whenever `inputlock.has_pin()` is True AND (`PersonStore` has at least one non-owner profile OR `effective_identity.role != Role.OWNER`).
  - Guarded entry points (prompting via a small Qt PIN dialog on the main thread before proceeding):
    1. Opening **`👥 PEOPLE`** (`gui/people_overlay.py`)
    2. Opening **`VOICE LOCK`** (`gui/voice_lock_overlay.py`) when turning Voice Lock OFF, changing sensitivity, or clearing voiceprints (non-owner voice enrollment opened by `people_access` from an Owner command skips the second prompt)
    3. Saving **`Plugin Settings → FACE LOCK`** (`on_save` / `_settings_action`) to disable auto-lock, disable startup lock, clear profile, or re-enroll.
- **`PeopleOverlay` (`gui/people_overlay.py`):**
  - Accessible via `👥  PEOPLE` in `CONTROLS` (beside `VOICE LOCK`).
  - Displays all active people (Name, Role, Face ✓/—, Voice ✓/—, Expiry).
  - Actions: `ADD PERSON` (name + role + duration → Face + Voice enrollment), `SET GUEST / TRUSTED`, `RE-ENROLL FACE`, `RE-ENROLL VOICE`, `REMOVE` (two-click confirm; disabled for `Owner`).

---

## 5. Constraints & Files Touched

- **Threading (`AGENTS.md`):** No Qt widgets created/touched off the Qt thread; voice-triggered enrollment UI opens via a `pyqtSignal` on `MainWindow` / thin method on `JarvisUI`.
- **Biometric storage:** `config/security_profiles.json` added to `.gitignore`, written atomically with `0o600`, never touching `config/api_keys.json`.
- **Expected files:**
  - `.gitignore` — add `config/security_profiles.json`
  - `core/inputlock.py` — add `verify_pin(typed: str) -> tuple[bool, int]`
  - `core/security/person_store.py` — `Role`, `PersonRecord`, `PersonStore` + automatic migration from `owner_face.json` / `owner_voice.json`
  - `core/security/identity.py` — `InputSource`, `IdentityMatch`, `IdentityContext`
  - `core/security/access_policy.py` — `GUEST_ALLOWED_TOOLS`, `OWNER_ONLY_TOOLS`, `ToolAccessPolicy`
  - `core/security/face_lock_service.py` — multi-person face matching, `enroll_person`, sticky `active_viewer` + `STRANGER` downgrade
  - `core/security/voice_lock_service.py` — multi-person voice matching, `begin_enrollment(person_id=...)`, owner-only auto-enable guard
  - `plugins/face_lock.py` — PIN verification check for security-weakening `PLUGIN_SETTINGS` changes when non-owner profiles exist/are active
  - `plugins/people_access.py` — owner-only `people_access` tool (`enroll`, `list`, `remove`, `set_role`)
  - `main.py` — wire `PersonStore`, `IdentityContext`, `InputSource` attribution, `ToolAccessPolicy` at top of `_execute_tool`, and `JarvisUI` enrollment trigger
  - `gui/people_overlay.py`, `gui/voice_lock_overlay.py`, `gui/window.py`, `ui.py` — PIN dialog helper, People management overlay, and enrollment-only `VoiceLockOverlay` mode
  - `tests/security/` — unit & offscreen Qt tests for `verify_pin`, `PersonStore` migration/expiry, `IdentityContext`, `ToolAccessPolicy`, multi-person face/voice matching, `people_access` authorization, and `PeopleOverlay`.

---

## 6. Explicit Calls Made (for User Review)

1. **PIN-protected security UI (`UNLOCK PIN`):** When a PIN is set and any guest/trusted profile exists (or a non-owner is active), opening `👥 PEOPLE` or modifying `VOICE LOCK` / `FACE LOCK` settings requires entering your `UNLOCK PIN`.
2. **Non-mic input attribution:** Paired Phone Dashboard and background routines resolve as `owner`; HUD typed text uses `active_viewer` if a non-owner is on camera (otherwise `active_speaker` when Voice Lock is active, or `owner`).
3. **Owner-first modality prerequisite & strict Voice Lock:** A mate can only enroll in Face or Voice if you (`Owner`) already have that modality enrolled; while Voice Lock is ON, speaking always requires a voiceprint (a face-only guest cannot bypass Voice Lock).
4. **Sticky viewer + `STRANGER` downgrade:** With Voice Lock OFF, `active_viewer` never escalates back to `owner` on `EMPTY` frames and drops to `GUEST` on unrecognized faces (only `UNLOCK PIN` restores `owner` without a face).
5. **Two-stage cancellation & enrollment-only Voice overlay:** Failing Stage 1 (Face) aborts before Stage 2; cancelling Stage 2 keeps the saved Face profile (with a warning if Voice Lock is ON), and non-owner voice enrollment hides global toggle/sensitivity/clear controls.
6. **Default-deny `guest` tool allowlist & automatic migration:** Guests default to `"guest"` + `"permanent"` and can only run the 7 safe info/media tools; existing `owner_face.json` / `owner_voice.json` migrate automatically into `config/security_profiles.json`.

## 7. Left to the Builder

- Exact slug/ID normalization for duplicate or non-ASCII names (e.g. `"Alex"` vs `"Alex 2"`).
- Exact wording of refusal, PIN prompt, and enrollment status messages.
- Test fixtures and mock layouts in `tests/security/`.

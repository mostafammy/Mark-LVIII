"""Apple Shortcuts bridge plugin for macOS (`/usr/bin/shortcuts`)."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import tempfile
from typing import Any

from core import confirm, outcome
from memory.config_manager import get_plugin_config

_SHORTCUTS_BIN = "/usr/bin/shortcuts"
_LIST_TIMEOUT_S = 5.0
_DEFAULT_RUN_TIMEOUT_S = 15.0
_MIN_TIMEOUT_S = 1.0
_MAX_TIMEOUT_S = 120.0
_MAX_OUTPUT_CHARS = 12_000

_DESTRUCTIVE_WORDS: frozenset[str] = frozenset(
    {
        "clear",
        "delete",
        "destroy",
        "drop",
        "empty",
        "erase",
        "format",
        "kill",
        "purge",
        "reboot",
        "remove",
        "reset",
        "restart",
        "revoke",
        "shutdown",
        "terminate",
        "uninstall",
        "wipe",
    }
)

PLUGIN = {
    "name": "mac_shortcuts",
    "description": (
        "List and run Apple Shortcuts on macOS via the built-in Shortcuts CLI. "
        "Use when the user asks to list installed shortcuts or run a named Apple Shortcut."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "action": {
                "type": "STRING",
                "enum": ["list", "run"],
                "description": "One of: 'list' (list installed shortcuts) or 'run' (execute a shortcut).",
            },
            "shortcut_name": {
                "type": "STRING",
                "description": "Name of the Apple Shortcut to run (required when action='run').",
            },
            "input_text": {
                "type": "STRING",
                "description": "Optional text input passed to the shortcut via a temporary file.",
            },
        },
        "required": ["action"],
    },
}

PLUGIN_SETTINGS = {
    "namespace": "mac_shortcuts",
    "title": "APPLE SHORTCUTS",
    "fields": [
        {
            "key": "confirm_all",
            "type": "toggle",
            "label": "Confirm before running any shortcut",
            "default": False,
        },
        {
            "key": "confirm_shortcuts",
            "type": "text",
            "label": "Shortcuts always requiring confirmation (comma-separated)",
            "default": "",
            "placeholder": "e.g. Deploy Build, Send Daily Report",
        },
        {
            "key": "allowed_shortcuts",
            "type": "text",
            "label": "Allowed shortcuts allowlist (empty = all)",
            "default": "",
            "placeholder": "e.g. Morning Routine, Focus Mode",
        },
        {
            "key": "timeout_seconds",
            "type": "text",
            "label": "Run timeout in seconds (1-120)",
            "default": "15",
        },
    ],
}


def _split_csv_or_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [str(item).strip() for item in value]
    elif isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    else:
        return []
    return [item for item in items if item]


def _parse_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off", ""}:
            return False
    return default


def _parse_timeout(cfg: dict[str, Any]) -> float:
    raw = cfg.get("timeout_seconds", _DEFAULT_RUN_TIMEOUT_S)
    try:
        val = float(raw)
    except (TypeError, ValueError):
        val = _DEFAULT_RUN_TIMEOUT_S
    if not math.isfinite(val):
        val = _DEFAULT_RUN_TIMEOUT_S
    return max(_MIN_TIMEOUT_S, min(_MAX_TIMEOUT_S, val))


def _combine_process_output(stderr: str | None, stdout: str | None) -> str:
    parts = [p for p in ((stderr or "").strip(), (stdout or "").strip()) if p]
    return "\n".join(parts)


def _failed_with_untrusted(action: str, summary: str, raw_output: str, **facts: Any) -> str:
    base = outcome.failed(action, summary, **facts)
    trimmed = (raw_output or "").strip()[:_MAX_OUTPUT_CHARS]
    if not trimmed:
        return base
    return f"{base}\n{outcome.untrusted('shortcuts', trimmed)}"


def _list_shortcuts() -> tuple[list[str] | None, str, str]:
    try:
        proc = subprocess.run(
            [_SHORTCUTS_BIN, "list"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=_LIST_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError:
        return None, "Apple Shortcuts CLI (/usr/bin/shortcuts) was not found on this Mac.", ""
    except subprocess.TimeoutExpired:
        return None, "Timed out while listing Apple Shortcuts.", ""
    except OSError as exc:
        return None, f"Could not invoke Apple Shortcuts: {exc}", ""

    if proc.returncode != 0:
        raw_err = _combine_process_output(proc.stderr, proc.stdout)
        return None, f"Could not list Apple Shortcuts (exit code {proc.returncode}).", raw_err

    names: list[str] = []
    seen: set[str] = set()
    for line in (proc.stdout or "").splitlines():
        name = line.strip()
        if name and name not in seen:
            seen.add(name)
            names.append(name)
    return names, "", ""


def _resolve_shortcut_name(requested: str, installed: list[str]) -> tuple[str | None, str | None]:
    """Return (resolved_name, error_or_question_outcome)."""
    exact = [name for name in installed if name == requested]
    if exact:
        return exact[0], None

    lowered = requested.lower()
    ci_matches = [name for name in installed if name.lower() == lowered]
    if len(ci_matches) == 1:
        return ci_matches[0], None
    if len(ci_matches) > 1:
        joined = ", ".join(ci_matches)
        return None, outcome.ask(
            "run",
            f"Multiple shortcuts match '{requested}': {joined}. Which exact one should I run?",
        )

    return None, outcome.failed(
        "run",
        f"No installed Apple Shortcut matches '{requested}'.",
        shortcut=requested,
    )


def _needs_confirmation(shortcut_name: str, cfg: dict[str, Any]) -> bool:
    if _parse_bool(cfg.get("confirm_all"), False):
        return True

    confirm_names = {name.lower() for name in _split_csv_or_list(cfg.get("confirm_shortcuts"))}
    if shortcut_name.lower() in confirm_names:
        return True

    extra_keywords = {kw.lower() for kw in _split_csv_or_list(cfg.get("destructive_keywords"))}
    keywords = _DESTRUCTIVE_WORDS | extra_keywords
    normalized_name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", shortcut_name)
    normalized_name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", normalized_name)
    tokens = set(re.findall(r"[a-z0-9]+", normalized_name.lower()))
    return bool(tokens & keywords)


def _execute_shortcut(
    shortcut_name: str,
    input_text: str | None,
    timeout_s: float,
) -> str:
    cmd = [_SHORTCUTS_BIN, "run", shortcut_name]
    tmp_path: str | None = None
    try:
        if input_text is not None and input_text != "":
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".txt",
                prefix="jarvis_shortcut_",
                delete=False,
            ) as tmp:
                tmp_path = tmp.name
                tmp.write(input_text)
            cmd.extend(["--input-path", tmp_path])

        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        return outcome.failed(
            "run",
            "Apple Shortcuts CLI (/usr/bin/shortcuts) was not found on this Mac.",
            shortcut=shortcut_name,
        )
    except subprocess.TimeoutExpired:
        return outcome.failed(
            "run",
            f"Shortcut '{shortcut_name}' timed out after {int(timeout_s)}s.",
            shortcut=shortcut_name,
        )
    except (OSError, UnicodeError) as exc:
        return outcome.failed(
            "run",
            f"Could not run shortcut '{shortcut_name}': {exc}",
            shortcut=shortcut_name,
        )
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    if proc.returncode != 0:
        raw_err = _combine_process_output(proc.stderr, proc.stdout)
        return _failed_with_untrusted(
            "run",
            f"Shortcut '{shortcut_name}' failed (exit code {proc.returncode}).",
            raw_err,
            shortcut=shortcut_name,
        )

    output = (proc.stdout or "").strip()
    if output:
        return (
            outcome.done("run", shortcut=shortcut_name, has_output=True)
            + "\n"
            + outcome.untrusted("shortcuts", output[:_MAX_OUTPUT_CHARS])
        )
    return outcome.done("run", shortcut=shortcut_name, has_output=False)


def _log_problem(player: Any, message: str) -> None:
    if player is None:
        return
    try:
        player.write_log(message)
    except Exception:
        pass


def run(parameters: dict, player=None, session_memory=None) -> str:
    """Execute Apple Shortcuts `list` or `run` action cleanly off the Qt thread."""
    del session_memory
    params = parameters if isinstance(parameters, dict) else {}
    action = str(params.get("action") or "").strip().lower()

    try:
        if sys.platform != "darwin":
            return outcome.failed(
                action or "mac_shortcuts",
                "Apple Shortcuts is only available on macOS.",
            )

        if action not in ("list", "run"):
            return outcome.failed(
                "mac_shortcuts",
                f"Unsupported action '{action}'. Use 'list' or 'run'.",
            )

        cfg = get_plugin_config("mac_shortcuts") or {}

        if action == "list":
            names, err, raw_err = _list_shortcuts()
            if names is None:
                res = _failed_with_untrusted("list", err, raw_err)
                _log_problem(player, f"[shortcuts] {err}")
                return res
            if not names:
                return outcome.done("list", count=0, shortcuts="none")
            return (
                outcome.done("list", count=len(names))
                + "\n"
                + outcome.untrusted("shortcuts", "\n".join(names))
            )

        shortcut_name = str(params.get("shortcut_name") or "").strip()
        if not shortcut_name:
            return outcome.ask("run", "Which Apple Shortcut would you like me to run?")

        installed, err, raw_err = _list_shortcuts()
        if installed is None:
            res = _failed_with_untrusted("run", err, raw_err, shortcut=shortcut_name)
            _log_problem(player, f"[shortcuts] {err}")
            return res

        resolved_name, resolution_err = _resolve_shortcut_name(shortcut_name, installed)
        if resolution_err is not None or resolved_name is None:
            return resolution_err or outcome.failed(
                "run",
                f"No installed Apple Shortcut matches '{shortcut_name}'.",
                shortcut=shortcut_name,
            )

        allowed_list = _split_csv_or_list(cfg.get("allowed_shortcuts"))
        if allowed_list and resolved_name.lower() not in {a.lower() for a in allowed_list}:
            return outcome.failed(
                "run",
                f"Shortcut '{resolved_name}' is not in the configured allowed_shortcuts list.",
                shortcut=resolved_name,
            )

        raw_input = params.get("input_text")
        input_text = None if raw_input is None else str(raw_input)
        timeout_s = _parse_timeout(cfg)

        if _needs_confirmation(resolved_name, cfg):
            detail = f"Shortcut: {resolved_name}"
            if input_text:
                preview = input_text[:80] + ("…" if len(input_text) > 80 else "")
                detail += f"\nInput: {preview}"

            def _run_confirmed() -> str:
                return _execute_shortcut(resolved_name, input_text, timeout_s)

            def _report_confirmed(res: str) -> None:
                if outcome.is_problem(res):
                    _log_problem(player, f"[shortcuts] '{resolved_name}' failed — see console.")
                print(f"[Shortcuts] {res[:160]}")

            return confirm.request(
                key=f"mac_shortcuts:{resolved_name}",
                title=f"Run Apple Shortcut: {resolved_name}",
                detail=detail,
                run=_run_confirmed,
                report=_report_confirmed,
            )

        res = _execute_shortcut(resolved_name, input_text, timeout_s)
        if outcome.is_problem(res):
            _log_problem(player, f"[shortcuts] '{resolved_name}' failed.")
        return res
    except Exception as exc:
        return outcome.failed(action or "mac_shortcuts", f"Apple Shortcuts failed: {exc}")

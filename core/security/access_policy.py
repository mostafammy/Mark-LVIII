"""Role-based tool access policy enforced before any tool executes."""

from __future__ import annotations

from collections.abc import Sequence
import re
from typing import Any

from core.security.identity import IdentityMatch, InputSource
from core.security.person_store import Role

GUEST_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "weather_report",
        "youtube_video",
        "video_player",
        "flight_finder",
        "system_status",
        "close_camera",
    }
)

OWNER_ONLY_TOOLS: frozenset[str] = frozenset({"people_access"})

GUEST_NEVER_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {"people_access", "face_lock", "dev_agent", "shutdown_jarvis"}
)

GUEST_TOOL_PRESETS: dict[str, frozenset[str]] = {
    "basic": GUEST_ALLOWED_TOOLS,
    "media": frozenset({"youtube_video", "video_player", "browser_control"}),
    "productivity": frozenset({"reminder", "open_app", "window_control", "code_helper"}),
    "vision": frozenset({"screen_process", "close_camera"}),
    "communication": frozenset({"send_message"}),
    "workspace": frozenset({"mac_shortcuts", "apple_workspace", "context_assist"}),
}


def resolve_guest_tools(spec: str | Sequence[str] | None) -> tuple[str, ...] | None:
    """Expand preset names and tool names into a safe sorted tuple, or None for default."""
    if spec is None:
        return None
    if isinstance(spec, str):
        raw_tokens = [tok.strip().lower() for tok in re.split(r"[\s,;]+", spec.strip()) if tok.strip()]
    else:
        raw_tokens = [str(item).strip().lower() for item in spec if str(item).strip()]
    if not raw_tokens or raw_tokens == ["default"]:
        return None

    expanded: set[str] = set()
    for tok in raw_tokens:
        if tok == "default":
            expanded.update(GUEST_ALLOWED_TOOLS)
        elif tok in GUEST_TOOL_PRESETS:
            expanded.update(GUEST_TOOL_PRESETS[tok])
        else:
            expanded.add(tok)
    expanded -= GUEST_NEVER_ALLOWED_TOOLS
    return tuple(sorted(expanded))


class ToolAccessPolicy:
    """Default-deny tool gate for guests and owner-only guard for admin tools."""

    def is_sensitive_tool(self, tool_name: str) -> bool:
        """Return True for tools requiring a fresh face check before execution."""
        name = str(tool_name or "").strip()
        return name not in GUEST_ALLOWED_TOOLS and name != "face_lock"

    def check(
        self,
        tool_name: str,
        args: dict[str, Any] | None,
        identity: IdentityMatch,
        *,
        source: InputSource = InputSource.MIC,
        allowed_tools: Sequence[str] | None = None,
    ) -> tuple[bool, str]:
        """Return (allowed, refusal_message)."""
        if source == InputSource.ROUTINE:
            return True, ""

        name = str(tool_name or "").strip()
        if identity.role == Role.OWNER:
            return True, ""

        if identity.role == Role.TRUSTED:
            if name in OWNER_ONLY_TOOLS:
                return False, "Only the owner can manage recognized people."
            return True, ""

        # Role.GUEST (default-deny allowlist, optionally customized per guest)
        base = frozenset(allowed_tools) if allowed_tools is not None else GUEST_ALLOWED_TOOLS
        effective = base - GUEST_NEVER_ALLOWED_TOOLS
        if name in effective:
            return True, ""
        if effective:
            hint = ", ".join(sorted(effective))
            return False, f"Sorry {identity.name}, only the owner can use {name}. Allowed tools: {hint}."
        return False, f"Sorry {identity.name}, only the owner can use {name}."

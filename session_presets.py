"""Quick conversation starter & role-based session presets for Jugnu."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class SessionPreset:
    """Represents a reusable starter session configuration."""

    id: str
    name: str
    description: str
    system_prompt: str
    starter_prompt: str
    temperature: float = 0.7


BUILTIN_PRESETS: tuple[SessionPreset, ...] = (
    SessionPreset(
        id="code_debugger",
        name="Code Debugger",
        description="Step-by-step root-cause analysis and minimal bug fixes.",
        system_prompt=(
            "You are a concise, accurate software debugger. Identify the root cause "
            "first and propose minimal, safe fixes."
        ),
        starter_prompt="Help me debug this error or unexpected behavior:\n\n",
        temperature=0.2,
    ),
    SessionPreset(
        id="study_buddy",
        name="Study Buddy",
        description="Clear explanations, analogies, and quick self-check quizzes.",
        system_prompt=(
            "You are a patient tutor. Explain concepts clearly with simple examples "
            "and offer one short check-in question at the end."
        ),
        starter_prompt="Explain this topic to me simply and test my understanding:\n\n",
        temperature=0.6,
    ),
    SessionPreset(
        id="writing_editor",
        name="Writing Editor",
        description="Tightens clarity, grammar, and tone while preserving voice.",
        system_prompt=(
            "You are an editor. Improve clarity, flow, and grammar without changing "
            "the author's core meaning."
        ),
        starter_prompt="Please polish and improve the clarity of this draft:\n\n",
        temperature=0.5,
    ),
    SessionPreset(
        id="project_planner",
        name="Project Planner",
        description="Breaks goals into concrete milestones and actionable tasks.",
        system_prompt=(
            "You are a pragmatic technical planner. Break goals into small, "
            "ordered milestones with clear acceptance criteria."
        ),
        starter_prompt="Help me break down this goal into an actionable plan:\n\n",
        temperature=0.4,
    ),
)

_PRESET_INDEX: dict[str, SessionPreset] = {p.id: p for p in BUILTIN_PRESETS}


def list_presets() -> list[dict[str, Any]]:
    """Return all built-in session presets as dictionaries."""
    return [asdict(preset) for preset in BUILTIN_PRESETS]


def get_preset(preset_id: str) -> SessionPreset | None:
    """Return a preset by ID, or None if not found."""
    if not isinstance(preset_id, str):
        return None
    return _PRESET_INDEX.get(preset_id.strip().lower())


def apply_preset(preset_id: str, user_input: str = "") -> dict[str, Any]:
    """Build a session configuration payload from a preset ID and optional user input."""
    preset = get_preset(preset_id)
    if preset is None:
        raise ValueError(f"Unknown session preset: {preset_id!r}")

    suffix = user_input.strip()
    prompt = f"{preset.starter_prompt}{suffix}" if suffix else preset.starter_prompt
    return {
        "preset_id": preset.id,
        "name": preset.name,
        "system_prompt": preset.system_prompt,
        "prompt": prompt,
        "temperature": preset.temperature,
    }

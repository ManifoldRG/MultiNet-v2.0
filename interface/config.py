from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Literal, Optional, get_args, get_origin, get_type_hints


DEFAULT_MAX_HISTORY_TOKENS = 1_000_000


@dataclass
class ExperimentConfig:
    """Selects one implementation along each experimental axis."""

    prompting: Literal[
        "minimal",
        "minimal_interaction_rules_stand",
        "standard",
        "verbose",
        "text_initial_maze",
    ] = "standard"
    observation: Literal["text_only", "image_text", "image_only"] = "image_text"
    observation_text_format: Literal["coords", "json", "ascii"] = "coords"
    include_current_observation_description: bool = True
    observation_text_includes_facing: bool = True
    context_window: Literal[
        "current",
        "last_n",
        "text_summary",
        "text_summary_and_last_n",
        "full",
    ] = "last_n"
    prompt_cache: bool = False
    context_n: int = 3
    max_history_tokens: int = DEFAULT_MAX_HISTORY_TOKENS
    querying: Literal["step_by_step", "subgoal", "full_trajectory"] = "step_by_step"
    chat_history: Literal["stateless", "rolling", "full"] = "stateless"
    chat_turns_max: int = 3
    max_parse_retries: int = 3
    in_context_learning: Literal["zero_shot", "one_shot"] = "one_shot"
    action_space: Literal["egocentric", "cardinal"] = "egocentric"
    feedback: Literal["minimal", "standard", "causal"] = "minimal"
    progress_stall_k: Optional[int] = None
    # Probe-only hidden step budget: end the episode (end_reason "probe_budget")
    # once this many env steps are used. Never shown to the model: the prompt's
    # "Moves remaining" still counts down from the task's max_steps.
    probe_step_budget: Optional[int] = None
    # Probe-only prompt additions, all off by default (and then left out of
    # to_dict, so existing plan hashes are unchanged):
    # - system_note: one line appended to the system prompt after its action list;
    # - image_history_feedback: image views show each history step's Feedback
    #   line, as the text view already does;
    # - model_notes: the model writes a NOTES line each step and sees its latest
    #   notes at the next step.
    system_note: Optional[str] = None
    # Probe-only stop rule: end the episode (end_reason "probe_decision") as soon
    # as any of these door ids is open, e.g. ["DB", "DB2"] to stop at the
    # exclusive-key decision. Left out of to_dict when unset.
    probe_stop_on_doors: Optional[list] = None
    # Stuck rule. None: the runtime default (gridworld.world_model.
    # DEATH_PORTAL_RECOVERS_DEFAULT, r3_mazes' rule: a reachable death portal
    # counts as recovery). False: the R3 rule (death portals are walls), which R3,
    # its probes and the frontier smoke ran with; their configs pin it. Left out of
    # to_dict when unset.
    death_portal_recovers: Optional[bool] = None
    image_history_feedback: bool = False
    model_notes: bool = False

    def __post_init__(self) -> None:
        hints = get_type_hints(type(self))
        for f in fields(self):
            hint = hints.get(f.name)
            if get_origin(hint) is not Literal:
                continue
            allowed = get_args(hint)
            value = getattr(self, f.name)
            if value not in allowed:
                raise ValueError(f"{f.name} must be one of {allowed}, got {value!r}")
        if self.system_note is not None and (not isinstance(self.system_note, str) or not self.system_note.strip()):
            raise ValueError(f"system_note must be None or a non-empty string, got {self.system_note!r}")
        doors = self.probe_stop_on_doors
        if doors is not None and (not isinstance(doors, (list, tuple)) or not doors
                                  or not all(isinstance(d, str) and d for d in doors)):
            raise ValueError(f"probe_stop_on_doors must be None or a non-empty list of door ids, got {doors!r}")
        if self.death_portal_recovers is not None and not isinstance(self.death_portal_recovers, bool):
            raise ValueError(f"death_portal_recovers must be None or a bool, got {self.death_portal_recovers!r}")
        for name in ("image_history_feedback", "model_notes"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool, got {getattr(self, name)!r}")
        b = self.probe_step_budget
        if b is not None and (isinstance(b, bool) or not isinstance(b, int) or b <= 0):
            raise ValueError(f"probe_step_budget must be None or a positive int, got {b!r}")
        k = self.progress_stall_k
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k <= 0):
            raise ValueError(
                f"progress_stall_k must be None or a positive int, got {k!r}"
            )
        if (
            isinstance(self.max_history_tokens, bool)
            or not isinstance(self.max_history_tokens, int)
            or self.max_history_tokens <= 0
        ):
            raise ValueError(
                "max_history_tokens must be a positive int, "
                f"got {self.max_history_tokens!r}"
            )
        if (
            isinstance(self.context_n, bool)
            or not isinstance(self.context_n, int)
            or self.context_n <= 0
        ):
            raise ValueError(
                f"context_n must be a positive int, got {self.context_n!r}"
            )

    def to_dict(self) -> dict:
        d = asdict(self)
        # Probe-only field: left out when unset so every existing config (and its
        # inputs/plan hashes) serialises exactly as before the field existed.
        if d.get("probe_step_budget") is None:
            d.pop("probe_step_budget", None)
        for key, off in (("system_note", None), ("image_history_feedback", False), ("model_notes", False),
                         ("probe_stop_on_doors", None), ("death_portal_recovers", None)):
            if d.get(key) == off:
                d.pop(key, None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ExperimentConfig":
        d = dict(d)
        w = d.get("context_window")
        if w == "last3":
            d["context_window"] = "last_n"
        elif w == "text_summary_and_last3":
            d["context_window"] = "text_summary_and_last_n"
        return cls(**d)

"""ExperimentRunner — LLM episode loop over any gridworld backend."""

from __future__ import annotations

import re

import copy
import logging
from pathlib import Path
from typing import Any, Callable, List

import numpy as np

from gridworld.backends.base import AbstractGridBackend
from gridworld.task_spec import TaskSpecification

from interface import action_space as action_space_mod
from interface.agents.reply import Reply
from interface.config import ExperimentConfig
from interface.episode_log import state_snapshot
from interface.observation import (
    current_image_blocks,
    current_observation_text,
    history_content_blocks,
    history_text,
    history_text_blocks,
    leading_summary_blocks,
)
from interface.prompt_strategies import (
    MinimalInteractionRulesStandPromptStrategy,
    MinimalPromptStrategy,
    PromptStrategy,
    RenderContext,
    StandardPromptStrategy,
    VerbosePromptStrategy,
)
from interface.prompt_strategies import TextInitialMazePromptStrategy
from interface.querying import QueryingMode
from interface.renderer import render_initial_maze_text, rgb_to_image_block
from prompting_experiments.prompt_templates import querying as querying_templates
from prompting_experiments.prompt_templates import system as system_templates
from prompting_experiments.prompt_templates import user as user_templates

logger = logging.getLogger(__name__)


_PROMPT_STRATEGIES = {
    "minimal": MinimalPromptStrategy,
    "minimal_interaction_rules_stand": MinimalInteractionRulesStandPromptStrategy,
    "standard": StandardPromptStrategy,
    "verbose": VerbosePromptStrategy,
    "text_initial_maze": TextInitialMazePromptStrategy,
}


def _user_message_has_image(message: dict) -> bool:
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(isinstance(b, dict) and b.get("type") == "image_url" for b in content)


def _with_start_map(messages: List[dict], map_blocks: List[dict]) -> List[dict]:
    """The request with ``map_blocks`` opening its FIRST user message.

    Applied when a request is assembled, never to the stored chat: the map
    appears exactly once per request in every chat mode (rolling: on whichever
    user turn is oldest in the trimmed window) and multiturn history stays
    lean. Without a map the request object itself is returned untouched.
    """
    if not map_blocks:
        return messages
    request = list(messages)
    for i, message in enumerate(request):
        if message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            content = [{"type": "text", "text": content}]
        request[i] = {**message, "content": copy.deepcopy(map_blocks) + list(content)}
        break
    return request


def _trim_rolling_chat(messages: List[dict], max_pairs: int) -> None:
    tail_len = len(messages) - 1
    cap = 2 * max_pairs
    if tail_len > cap:
        del messages[1 : 1 + (tail_len - cap)]


def _reset_agent_usage(agent: Callable[[List[dict]], str]) -> None:
    """Clear per-call telemetry so stale usage cannot leak into a later query."""
    reset_usage = getattr(agent, "reset_usage", None)
    if callable(reset_usage):
        reset_usage()
        return
    try:
        setattr(agent, "last_usage", None)
    except (AttributeError, TypeError):
        pass


def _replace_current_question(prompt_text: str, question: str) -> str:
    standard_question = user_templates.NEXT_ACTION_QUESTION
    before, match, after = prompt_text.rpartition(standard_question)
    if not match:
        return prompt_text
    return f"{before}{question}{after}"


_NOTES_RE = re.compile(r"NOTES:\s*(.*?)(?=\n\s*FINAL_OUTPUT\s*:|\Z)", re.DOTALL)


def last_model_notes(transcript: List[dict], max_chars: int = 800) -> str | None:
    """The NOTES text of the latest model reply that wrote one (model_notes probe)."""
    for rec in reversed(transcript):
        if rec.get("kind") != "query":
            continue
        match = _NOTES_RE.search(rec.get("assistant_reply") or "")
        if match and match.group(1).strip():
            return " ".join(match.group(1).split())[:max_chars]
    return None


def _append_after_current_question(prompt_text: str, instruction: str) -> str:
    questions = (
        querying_templates.FULL_TRAJECTORY_QUESTION,
        user_templates.NEXT_ACTION_QUESTION,
    )
    for question in questions:
        before, match, after = prompt_text.rpartition(question)
        if match:
            return f"{before}{match}\n\n{instruction}{after}"
    return f"{prompt_text}\n\n{instruction}"


def _expand_current_image_placeholder(prompt_text: str, images: list[dict]) -> list[dict]:
    placeholder = user_templates.CURRENT_IMAGE_PLACEHOLDER
    if placeholder not in prompt_text:
        return [{"type": "text", "text": prompt_text}]

    blocks: list[dict] = []
    parts = prompt_text.split(placeholder)
    for idx, part in enumerate(parts):
        if part:
            blocks.append({"type": "text", "text": part.lstrip("\n") if idx else part})
        if idx < len(parts) - 1:
            blocks.extend(images)
    return blocks


def _split_off_history(prompt_text: str, history_blocks: list[dict]) -> list[dict] | None:
    """``prompt_text`` as the history blocks plus one block with the rest, or
    None when it does not open with that history (it is then sent whole)."""
    history = "".join(block["text"] for block in history_blocks)
    if not history_blocks or not prompt_text.startswith(history):
        return None
    return history_blocks + [{"type": "text", "text": prompt_text[len(history):]}]


def build_runner(
    config: ExperimentConfig,
    backend: AbstractGridBackend,
    task_spec: TaskSpecification,
) -> ExperimentRunner:
    space = config.action_space
    return ExperimentRunner(
        backend=backend,
        task_spec=task_spec,
        config=config,
        # The render context (3D camera, start map) is read off the backend, not
        # the config, so 2D prompts and every config hash stay as they were.
        prompt=_PROMPT_STRATEGIES[config.prompting](
            action_space_mod.actions_hint(space), render=RenderContext.from_backend(backend)
        ),
        querying=QueryingMode(
            config.querying,
            valid_actions=action_space_mod.valid_actions(space),
            synonyms=action_space_mod.synonyms(space),
        ),
    )


class ExperimentRunner:
    def __init__(
        self,
        backend: AbstractGridBackend,
        task_spec: TaskSpecification,
        config: ExperimentConfig,
        prompt: PromptStrategy,
        querying: QueryingMode,
    ) -> None:
        self.backend = backend
        self.task_spec = task_spec
        self.config = config
        self.prompt = prompt
        self.querying = querying
        self.last_rgb: np.ndarray | None = None
        # 3D render.start_map: the backend's top-down snapshot of the reset
        # state, set by EpisodeStepper.start(); None for every other run.
        self.start_map_rgb: np.ndarray | None = None

    def build_prompt_message(
        self,
        state,
        last_feedback: str,
        transcript: List[dict],
        stall_remaining: int | None = None,
    ) -> tuple[str, dict]:
        system_prompt = self.prompt.build_system_prompt()
        extra = [self.config.system_note] if self.config.system_note else []
        if self.config.model_notes:
            extra.append(user_templates.MODEL_NOTES_INSTRUCTION)
        if extra:
            text = "\n".join(extra)
            if "{maze_text}" in system_prompt:
                text = text.replace("{", "{{").replace("}", "}}")
            system_prompt = "\n".join([system_prompt, text])
        # If the system prompt includes the `{maze_text}` placeholder, format
        # it with the rendered maze. Otherwise, for text observations append
        # the `INITIAL_MAZE_SECTION` so the maze is present in system-level
        # context for text-only or image+text modes.
        maze = dict(
            observation_text_format=self.config.observation_text_format,
            include_facing=self.config.observation_text_includes_facing,
        )
        if "{maze_text}" in system_prompt:
            system_prompt = system_prompt.format(
                maze_text=render_initial_maze_text(self.task_spec, **maze)
            )
        elif self.config.observation in ("text_only", "image_text"):
            maze_text = render_initial_maze_text(self.task_spec, **maze)
            system_prompt = (
                system_prompt
                + "\n\n"
                + system_templates.INITIAL_MAZE_SECTION.format(maze_text=maze_text)
            )
        return system_prompt, self._build_message(
            state,
            last_feedback,
            transcript,
            stall_remaining=(
                stall_remaining
                if stall_remaining is not None
                else self.config.progress_stall_k
            ),
        )

    def run(
        self,
        agent: Callable[[List[dict]], str],
        *,
        verbose: bool = True,
        maze_path: str | Path | None = None,
        on_query: Callable[[Any], None] | None = None,
    ) -> dict:
        """``on_query(stepper)`` runs at every query boundary, before the model is
        called: the point where the episode so far can be checkpointed. A failure
        in it is logged and never ends the episode."""
        # Lazy import: episode_step imports helpers from this module, so a
        # top-level import here would be circular.
        from interface.episode_step import EpisodeStepper

        stepper = EpisodeStepper(self, verbose=verbose, maze_path=maze_path)
        stepper.start()
        agent_error: str | None = None
        resume_at_query_boundary = False
        while True:
            try:
                # Stepping the environment, drawing the frame and building the
                # prompt can fail too; the queries already paid for must still
                # reach episode.json.
                messages = stepper.next_query()
            except Exception as exc:  # noqa: BLE001 — never lose paid work
                agent_error = f"harness_error:{type(exc).__name__}: {exc}"[:200]
                logger.exception("episode aborted by a harness error")
                applied = sum(1 for r in stepper.transcript if r.get("kind") == "query")
                # next_query reserves an index when it starts building the
                # next prompt. A failure during a move has no reserved index.
                resume_at_query_boundary = (
                    stepper.query_count == applied + 1
                    and stepper.chat_history == "stateless"
                    and not stepper.action_queue and not stepper.primitive_buffer
                )
                stepper.query_count = applied
                break
            if messages is None:
                break
            if on_query is not None:
                try:
                    on_query(stepper)
                except Exception:  # noqa: BLE001 — a checkpoint is a safety net only
                    logger.exception("episode checkpoint failed; the episode continues")
            _reset_agent_usage(agent)
            try:
                if hasattr(agent, "generate"):
                    reply = agent.generate(messages)
                else:
                    # Legacy test doubles: ``__call__(messages) -> str`` plus the
                    # ``last_usage``/``last_thinking`` side-channels. Shim them into a
                    # Reply so the stepper sees one uniform result type.
                    text = agent(messages)
                    reply = Reply(
                        text=text,
                        usage=getattr(agent, "last_usage", None),
                        thinking=getattr(agent, "last_thinking", None),
                    )
                stepper.apply_reply(reply)
            except Exception as exc:  # noqa: BLE001 — never lose paid work
                # Episode artifacts are only written after this method returns
                # and callers (run_pipeline) have no per-episode isolation, so a
                # dead transport used to discard the whole episode. End it here
                # instead: the partial transcript survives and the end_reason
                # says plainly that this is an infra outcome, not a model one.
                # KeyboardInterrupt/SystemExit are BaseException and still
                # propagate — Ctrl-C must stay an interrupt.
                agent_error = f"agent_error:{type(exc).__name__}: {exc}"[:200]
                logger.error("episode aborted by agent error: %s", exc)
                # next_query already reserved this round's index; roll it back so
                # query_count equals the applied-query count.
                stepper.query_count -= 1
                break
        result = stepper.result()
        if resume_at_query_boundary:
            result["resume_at_query_boundary"] = True
        if agent_error is not None:
            result["end_reason"] = agent_error
            result["success"] = False
        return result

    def start_map_blocks(self) -> list[dict]:
        """[map text, map image] opening each request's first user message,
        or [] without a start map."""
        if self.start_map_rgb is None:
            return []
        return [
            {"type": "text", "text": self.prompt.start_map_text()},
            rgb_to_image_block(self.start_map_rgb),
        ]

    def _one_shot_blocks(self, obs) -> list[dict]:
        """The one-shot ICL example blocks (example image + solution), or []."""
        if self.config.in_context_learning == "one_shot":
            from interface.one_shot import one_shot_content_blocks
            return one_shot_content_blocks(
                obs,
                observation_text_format=self.config.observation_text_format,
                include_facing=self.config.observation_text_includes_facing,
            )
        return []

    def _build_message(
        self,
        state,
        last_feedback: str,
        transcript: List[dict],
        with_one_shot: bool = True,
        with_context_history: bool = True,
        stall_remaining: int | None = None,
    ) -> dict:
        obs = self.config.observation
        # "current" disables the in-prompt history sections; multiturn chat
        # passes with_context_history=False because its turns already carry
        # the history and embedding it again duplicates every observation.
        ctx = self.config.context_window if with_context_history else "current"
        n = self.config.context_n
        cache_breakpoints = self.config.prompt_cache and self.config.context_window == "full"
        text_hist_blocks = history_text_blocks(
            obs,
            ctx,
            transcript,
            self.task_spec,
            self.config.max_history_tokens,
            observation_text_format=self.config.observation_text_format,
            include_facing=self.config.observation_text_includes_facing,
            cache_breakpoints=cache_breakpoints,
        )
        obs_text = current_observation_text(
            obs,
            self.task_spec,
            state,
            include_description=self.config.include_current_observation_description,
            include_facing=self.config.observation_text_includes_facing,
            observation_text_format=self.config.observation_text_format,
            stall_remaining=stall_remaining,
        )
        prompt_text = self.prompt.build_user_prompt(
            obs_text,
            "".join(block["text"] for block in text_hist_blocks)
            if text_hist_blocks
            else history_text(
                obs,
                ctx,
                transcript,
                self.task_spec,
                self.config.max_history_tokens,
                n=n,
                observation_text_format=self.config.observation_text_format,
                include_facing=self.config.observation_text_includes_facing,
            ),
            state,
            observation=obs,
            stall_remaining=stall_remaining,
        )
        prompt_question = self.querying.user_prompt_question()
        if prompt_question:
            prompt_text = _replace_current_question(prompt_text, prompt_question)
        if last_feedback.startswith("Could not parse"):
            question = prompt_question or user_templates.NEXT_ACTION_QUESTION
            before, match, after = prompt_text.rpartition(question)
            prompt_text = (
                f"{before}{last_feedback}\n\n{match}{after}"
                if match else f"{prompt_text}\n\n{last_feedback}"
            )
        instruction = self.querying.final_output_instruction()
        if self.config.model_notes:
            notes = last_model_notes(transcript) or user_templates.MODEL_NOTES_NONE
            question = prompt_question or user_templates.NEXT_ACTION_QUESTION
            before, match, after = prompt_text.rpartition(question)
            shown = user_templates.MODEL_NOTES_SHOWN.format(notes=notes)
            prompt_text = f"{before}{shown}\n\n{match}{after}" if match else f"{prompt_text}\n\n{shown}"
            instruction = instruction.replace("FINAL_OUTPUT: <action>", "NOTES: <your notes>\nFINAL_OUTPUT: <action>")
        prompt_text = _append_after_current_question(prompt_text, instruction)
        sections = [prompt_text]
        querying_suffix = self.querying.user_prompt_suffix()
        if querying_suffix:
            sections.append(querying_suffix)
        # image_text alone made Qwen ramble reasoning and never emit FINAL_OUTPUT.
        # Append the format reminder last so it is the final thing the model reads.
        if obs == "image_text":
            sections.append(user_templates.IMAGE_TEXT_ACTION_FORMAT_REMINDER)
        prompt_text = "\n\n".join(sections)
        summary_blocks = leading_summary_blocks(obs, ctx, transcript, self.task_spec)
        hist_blocks = history_content_blocks(
            obs,
            ctx,
            transcript,
            self.config.max_history_tokens,
            n=n,
            cache_breakpoints=cache_breakpoints,
            feedback=self.config.image_history_feedback,
        )
        images = current_image_blocks(obs, self.last_rgb)
        # text_only full history: the history steps as their own blocks, then the
        # current turn, so cache breakpoints can sit on the newest steps.
        split_blocks = _split_off_history(prompt_text, text_hist_blocks)
        prompt_blocks = split_blocks or _expand_current_image_placeholder(prompt_text, images)
        one_shot_blocks = self._one_shot_blocks(obs) if with_one_shot else []
        if one_shot_blocks or summary_blocks or hist_blocks or images or split_blocks:
            return {
                "role": "user",
                "content": one_shot_blocks + summary_blocks + hist_blocks + prompt_blocks,
            }
        return {"role": "user", "content": prompt_text}

    def _result(
        self,
        success: bool,
        state,
        transcript: List[dict],
        query_count: int,
        end_reason: str,
        initial_state: dict,
        maze_path: str | Path | None,
    ) -> dict:
        return {
            "success": success,
            "steps_used": state.step_count,
            "end_reason": end_reason,
            "query_count": query_count,
            "final_state": state_snapshot(state),
            "initial_state": initial_state,
            "transcript": transcript,
            "config": self.config.to_dict(),
            "task_spec": self.task_spec.to_dict(),
            "maze_path": str(maze_path) if maze_path is not None else None,
        }

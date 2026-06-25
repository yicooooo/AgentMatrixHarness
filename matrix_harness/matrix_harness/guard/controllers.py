from __future__ import annotations

from pathlib import Path
from typing import Any

from matrix_harness.core.contracts import GuardMetrics, TaskPackage
from matrix_harness.guard.structured_llm import OpenAIJSONStructuredLLM


class GuardController:
    async def before_turn(self, turn: int) -> tuple[str, bool]:
        return "", False

    async def after_turn(
        self,
        *,
        turn: int,
        assistant_text: str,
        tool_results: list[dict[str, Any]],
        runtime_signals: list[dict[str, str]],
        finish_attempt: dict[str, Any] | None,
    ) -> None:
        return None

    def save(self, output_dir: Path) -> None:
        return None

    def metrics(self) -> GuardMetrics | None:
        return None


class NoopGuardController(GuardController):
    pass


def _safe_task_metadata(task: TaskPackage) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "task_id": task.task_id,
        "dataset": task.dataset,
    }
    for key in ("question_id", "title", "attachment_filenames", "sector", "occupation"):
        if key in task.metadata:
            metadata[key] = task.metadata[key]
    return metadata


class SemanticGuardController(GuardController):
    def __init__(self, session: Any) -> None:
        self.session = session
        self.checkpoint_patches = 0
        self.delta_patches = 0

    @classmethod
    async def create(
        cls,
        task: TaskPackage,
        *,
        max_turns: int,
        model: str,
        api_key: str | None,
        base_url: str | None,
        max_output_tokens: int | None,
    ) -> "SemanticGuardController":
        from task_semantic_guard import GuardPolicy, LLMAuditor, LLMExtractor, LLMPlanner, SemanticGuardSession, TaskSpec

        llm = OpenAIJSONStructuredLLM(
            model=model,
            api_key=api_key,
            base_url=base_url,
            max_output_tokens=max_output_tokens,
        )
        session = await SemanticGuardSession.create(
            TaskSpec(
                description=task.prompt,
                uploaded_files=task.uploaded_file_names,
                max_turns=max_turns,
                metadata=_safe_task_metadata(task),
            ),
            planner=LLMPlanner(llm),
            extractor=LLMExtractor(llm),
            auditor=LLMAuditor(llm),
            policy=GuardPolicy(
                extractor_frequency="every_turn",
                auditor_frequency="on_state_change",
                injection_mode="delta",
                checkpoint_every_n_turns=8,
                max_rule_retries_per_phase=3,
            ),
        )
        return cls(session)

    async def before_turn(self, turn: int) -> tuple[str, bool]:
        patch = self.session.before_turn(turn)
        if patch.text:
            if patch.checkpoint:
                self.checkpoint_patches += 1
            else:
                self.delta_patches += 1
        return patch.text, patch.checkpoint

    async def after_turn(
        self,
        *,
        turn: int,
        assistant_text: str,
        tool_results: list[dict[str, Any]],
        runtime_signals: list[dict[str, str]],
        finish_attempt: dict[str, Any] | None,
    ) -> None:
        from task_semantic_guard import RuntimeSignal, ToolResultEvent, TurnObservation

        observation = TurnObservation(
            turn_index=turn,
            assistant_text=assistant_text,
            tool_results=[
                ToolResultEvent(
                    tool_name=str(item.get("tool_name") or "unknown_tool"),
                    content=str(item.get("content") or ""),
                    success=item.get("success"),
                    metadata=dict(item.get("metadata") or {}),
                )
                for item in tool_results
            ],
            runtime_signals=[
                RuntimeSignal(
                    name=str(item.get("name")),
                    value=item.get("value"),
                    source=str(item.get("source", "runtime")),
                    reason=str(item.get("reason", "")),
                )
                for item in runtime_signals
            ],
            finish_attempt=finish_attempt,
        )
        await self.session.after_turn(observation)

    def save(self, output_dir: Path) -> None:
        from task_semantic_guard import save_store

        save_store(self.session.store, output_dir / "semantic_state.json")

    def metrics(self) -> GuardMetrics:
        planned = self.session.store.planned_variables
        progress_items = [progress for progress_map in planned.values() for progress in progress_map.values()]
        mutations = self.session.store.mutation_log
        return GuardMetrics(
            state_variables=len(self.session.store.state_dict),
            planned_total=len(progress_items),
            planned_satisfied=sum(1 for progress in progress_items if progress.status == "satisfied"),
            evidence_records=len(self.session.store.evidence_ledger),
            repair_requests=self.session.store.repair_request_count,
            stale_events=sum(1 for mutation in mutations if mutation.kind == "stale"),
            rollback_events=self.session.store.rollback_event_count,
            circuit_breaker_events=self.session.store.circuit_breaker_count,
            checkpoint_patches=self.checkpoint_patches,
            delta_patches=self.delta_patches,
        )

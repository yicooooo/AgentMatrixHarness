from __future__ import annotations

from .decision import DecisionEngine
from .policies import GuardPolicy
from .renderer import PromptRenderer
from .schemas import (
    ExtractorArtifact,
    FindingArtifact,
    PlanArtifact,
    PromptPatch,
    RuntimeSignal,
    TaskSpec,
    ToolResultEvent,
    TurnObservation,
    TurnResult,
)
from .services import AuditorService, ExtractorService, FallbackPlanner, NoopAuditor, NoopExtractor, PlannerService
from .state_store import SemanticStateStore
from .validators import score_candidate_name


class SemanticGuardSession:
    """Main framework-neutral API for semantic-state task control."""

    def __init__(
        self,
        *,
        task: TaskSpec,
        plan: PlanArtifact,
        extractor: ExtractorService | None = None,
        auditor: AuditorService | None = None,
        policy: GuardPolicy | None = None,
        renderer: PromptRenderer | None = None,
    ) -> None:
        self.task = task
        self.plan = plan
        self.policy = policy or GuardPolicy()
        self.store = SemanticStateStore(plan)
        self.extractor = extractor or NoopExtractor()
        self.auditor = auditor or NoopAuditor()
        self.renderer = renderer or PromptRenderer()
        self.decision_engine = DecisionEngine(self.policy)
        self.last_prompt_version = -1
        self.last_prompt_phase: str | None = None
        self.has_sent_checkpoint = False
        self._record_initial_env_state()

    @classmethod
    async def create(
        cls,
        task: TaskSpec,
        *,
        planner: PlannerService | None = None,
        extractor: ExtractorService | None = None,
        auditor: AuditorService | None = None,
        policy: GuardPolicy | None = None,
    ) -> "SemanticGuardSession":
        plan = await (planner or FallbackPlanner()).plan(task)
        return cls(
            task=task,
            plan=plan,
            extractor=extractor,
            auditor=auditor,
            policy=policy,
        )

    @classmethod
    def from_plan(
        cls,
        *,
        task: TaskSpec,
        plan: PlanArtifact,
        extractor: ExtractorService | None = None,
        auditor: AuditorService | None = None,
        policy: GuardPolicy | None = None,
    ) -> "SemanticGuardSession":
        return cls(
            task=task,
            plan=plan,
            extractor=extractor,
            auditor=auditor,
            policy=policy,
        )

    def before_turn(self, turn_index: int, *, force_checkpoint: bool = False) -> PromptPatch:
        self.store.snapshot_turn(turn_index)
        in_finalization = self._is_finalization_phase(turn_index)
        if in_finalization and self.policy.suppress_repairs_during_finalization:
            self.store.clear_pending_prompt_items()
        current_phase, _used, _remaining = self.store.get_phase_for_turn(turn_index)
        phase_changed = self.last_prompt_phase is not None and current_phase.name != self.last_prompt_phase
        should_checkpoint = (
            force_checkpoint
            or not self.has_sent_checkpoint
            or self.policy.injection_mode == "checkpoint_every_turn"
            or self._checkpoint_due(turn_index)
        )
        if should_checkpoint:
            patch = self.renderer.render_checkpoint(self.store, turn_index=turn_index)
            self.has_sent_checkpoint = True
        else:
            patch = self.renderer.render_delta(
                self.store,
                turn_index=turn_index,
                from_version=max(self.last_prompt_version, 0),
                force_phase=phase_changed,
            )
        self.last_prompt_version = patch.to_version
        self.last_prompt_phase = current_phase.name
        if patch.text:
            self.store.clear_pending_prompt_items()
        if in_finalization:
            patch = self._with_finalization_directive(patch, turn_index=turn_index)
        return patch

    async def after_turn(self, observation: TurnObservation) -> TurnResult:
        start_version = self.store.version
        for signal in observation.runtime_signals:
            self._record_runtime_signal(signal, turn_index=observation.turn_index)

        if observation.finish_attempt is not None:
            self._record_finish_attempt(observation.finish_attempt, turn_index=observation.turn_index)

        for index, tool_result in enumerate(observation.tool_results, start=1):
            self.store.record_evidence(
                turn=observation.turn_index,
                source=tool_result.tool_name,
                kind="tool_result",
                content=tool_result.content,
                success=tool_result.success,
                metadata={**tool_result.metadata, "index": index},
            )

        disputes = self.store.parse_disputes(observation.assistant_text)
        dispute_decision = self.decision_engine.handle_disputes(
            self.store,
            disputes,
            turn_index=observation.turn_index,
        ) if disputes else None

        explicit_updates = self.store.parse_state_update(observation.assistant_text)
        agent_was_silent = not explicit_updates
        if explicit_updates:
            self.store.apply_updates(
                explicit_updates,
                written_turn=observation.turn_index,
                confidence="agent",
            )

        if self._should_run_extractor(observation.turn_index, agent_was_silent=agent_was_silent):
            extractor_artifact = await self.extractor.extract(observation, self.store)
            self._register_extractor_artifact(extractor_artifact, turn_index=observation.turn_index)

        audit_start_version = self.store.version
        if self._should_run_auditor(observation.turn_index, changed_since=start_version):
            finding_artifact = await self.auditor.audit(observation, self.store)
        else:
            finding_artifact = FindingArtifact()

        decision = self.decision_engine.handle_findings(
            self.store,
            finding_artifact,
            turn_index=observation.turn_index,
        )
        if dispute_decision is not None and dispute_decision.action != "none":
            decision.notes.extend(dispute_decision.notes)
            if decision.action in {"none", "continue"}:
                decision.action = dispute_decision.action
                decision.rollback_turn = dispute_decision.rollback_turn

        delta = self.store.delta_since(start_version)
        if audit_start_version != self.store.version:
            delta.to_version = self.store.version
        return TurnResult(state_delta=delta, decision=decision)

    def _with_finalization_directive(self, patch: PromptPatch, *, turn_index: int) -> PromptPatch:
        turns_remaining = max(0, self.task.max_turns - turn_index + 1)
        directive = self.renderer.render_finalization_directive(
            self.store,
            turn_index=turn_index,
            turns_remaining=turns_remaining,
        )
        text = "\n".join(part for part in (patch.text, directive) if part).strip()
        return PromptPatch(
            text=text,
            from_version=patch.from_version,
            to_version=patch.to_version,
            checkpoint=patch.checkpoint,
            metadata={**patch.metadata, "finalization_phase": True, "turns_remaining": turns_remaining},
        )

    def _is_finalization_phase(self, turn_index: int) -> bool:
        turns_remaining = self.task.max_turns - turn_index + 1
        deadline_active = (
            self.policy.finalization_turns > 0
            and self.task.max_turns > self.policy.finalization_turns
            and turns_remaining <= self.policy.finalization_turns
        )
        if deadline_active:
            return True
        return self.policy.finalization_on_generated_deliverable and self._has_generated_deliverable_candidate()

    def _has_generated_deliverable_candidate(self) -> bool:
        generated_files = self._env_path_list("env.generated_files")
        if not generated_files:
            return False
        uploaded_names = {str(path).split("/")[-1] for path in self.task.uploaded_files}
        expected_stems = []
        for deliverable in self.store.plan.deliverables:
            expected_stems.extend([deliverable.name, *deliverable.expected_paths])
        for path in generated_files:
            if score_candidate_name(
                str(path),
                input_names=uploaded_names,
                expected_stems=expected_stems,
                deliverables=self.store.plan.deliverables,
            ) is not None:
                return True
        return False

    def _env_path_list(self, env_name: str) -> list[str]:
        entry = self.store.state_dict.get(env_name)
        if entry is None or entry.category != "env_state":
            return []
        import json
        try:
            parsed = json.loads(entry.value)
        except json.JSONDecodeError:
            parsed = entry.value
        if isinstance(parsed, dict) and isinstance(parsed.get("paths"), list):
            return [str(path) for path in parsed["paths"]]
        if isinstance(parsed, list):
            return [str(path) for path in parsed]
        return []

    def export_state_json(self) -> str:
        return self.store.serialize_persistent_state()

    def _record_initial_env_state(self) -> None:
        self.store.record_runtime_env_states(
            {
                "env.uploaded_files": self.task.uploaded_files,
                "env.max_turns": self.task.max_turns,
                "env.task_metadata": self.task.metadata,
            },
            written_turn=0,
            source="runtime",
            reason="session initialized",
        )

    def _record_runtime_signal(self, signal: RuntimeSignal, *, turn_index: int) -> None:
        self.store.record_runtime_env_state(
            signal.name,
            signal.value,
            written_turn=turn_index,
            source=signal.source,
            reason=signal.reason,
        )

    def _record_finish_attempt(self, finish_attempt: dict[str, object], *, turn_index: int) -> None:
        normalized = self._normalize_finish_attempt(finish_attempt)
        self.store.record_evidence(
            turn=turn_index,
            source="finish_tool",
            kind="finish_validation",
            content=str(normalized),
            success=normalized.get("status") == "validated",
            metadata=dict(normalized),
        )
        self.store.record_runtime_env_states(
            {
                "env.finish_status": normalized,
                "env.finish.reported_paths": normalized.get("reported_paths", []),
                "env.finish.validated_paths": normalized.get("validated_paths", []),
                "env.finish.missing_paths": normalized.get("missing_paths", []),
            },
            written_turn=turn_index,
            source="finish_tool",
            reason="finish validation",
        )

    def _normalize_finish_attempt(self, finish_attempt: dict[str, object]) -> dict[str, object]:
        normalized = dict(finish_attempt)
        validated_paths = self._string_list(
            normalized.get("validated_paths")
            if "validated_paths" in normalized
            else normalized.get("saved_files")
        )
        missing_paths = self._string_list(
            normalized.get("missing_paths")
            if "missing_paths" in normalized
            else normalized.get("missing_files")
        )
        reported_paths = self._string_list(
            normalized.get("reported_paths")
            if "reported_paths" in normalized
            else normalized.get("paths")
        )
        if not reported_paths:
            reported_paths = validated_paths + missing_paths
        status = str(normalized.get("status") or "").lower()
        if not status:
            if normalized.get("finished") is True or validated_paths:
                status = "validated"
            elif normalized.get("finished") is False or missing_paths:
                status = "failed"
            else:
                status = "unknown"
        normalized.update(
            {
                "status": status,
                "reported_paths": reported_paths,
                "validated_paths": validated_paths,
                "missing_paths": missing_paths,
                "finished": status == "validated" or normalized.get("finished") is True,
                "saved_files": validated_paths,
                "missing_files": missing_paths,
            }
        )
        return normalized

    def _string_list(self, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, (list, tuple, set)):
            return [str(item) for item in value]
        return [str(value)]

    def _register_extractor_artifact(self, artifact: ExtractorArtifact, *, turn_index: int) -> None:
        if not artifact.variables:
            return
        self.store.apply_updates(
            artifact.variables,
            written_turn=turn_index,
            confidence="extractor",
        )

    def _should_run_extractor(self, turn_index: int, *, agent_was_silent: bool) -> bool:
        if self._is_finalization_phase(turn_index) and self.policy.disable_extractor_during_finalization:
            return False
        freq = self.policy.extractor_frequency
        if freq == "never":
            return False
        if freq == "every_turn":
            return True
        if freq == "every_3_turns":
            return turn_index % 3 == 0
        if freq == "only_when_agent_silent":
            return agent_was_silent
        return False

    def _should_run_auditor(self, turn_index: int, *, changed_since: int) -> bool:
        if self._is_finalization_phase(turn_index) and self.policy.disable_auditor_during_finalization:
            return False
        freq = self.policy.auditor_frequency
        if freq == "never":
            return False
        if freq == "every_turn":
            return True
        if freq == "every_3_turns":
            return turn_index % 3 == 0
        if freq == "on_state_change":
            return self.store.version > changed_since
        return False

    def _checkpoint_due(self, turn_index: int) -> bool:
        if self.policy.checkpoint_every_n_turns is None:
            return False
        if self.policy.checkpoint_every_n_turns <= 0:
            return False
        return turn_index > 1 and turn_index % self.policy.checkpoint_every_n_turns == 0

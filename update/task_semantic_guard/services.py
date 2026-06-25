from __future__ import annotations

import json
from typing import Any, Mapping, Protocol

from .schemas import (
    DeliverableSpec,
    ExtractorArtifact,
    Finding,
    FindingArtifact,
    PlanArtifact,
    PlannedPhase,
    RuleSpec,
    SemanticVariable,
    TaskSpec,
    TurnObservation,
)
from .state_store import SemanticStateStore


class StructuredLLM(Protocol):
    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
    ) -> Mapping[str, Any]:
        """Return a parsed JSON object for a structured helper call."""


class PlannerService(Protocol):
    async def plan(self, task: TaskSpec) -> PlanArtifact:
        """Build a structured task plan before execution."""


class ExtractorService(Protocol):
    async def extract(self, observation: TurnObservation, store: SemanticStateStore) -> ExtractorArtifact:
        """Extract missed stable variables from assistant/tool evidence."""


class AuditorService(Protocol):
    async def audit(self, observation: TurnObservation, store: SemanticStateStore) -> FindingArtifact:
        """Find rule, state, and goal inconsistencies."""


class FallbackPlanner:
    async def plan(self, task: TaskSpec) -> PlanArtifact:
        return SemanticStateStore.fallback_plan(task)


class NoopExtractor:
    async def extract(self, observation: TurnObservation, store: SemanticStateStore) -> ExtractorArtifact:
        return ExtractorArtifact()


class NoopAuditor:
    async def audit(self, observation: TurnObservation, store: SemanticStateStore) -> FindingArtifact:
        return FindingArtifact()


class LLMPlanner:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    async def plan(self, task: TaskSpec) -> PlanArtifact:
        payload = await self.llm.complete_json(
            system_prompt=(
                "You are a pre-run planner for a long-horizon task agent. "
                "You can read only the user task and uploaded file names. "
                "Return JSON with task_understanding, deliverables, phases, "
                "total_turn_budget, key_rules, and risk_flags. For each deliverable, extract "
                "the expected final filename/path, extension, required sheets/forms/sections/columns, "
                "key fields/amounts/dates, and negative constraints when the task states them."
            ),
            user_prompt=(
                f"Task description:\n{task.description}\n\n"
                f"Uploaded files:\n{json.dumps(task.uploaded_files, ensure_ascii=True)}\n\n"
                f"Maximum turns: {task.max_turns}\n"
                "Use a minimal predictable variable set for each phase. Make the deliverable contract "
                "judge-visible: include exact output names/extensions, workbook sheets, PDF/forms, ZIP contents, "
                "required columns/line items/fields, and any must-not conditions."
            ),
            schema_name="PlanArtifact",
        )
        try:
            return _plan_from_mapping(payload)
        except Exception:
            return SemanticStateStore.fallback_plan(task)


class LLMExtractor:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    async def extract(self, observation: TurnObservation, store: SemanticStateStore) -> ExtractorArtifact:
        payload = await self.llm.complete_json(
            system_prompt=(
                "You are a semantic-state extractor. Return JSON with key `variables`. "
                "Extract stable facts or intermediate results that are present in the assistant reply "
                "or tool evidence but missing from semantic state. Do not repeat known variables unless "
                "a correction is clearly required."
            ),
            user_prompt=(
                f"Turn: {observation.turn_index}\n\n"
                f"Known state:\n{store.serialize_persistent_state()}\n\n"
                f"Assistant text:\n{observation.assistant_text}\n\n"
                f"Tool results:\n{json.dumps([item.__dict__ for item in observation.tool_results], ensure_ascii=True)}"
            ),
            schema_name="ExtractorArtifact",
        )
        variables = [_semantic_variable_from_mapping(item) for item in payload.get("variables", []) if isinstance(item, Mapping)]
        return ExtractorArtifact(variables=variables)


class LLMAuditor:
    def __init__(self, llm: StructuredLLM) -> None:
        self.llm = llm

    async def audit(self, observation: TurnObservation, store: SemanticStateStore) -> FindingArtifact:
        payload = await self.llm.complete_json(
            system_prompt=(
                "You are a semantic-state rule auditor. Return JSON with key `findings`. "
                "Each finding must explain expected, actual, why_it_is_wrong, and repair_instruction. "
                "Prefer targeted_repair unless the state must be rolled back."
            ),
            user_prompt=(
                f"Turn: {observation.turn_index}\n\n"
                f"Current persistent state:\n{store.serialize_persistent_state()}\n\n"
                f"Assistant text:\n{observation.assistant_text}\n\n"
                f"Tool results:\n{json.dumps([item.__dict__ for item in observation.tool_results], ensure_ascii=True)}"
            ),
            schema_name="FindingArtifact",
        )
        findings = [_finding_from_mapping(item) for item in payload.get("findings", []) if isinstance(item, Mapping)]
        return FindingArtifact(findings=findings)


def _plan_from_mapping(payload: Mapping[str, Any]) -> PlanArtifact:
    phases = [
        PlannedPhase(
            name=str(item.get("name", "phase")),
            goal=str(item.get("goal", "")),
            turn_budget=int(item.get("turn_budget", 1) or 1),
            variables_to_extract=[str(value) for value in item.get("variables_to_extract", [])],
        )
        for item in payload.get("phases", [])
        if isinstance(item, Mapping)
    ]
    if not phases:
        raise ValueError("Plan has no phases.")
    deliverables = [
        DeliverableSpec(
            name=str(item.get("name", "")),
            format=str(item.get("format", "unknown")),
            constraints=_string_list(item.get("constraints", [])),
            expected_paths=_string_list(item.get("expected_paths", item.get("paths", []))),
            required_extensions=_string_list(item.get("required_extensions", item.get("extensions", []))),
            required_elements=_string_list(item.get("required_elements", item.get("required_sections", []))),
            key_fields=_string_list(item.get("key_fields", [])),
            negative_constraints=_string_list(item.get("negative_constraints", [])),
        )
        for item in payload.get("deliverables", [])
        if isinstance(item, Mapping)
    ]
    rules = [
        RuleSpec(
            rule_id=str(item.get("rule_id", "")),
            category=str(item.get("category", "")),
            text=str(item.get("text", "")),
            resolution_strategy=str(item.get("resolution_strategy", "targeted_repair")),
        )
        for item in payload.get("key_rules", [])
        if isinstance(item, Mapping)
    ]
    return PlanArtifact(
        task_understanding=str(payload.get("task_understanding", "")),
        deliverables=deliverables,
        phases=phases,
        total_turn_budget=int(payload.get("total_turn_budget", sum(phase.turn_budget for phase in phases)) or 1),
        key_rules=rules,
        risk_flags=[str(value) for value in payload.get("risk_flags", [])],
    )


def _string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value if str(item).strip()]
    if value is None:
        return []
    return [str(value)] if str(value).strip() else []

def _semantic_variable_from_mapping(payload: Mapping[str, Any]) -> SemanticVariable:
    return SemanticVariable(
        name=str(payload.get("name", "")),
        value=str(payload.get("value", "")),
        category=str(payload.get("category", "intermediate_result")),
        source=str(payload.get("source", "extractor")),
        update_mode=str(payload.get("update_mode", "initial")),
        reason=payload.get("reason"),
        derived_from=[str(value) for value in payload.get("derived_from", [])],
        evidence_refs=[str(value) for value in payload.get("evidence_refs", [])],
        matched_planned_variable_id=payload.get("matched_planned_variable_id"),
    )


def _finding_from_mapping(payload: Mapping[str, Any]) -> Finding:
    suggested_fix = [
        _semantic_variable_from_mapping(item)
        for item in payload.get("suggested_fix", [])
        if isinstance(item, Mapping)
    ]
    return Finding(
        finding_id=str(payload.get("finding_id", "finding")),
        rule_id=str(payload.get("rule_id", "unknown_rule")),
        severity=str(payload.get("severity", "soft")),
        problem_type=str(payload.get("problem_type", "unknown")),
        expected=str(payload.get("expected", "")),
        actual=str(payload.get("actual", "")),
        why_it_is_wrong=str(payload.get("why_it_is_wrong", "")),
        repair_instruction=str(payload.get("repair_instruction", "")),
        resolution_strategy=str(payload.get("resolution_strategy", "follow_rule")),
        evidence_refs=[str(value) for value in payload.get("evidence_refs", [])],
        affected_variables=[str(value) for value in payload.get("affected_variables", [])],
        stale_dependents=[str(value) for value in payload.get("stale_dependents", [])],
        rollback_turn=payload.get("rollback_turn"),
        suggested_fix=suggested_fix,
        dispute_allowed=bool(payload.get("dispute_allowed", True)),
    )

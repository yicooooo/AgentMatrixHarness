from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from .schemas import (
    DeliverableSpec,
    EvidenceRecord,
    PlanArtifact,
    PlannedPhase,
    PlannedVariableProgress,
    PlannedVariableSpec,
    RepairRequest,
    RuleSpec,
    StateEntry,
    StateMutation,
)
from .state_store import SemanticStateStore


def save_store(store: SemanticStateStore, path: str | Path) -> None:
    Path(path).write_text(store.serialize_persistent_state(), encoding="utf-8")


def load_store(path: str | Path) -> SemanticStateStore:
    return store_from_json(Path(path).read_text(encoding="utf-8"))


def store_from_json(payload: str) -> SemanticStateStore:
    data = json.loads(payload)
    plan = _plan_from_dict(data["plan"])
    store = SemanticStateStore(plan)
    store.version = int(data.get("version", 0))
    store.active_rules = [_rule_from_dict(item) for item in data.get("active_rules", [])]
    store.planned_variables = {
        phase_name: {
            name: _progress_from_dict(progress_data)
            for name, progress_data in progress_map.items()
        }
        for phase_name, progress_map in data.get("planned_variables", {}).items()
    }
    store.discovered_variables = set(data.get("discovered_variables", []))
    store.state_dict = {
        name: _entry_from_dict(entry_data)
        for name, entry_data in data.get("state_dict", {}).items()
    }
    store.evidence_ledger = [_evidence_from_dict(item) for item in data.get("evidence_ledger", [])]
    store.mutation_log = [_mutation_from_dict(item) for item in data.get("mutation_log", [])]
    store.rule_retry_counter = dict(data.get("rule_retry_counter", {}))
    store.unresolvable_rules = set(data.get("unresolvable_rules", []))
    store.repair_request_count = int(data.get("repair_request_count", len(data.get("pending_repairs", []))))
    store.rollback_event_count = int(data.get("rollback_event_count", 0))
    store.rollback_failed_count = int(data.get("rollback_failed_count", 0))
    store.circuit_breaker_count = int(data.get("circuit_breaker_count", len(store.unresolvable_rules)))
    store.pending_notices = list(data.get("pending_notices", []))
    store.pending_repairs = [_repair_from_dict(item) for item in data.get("pending_repairs", [])]
    return store


def _plan_from_dict(data: Mapping[str, Any]) -> PlanArtifact:
    return PlanArtifact(
        task_understanding=str(data.get("task_understanding", "")),
        deliverables=[_deliverable_from_dict(item) for item in data.get("deliverables", [])],
        phases=[_phase_from_dict(item) for item in data.get("phases", [])],
        total_turn_budget=int(data.get("total_turn_budget", 1)),
        key_rules=[_rule_from_dict(item) for item in data.get("key_rules", [])],
        risk_flags=[str(item) for item in data.get("risk_flags", [])],
    )


def _deliverable_from_dict(data: Mapping[str, Any]) -> DeliverableSpec:
    return DeliverableSpec(
        name=str(data.get("name", "")),
        format=str(data.get("format", "unknown")),
        constraints=[str(item) for item in data.get("constraints", [])],
        expected_paths=[str(item) for item in data.get("expected_paths", [])],
        required_extensions=[str(item) for item in data.get("required_extensions", [])],
        required_elements=[str(item) for item in data.get("required_elements", [])],
        key_fields=[str(item) for item in data.get("key_fields", [])],
        negative_constraints=[str(item) for item in data.get("negative_constraints", [])],
    )


def _phase_from_dict(data: Mapping[str, Any]) -> PlannedPhase:
    return PlannedPhase(
        name=str(data.get("name", "phase")),
        goal=str(data.get("goal", "")),
        turn_budget=int(data.get("turn_budget", 1)),
        variables_to_extract=[str(item) for item in data.get("variables_to_extract", [])],
    )


def _rule_from_dict(data: Mapping[str, Any]) -> RuleSpec:
    return RuleSpec(
        rule_id=str(data.get("rule_id", "")),
        category=str(data.get("category", "")),
        text=str(data.get("text", "")),
        resolution_strategy=str(data.get("resolution_strategy", "targeted_repair")),
    )


def _progress_from_dict(data: Mapping[str, Any]) -> PlannedVariableProgress:
    spec_data = data.get("spec", {})
    progress = PlannedVariableProgress(
        spec=PlannedVariableSpec(
            id=str(spec_data.get("id", "")),
            canonical_name=str(spec_data.get("canonical_name", "")),
            description=str(spec_data.get("description", "")),
            category=str(spec_data.get("category", "intermediate_result")),
            value_type=str(spec_data.get("value_type", "text")),
            required=bool(spec_data.get("required", True)),
            aliases=[str(item) for item in spec_data.get("aliases", [])],
            completion_policy=str(spec_data.get("completion_policy", "state_only")),
            evidence_policy=str(spec_data.get("evidence_policy", "optional")),
        ),
        status=str(data.get("status", "pending")),
        bound_state_variables=[str(item) for item in data.get("bound_state_variables", [])],
        evidence_refs=[str(item) for item in data.get("evidence_refs", [])],
        reason=data.get("reason"),
        updated_turn=data.get("updated_turn"),
        updated_version=int(data.get("updated_version", 0)),
    )
    return progress


def _entry_from_dict(data: Mapping[str, Any]) -> StateEntry:
    return StateEntry(
        name=str(data.get("name", "")),
        value=str(data.get("value", "")),
        category=str(data.get("category", "intermediate_result")),
        source=str(data.get("source", "")),
        confidence=str(data.get("confidence", "unknown")),
        written_turn=int(data.get("written_turn", 0)),
        version=int(data.get("version", 0)),
        update_mode=str(data.get("update_mode", "initial")),
        reason=data.get("reason"),
        stale=bool(data.get("stale", False)),
        status=str(data.get("status", "active")),
        value_history=[str(item) for item in data.get("value_history", [])],
        derived_from=[str(item) for item in data.get("derived_from", [])],
        evidence_refs=[str(item) for item in data.get("evidence_refs", [])],
        matched_planned_variable_id=data.get("matched_planned_variable_id"),
    )


def _evidence_from_dict(data: Mapping[str, Any]) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=str(data.get("evidence_id", "")),
        turn=int(data.get("turn", 0)),
        source=str(data.get("source", "")),
        kind=str(data.get("kind", "")),
        content_excerpt=str(data.get("content_excerpt", "")),
        version=int(data.get("version", 0)),
        success=data.get("success"),
        metadata=dict(data.get("metadata", {})),
    )


def _mutation_from_dict(data: Mapping[str, Any]) -> StateMutation:
    return StateMutation(
        version=int(data.get("version", 0)),
        turn=int(data.get("turn", 0)),
        kind=str(data.get("kind", "")),
        name=str(data.get("name", "")),
        before=data.get("before"),
        after=data.get("after"),
        reason=data.get("reason"),
    )


def _repair_from_dict(data: Mapping[str, Any]) -> RepairRequest:
    return RepairRequest(
        repair_id=str(data.get("repair_id", "")),
        rule_id=str(data.get("rule_id", "")),
        severity=str(data.get("severity", "")),
        problem_type=str(data.get("problem_type", "")),
        expected=str(data.get("expected", "")),
        actual=str(data.get("actual", "")),
        diagnosis=str(data.get("diagnosis", "")),
        repair_instruction=str(data.get("repair_instruction", "")),
        evidence_refs=[str(item) for item in data.get("evidence_refs", [])],
        affected_variables=[str(item) for item in data.get("affected_variables", [])],
        stale_dependents=[str(item) for item in data.get("stale_dependents", [])],
        rollback_turn=data.get("rollback_turn"),
        dispute_allowed=bool(data.get("dispute_allowed", True)),
    )

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Literal


StateCategory = Literal["data_fact", "task_constraint", "intermediate_result", "env_state"]
Confidence = Literal[
    "agent",
    "extractor",
    "runtime_verified",
    "overridden_by_enforcer",
    "unknown",
]
ResolutionStrategy = Literal["auto_patch", "targeted_repair", "rollback", "follow_rule"]
DecisionAction = Literal["continue", "auto_patch", "targeted_repair", "rollback", "circuit_breaker", "none"]


@dataclass
class TaskSpec:
    description: str
    uploaded_files: list[str] = field(default_factory=list)
    max_turns: int = 30
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RuleSpec:
    rule_id: str
    category: str
    text: str
    resolution_strategy: ResolutionStrategy = "targeted_repair"


@dataclass
class DeliverableSpec:
    name: str
    format: str = "unknown"
    constraints: list[str] = field(default_factory=list)
    expected_paths: list[str] = field(default_factory=list)
    required_extensions: list[str] = field(default_factory=list)
    required_elements: list[str] = field(default_factory=list)
    key_fields: list[str] = field(default_factory=list)
    negative_constraints: list[str] = field(default_factory=list)


@dataclass
class PlannedPhase:
    name: str
    goal: str
    turn_budget: int
    variables_to_extract: list[str] = field(default_factory=list)


@dataclass
class PlanArtifact:
    task_understanding: str
    phases: list[PlannedPhase]
    total_turn_budget: int
    deliverables: list[DeliverableSpec] = field(default_factory=list)
    key_rules: list[RuleSpec] = field(default_factory=list)
    risk_flags: list[str] = field(default_factory=list)


@dataclass
class PlannedVariableSpec:
    id: str
    canonical_name: str
    description: str
    category: str = "intermediate_result"
    value_type: str = "text"
    required: bool = True
    aliases: list[str] = field(default_factory=list)
    completion_policy: str = "state_only"
    evidence_policy: str = "optional"


@dataclass
class PlannedVariableProgress:
    spec: PlannedVariableSpec
    status: str = "pending"
    bound_state_variables: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    reason: str | None = None
    updated_turn: int | None = None
    updated_version: int = 0

    @property
    def satisfied(self) -> bool:
        return self.status == "satisfied"


@dataclass
class EvidenceRecord:
    evidence_id: str
    turn: int
    source: str
    kind: str
    content_excerpt: str
    version: int
    success: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SemanticVariable:
    name: str
    value: str
    category: str = "intermediate_result"
    source: str = "agent"
    update_mode: str = "initial"
    reason: str | None = None
    derived_from: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    matched_planned_variable_id: str | None = None


@dataclass
class ExtractorArtifact:
    variables: list[SemanticVariable] = field(default_factory=list)


@dataclass
class Finding:
    finding_id: str
    rule_id: str
    severity: str
    problem_type: str
    expected: str
    actual: str
    why_it_is_wrong: str
    repair_instruction: str
    resolution_strategy: ResolutionStrategy = "follow_rule"
    evidence_refs: list[str] = field(default_factory=list)
    affected_variables: list[str] = field(default_factory=list)
    stale_dependents: list[str] = field(default_factory=list)
    rollback_turn: int | None = None
    suggested_fix: list[SemanticVariable] = field(default_factory=list)
    dispute_allowed: bool = True


@dataclass
class FindingArtifact:
    findings: list[Finding] = field(default_factory=list)


@dataclass
class RepairRequest:
    repair_id: str
    rule_id: str
    severity: str
    problem_type: str
    expected: str
    actual: str
    diagnosis: str
    repair_instruction: str
    evidence_refs: list[str] = field(default_factory=list)
    affected_variables: list[str] = field(default_factory=list)
    stale_dependents: list[str] = field(default_factory=list)
    rollback_turn: int | None = None
    dispute_allowed: bool = True


@dataclass
class StateEntry:
    name: str
    value: str
    category: str
    source: str
    confidence: str
    written_turn: int
    version: int
    update_mode: str = "initial"
    reason: str | None = None
    stale: bool = False
    status: str = "active"
    value_history: list[str] = field(default_factory=list)
    derived_from: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    matched_planned_variable_id: str | None = None


@dataclass
class StateMutation:
    version: int
    turn: int
    kind: str
    name: str
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
    reason: str | None = None


@dataclass
class StateDelta:
    from_version: int
    to_version: int
    mutations: list[StateMutation] = field(default_factory=list)
    evidence: list[EvidenceRecord] = field(default_factory=list)
    progress_updates: list[PlannedVariableProgress] = field(default_factory=list)
    repair_requests: list[RepairRequest] = field(default_factory=list)


@dataclass
class RuntimeSignal:
    name: str
    value: Any
    source: str = "runtime"
    reason: str | None = None


@dataclass
class ToolResultEvent:
    tool_name: str
    content: str
    success: bool | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TurnObservation:
    turn_index: int
    assistant_text: str
    tool_results: list[ToolResultEvent] = field(default_factory=list)
    runtime_signals: list[RuntimeSignal] = field(default_factory=list)
    finish_attempt: dict[str, Any] | None = None


@dataclass
class PromptPatch:
    text: str
    from_version: int
    to_version: int
    checkpoint: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ControlDecision:
    action: DecisionAction = "none"
    findings: list[Finding] = field(default_factory=list)
    repair_requests: list[RepairRequest] = field(default_factory=list)
    applied_patches: list[SemanticVariable] = field(default_factory=list)
    rollback_turn: int | None = None
    notes: list[str] = field(default_factory=list)


@dataclass
class TurnResult:
    state_delta: StateDelta
    decision: ControlDecision


def to_dict(value: Any) -> Any:
    if is_dataclass(value):
        return {key: to_dict(item) for key, item in asdict(value).items()}
    if isinstance(value, list):
        return [to_dict(item) for item in value]
    if isinstance(value, dict):
        return {key: to_dict(item) for key, item in value.items()}
    return value

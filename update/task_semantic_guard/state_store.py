from __future__ import annotations

import copy
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict
from typing import Any

from .schemas import (
    EvidenceRecord,
    PlanArtifact,
    PlannedPhase,
    PlannedVariableProgress,
    PlannedVariableSpec,
    RepairRequest,
    RuleSpec,
    SemanticVariable,
    StateDelta,
    StateEntry,
    StateMutation,
    TaskSpec,
)


ENV_STATE_SOURCE_PRIORITY = {
    "agent": 10,
    "extractor": 20,
    "tool_provider": 70,
    "tool_runtime": 80,
    "finish_tool": 90,
    "runtime": 100,
}


class SemanticStateStore:
    """Framework-independent state store for long-horizon task memory."""

    def __init__(self, plan: PlanArtifact) -> None:
        if not plan.phases:
            raise ValueError("PlanArtifact must include at least one phase.")
        self.plan = plan
        self.version = 0
        self.active_rules = list(plan.key_rules)
        self.phase_schedule = list(plan.phases)
        self.planned_variables = self._build_planned_variables(plan)
        self.discovered_variables: set[str] = set()
        self.state_dict: dict[str, StateEntry] = {}
        self.evidence_ledger: list[EvidenceRecord] = []
        self.mutation_log: list[StateMutation] = []
        self.snapshots: dict[int, dict[str, Any]] = {}
        self.pending_repairs: list[RepairRequest] = []
        self.pending_notices: list[str] = []
        self.pending_auto_corrections: dict[str, int] = {}
        self.rule_retry_counter: dict[str, int] = {}
        self.unresolvable_rules: set[str] = set()
        self.repair_request_count = 0
        self.rollback_event_count = 0
        self.rollback_failed_count = 0
        self.circuit_breaker_count = 0
        self.phase_warning_emitted: set[tuple[str, int]] = set()

    @classmethod
    def fallback_plan(cls, task: TaskSpec) -> PlanArtifact:
        analysis_budget = max(1, min(3, task.max_turns // 3 or 1))
        execution_budget = max(1, task.max_turns - analysis_budget)
        rules = [
            RuleSpec(
                rule_id="rule_no_silent_contradiction",
                category="implicit_constraint",
                text="Do not silently contradict values already stored in semantic state.",
                resolution_strategy="targeted_repair",
            ),
            RuleSpec(
                rule_id="rule_emit_state_update",
                category="implicit_constraint",
                text="When a stable fact or intermediate result is learned, emit a state update.",
                resolution_strategy="targeted_repair",
            ),
            RuleSpec(
                rule_id="rule_explicit_overwrite",
                category="implicit_constraint",
                text="If a stored value must change, overwrite it explicitly and provide a reason.",
                resolution_strategy="targeted_repair",
            ),
        ]
        for index, path in enumerate(task.uploaded_files, start=1):
            rules.append(
                RuleSpec(
                    rule_id=f"rule_uploaded_file_{index}",
                    category="explicit_instruction",
                    text=f"Inspect uploaded file before citing it: {path}",
                    resolution_strategy="targeted_repair",
                )
            )
        return PlanArtifact(
            task_understanding=task.description,
            deliverables=cls._infer_deliverables_from_task(task),
            phases=[
                PlannedPhase(
                    name="task_analysis",
                    goal="Identify deliverables, constraints, and likely anchor variables.",
                    turn_budget=analysis_budget,
                    variables_to_extract=["deliverable_format", "primary_constraint"],
                ),
                PlannedPhase(
                    name="execution",
                    goal="Execute the task while preserving facts, constraints, and derived values.",
                    turn_budget=execution_budget,
                    variables_to_extract=["final_deliverable_path"],
                ),
            ],
            total_turn_budget=task.max_turns,
            key_rules=rules,
            risk_flags=[],
        )

    @classmethod
    def _infer_deliverables_from_task(cls, task: TaskSpec) -> list[Any]:
        from .schemas import DeliverableSpec

        prompt = task.description or ""
        extension_map = {
            "xlsx": "excel_workbook",
            "xls": "excel_workbook",
            "xlsm": "excel_workbook",
            "docx": "word_document",
            "pdf": "pdf",
            "pptx": "presentation",
            "zip": "archive",
            "csv": "csv",
            "wav": "audio",
            "mp3": "audio",
            "png": "image",
            "jpg": "image",
            "jpeg": "image",
        }
        names: list[str] = []
        for match in re.finditer(r"[A-Za-z0-9][A-Za-z0-9 _./()\-]{0,120}\.(xlsx|xlsm|xls|docx|pdf|pptx|zip|csv|wav|mp3|png|jpg|jpeg)", prompt, flags=re.IGNORECASE):
            candidate = match.group(0).strip().strip("`\"'.,;:()[]{}")
            candidate = re.sub(r"^(create|save|write|export|generate|produce|submit)\s+", "", candidate, flags=re.IGNORECASE)
            if candidate and candidate not in names:
                names.append(candidate)
        if names:
            return [
                DeliverableSpec(
                    name=name,
                    format=extension_map.get(name.rsplit(".", 1)[-1].lower(), "unknown"),
                    expected_paths=[name],
                    required_extensions=["." + name.rsplit(".", 1)[-1].lower()],
                )
                for name in names[:6]
            ]

        lowered = prompt.lower()
        inferred: list[DeliverableSpec] = []
        keyword_specs = [
            ("workbook", "excel_workbook", ".xlsx"),
            ("spreadsheet", "excel_workbook", ".xlsx"),
            ("excel", "excel_workbook", ".xlsx"),
            ("docx", "word_document", ".docx"),
            ("report", "document_or_pdf", ".pdf"),
            ("pdf", "pdf", ".pdf"),
            ("zip", "archive", ".zip"),
            ("audio", "audio", ".wav"),
            ("presentation", "presentation", ".pptx"),
        ]
        for keyword, fmt, ext in keyword_specs:
            if keyword in lowered:
                inferred.append(DeliverableSpec(name=fmt, format=fmt, required_extensions=[ext]))
                break
        return inferred

    def get_phase_for_turn(self, turn_index: int) -> tuple[PlannedPhase, int, int]:
        cursor = 0
        for phase in self.phase_schedule:
            start = cursor + 1
            end = cursor + phase.turn_budget
            if start <= turn_index <= end:
                return phase, turn_index - start + 1, end - turn_index
            cursor = end
        final_phase = self.phase_schedule[-1]
        return final_phase, final_phase.turn_budget, 0

    def snapshot_turn(self, turn_index: int) -> None:
        self.snapshots[turn_index] = {
            "version": self.version,
            "state_dict": copy.deepcopy(self.state_dict),
            "planned_variables": copy.deepcopy(self.planned_variables),
            "discovered_variables": copy.deepcopy(self.discovered_variables),
            "evidence_ledger": copy.deepcopy(self.evidence_ledger),
            "mutation_log": copy.deepcopy(self.mutation_log),
        }

    def restore_snapshot(self, turn_index: int) -> bool:
        snapshot = self.snapshots.get(turn_index)
        if snapshot is None:
            return False
        self.version = snapshot["version"]
        self.state_dict = copy.deepcopy(snapshot["state_dict"])
        self.planned_variables = copy.deepcopy(snapshot["planned_variables"])
        self.discovered_variables = copy.deepcopy(snapshot["discovered_variables"])
        self.evidence_ledger = copy.deepcopy(snapshot["evidence_ledger"])
        self.mutation_log = copy.deepcopy(snapshot["mutation_log"])
        return True

    def parse_state_update(self, assistant_text: str) -> list[dict[str, Any]]:
        match = re.search(r"<state_update>(.*?)</state_update>", assistant_text, flags=re.DOTALL)
        if not match:
            return []
        try:
            root = ET.fromstring(f"<state_update>{match.group(1)}</state_update>")
        except ET.ParseError:
            return []

        updates: list[dict[str, Any]] = []
        for child in root.findall("variable"):
            payload = dict(child.attrib)
            payload["derived_from"] = self._split_attr(payload.get("derived_from", ""))
            payload["evidence_refs"] = self._split_attr(payload.get("evidence_refs", ""))
            updates.append(payload)
        return updates

    def parse_disputes(self, assistant_text: str) -> list[dict[str, str]]:
        disputes: list[dict[str, str]] = []
        pattern = r'<dispute\s+rule_id="([^"]+)"\s+reason="([^"]*)"\s*/?>'
        for match in re.finditer(pattern, assistant_text):
            disputes.append({"rule_id": match.group(1), "reason": match.group(2)})
        return disputes

    def apply_updates(
        self,
        updates: list[dict[str, Any] | SemanticVariable],
        *,
        written_turn: int,
        confidence: str,
    ) -> StateDelta:
        from_version = self.version
        changed_progress: list[PlannedVariableProgress] = []

        for raw_update in updates:
            payload = asdict(raw_update) if isinstance(raw_update, SemanticVariable) else dict(raw_update)
            if not payload.get("name"):
                continue
            if payload.get("value") is None:
                continue

            name = str(payload["name"])
            category = str(payload.get("category") or "intermediate_result")
            source = str(payload.get("source") or "agent")
            update_mode = str(payload.get("update_mode") or "initial")
            derived_from = list(payload.get("derived_from") or [])
            evidence_refs = list(payload.get("evidence_refs") or [])
            matched_planned_variable_id = payload.get("matched_planned_variable_id")

            if category == "env_state" and name in self.state_dict:
                existing = self.state_dict[name]
                if existing.category == "env_state" and not self._env_source_can_overwrite(source, existing.source):
                    self.pending_notices.append(
                        f'<warn kind="env_state_low_priority_update_ignored" variable="{self._escape_attr(name)}"/>'
                    )
                    continue

            before = copy.deepcopy(self.state_dict.get(name))
            if name in self.state_dict:
                update_mode = "overwrite"

            self.version += 1
            if name in self.state_dict:
                entry = self.state_dict[name]
                if entry.category != "env_state" and category != "env_state":
                    entry.value_history.append(entry.value)
                entry.value = str(payload["value"])
                entry.category = category
                entry.source = source
                entry.confidence = confidence
                entry.written_turn = written_turn
                entry.version = self.version
                entry.update_mode = update_mode
                entry.reason = payload.get("reason")
                entry.stale = False
                entry.status = "active"
                entry.derived_from = derived_from
                entry.evidence_refs = evidence_refs
                entry.matched_planned_variable_id = matched_planned_variable_id
            else:
                entry = StateEntry(
                    name=name,
                    value=str(payload["value"]),
                    category=category,
                    source=source,
                    confidence=confidence,
                    written_turn=written_turn,
                    version=self.version,
                    update_mode=update_mode,
                    reason=payload.get("reason"),
                    derived_from=derived_from,
                    evidence_refs=evidence_refs,
                    matched_planned_variable_id=matched_planned_variable_id,
                )
                self.state_dict[name] = entry

            self._append_mutation(
                StateMutation(
                    version=self.version,
                    turn=written_turn,
                    kind="upsert" if before is None else "overwrite",
                    name=name,
                    before=asdict(before) if before else None,
                    after=asdict(entry),
                    reason=entry.reason,
                )
            )

            stale_mutations = self._mark_dependents_stale(name, written_turn=written_turn)
            for mutation in stale_mutations:
                self._append_mutation(mutation)

            matched = self._update_planned_progress_for_entry(entry, written_turn=written_turn)
            if matched is not None:
                changed_progress.append(matched)
            elif self._normalize_identifier(name) not in self._all_planned_variable_names() and category != "env_state":
                self.discovered_variables.add(name)

            if before is not None and before.category == "data_fact":
                self.pending_notices.append(
                    f'<warn kind="data_fact_overwrite" variable="{self._escape_attr(name)}" turn="{written_turn}"/>'
                )

        for progress in self._refresh_runtime_planned_progress(written_turn=written_turn):
            if progress not in changed_progress:
                changed_progress.append(progress)

        return self.delta_since(from_version, progress_updates=changed_progress)

    def record_evidence(
        self,
        *,
        turn: int,
        source: str,
        kind: str,
        content: str,
        success: bool | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EvidenceRecord:
        self.version += 1
        evidence = EvidenceRecord(
            evidence_id=f"turn_{turn}.evidence_{len(self.evidence_ledger) + 1}",
            turn=turn,
            source=source,
            kind=kind,
            content_excerpt=self._truncate(content),
            version=self.version,
            success=success,
            metadata=metadata or {},
        )
        self.evidence_ledger.append(evidence)
        self._append_mutation(
            StateMutation(
                version=self.version,
                turn=turn,
                kind="evidence",
                name=evidence.evidence_id,
                after=asdict(evidence),
            )
        )
        return evidence

    def record_runtime_env_state(
        self,
        name: str,
        value: Any,
        *,
        written_turn: int,
        source: str = "runtime",
        reason: str | None = None,
    ) -> StateDelta:
        serialized = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, sort_keys=True)
        return self.apply_updates(
            [
                {
                    "name": name,
                    "value": serialized,
                    "category": "env_state",
                    "source": source,
                    "update_mode": "overwrite" if name in self.state_dict else "initial",
                    "reason": reason,
                    "derived_from": [],
                }
            ],
            written_turn=written_turn,
            confidence="runtime_verified",
        )

    def record_runtime_env_states(
        self,
        items: dict[str, Any],
        *,
        written_turn: int,
        source: str = "runtime",
        reason: str | None = None,
    ) -> StateDelta:
        from_version = self.version
        progress: list[PlannedVariableProgress] = []
        for name, value in items.items():
            delta = self.record_runtime_env_state(
                name,
                value,
                written_turn=written_turn,
                source=source,
                reason=reason,
            )
            progress.extend(delta.progress_updates)
        return self.delta_since(from_version, progress_updates=progress)

    def delta_since(
        self,
        from_version: int,
        *,
        progress_updates: list[PlannedVariableProgress] | None = None,
        repair_requests: list[RepairRequest] | None = None,
    ) -> StateDelta:
        mutations = [mutation for mutation in self.mutation_log if mutation.version > from_version]
        evidence = [record for record in self.evidence_ledger if record.version > from_version]
        progress = list(progress_updates or [])
        seen_progress: set[str] = {item.spec.id for item in progress}
        for progress_item in self._all_planned_progress():
            if progress_item.updated_version > from_version and progress_item.spec.id not in seen_progress:
                progress.append(progress_item)
                seen_progress.add(progress_item.spec.id)
        repairs = list(repair_requests or [])
        repairs.extend(self.pending_repairs)
        return StateDelta(
            from_version=from_version,
            to_version=self.version,
            mutations=mutations,
            evidence=evidence,
            progress_updates=progress,
            repair_requests=repairs,
        )

    def add_repair_request(self, repair: RepairRequest) -> None:
        self.repair_request_count += 1
        self.pending_repairs.append(repair)
        self.pending_notices.append(
            f'<repair_request repair_id="{self._escape_attr(repair.repair_id)}" '
            f'rule_id="{self._escape_attr(repair.rule_id)}" problem_type="{self._escape_attr(repair.problem_type)}"/>'
        )

    def clear_pending_prompt_items(self) -> None:
        self.pending_repairs.clear()
        self.pending_notices.clear()

    def record_rollback_event(self, *, failed: bool = False) -> None:
        if failed:
            self.rollback_failed_count += 1
        else:
            self.rollback_event_count += 1

    def record_circuit_breaker_event(self) -> None:
        self.circuit_breaker_count += 1

    def mark_variables_stale(self, names: list[str], *, turn: int, reason: str) -> list[str]:
        stale_names: list[str] = []
        for name in names:
            entry = self.state_dict.get(name)
            if entry is None or entry.stale:
                continue
            self.version += 1
            before = copy.deepcopy(entry)
            entry.stale = True
            entry.status = "stale"
            entry.version = self.version
            self._append_mutation(
                StateMutation(
                    version=self.version,
                    turn=turn,
                    kind="stale",
                    name=name,
                    before=asdict(before),
                    after=asdict(entry),
                    reason=reason,
                )
            )
            stale_names.append(name)
            self._mark_bound_progress_stale(name, turn=turn)
        return stale_names

    def check_phase_boundary(self, turn_index: int) -> list[str]:
        phase, _used, remaining = self.get_phase_for_turn(turn_index)
        if remaining != 0:
            return []
        missing = [
            progress.spec.canonical_name
            for progress in self.planned_variables.get(phase.name, {}).values()
            if progress.status != "satisfied"
        ]
        if not missing:
            return []
        marker = (phase.name, turn_index)
        if marker in self.phase_warning_emitted:
            return missing
        self.phase_warning_emitted.add(marker)
        detail = "; ".join(
            f"{progress.spec.canonical_name}:{progress.status}:{progress.reason or 'no verified state'}"
            for progress in self.planned_variables.get(phase.name, {}).values()
            if progress.status != "satisfied"
        )
        self.pending_notices.append(
            f'<phase_warning phase="{self._escape_attr(phase.name)}" '
            f'missing="{self._escape_attr(", ".join(missing))}" details="{self._escape_attr(detail)}"/>'
        )
        return missing

    def serialize_persistent_state(self) -> str:
        payload = {
            "version": self.version,
            "plan": asdict(self.plan),
            "active_rules": [asdict(rule) for rule in self.active_rules],
            "planned_variables": {
                phase_name: {
                    name: asdict(progress)
                    for name, progress in progress_map.items()
                }
                for phase_name, progress_map in self.planned_variables.items()
            },
            "discovered_variables": sorted(self.discovered_variables),
            "state_dict": {name: asdict(entry) for name, entry in self.state_dict.items()},
            "evidence_ledger": [asdict(record) for record in self.evidence_ledger],
            "mutation_log": [asdict(mutation) for mutation in self.mutation_log],
            "rule_retry_counter": self.rule_retry_counter,
            "unresolvable_rules": sorted(self.unresolvable_rules),
            "repair_request_count": self.repair_request_count,
            "rollback_event_count": self.rollback_event_count,
            "rollback_failed_count": self.rollback_failed_count,
            "circuit_breaker_count": self.circuit_breaker_count,
            "pending_notices": self.pending_notices,
            "pending_repairs": [asdict(repair) for repair in self.pending_repairs],
        }
        return json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True)

    def _build_planned_variables(
        self,
        plan: PlanArtifact,
    ) -> dict[str, dict[str, PlannedVariableProgress]]:
        planned: dict[str, dict[str, PlannedVariableProgress]] = {}
        for phase in plan.phases:
            planned[phase.name] = {}
            for variable_name in phase.variables_to_extract:
                spec = self._make_planned_variable_spec(phase.name, variable_name)
                planned[phase.name][spec.canonical_name] = PlannedVariableProgress(spec=spec)
        return planned

    def _make_planned_variable_spec(self, phase_name: str, variable_name: str) -> PlannedVariableSpec:
        normalized = self._normalize_identifier(variable_name)
        path_markers = (
            "path",
            "file_path",
            "output_path",
            "output_file",
            "deliverable_path",
            "deliverable_file",
            "report_path",
            "saved_file",
        )
        value_type = "path" if any(marker in normalized for marker in path_markers) else "text"
        completion_policy = "runtime_verified" if value_type == "path" else "state_only"
        evidence_policy = "runtime_or_tool_verified" if value_type == "path" else "optional"
        aliases = self._default_aliases_for_variable(variable_name, value_type=value_type)
        return PlannedVariableSpec(
            id=f"{phase_name}.{variable_name}",
            canonical_name=variable_name,
            description=f"Planned variable `{variable_name}` for phase `{phase_name}`.",
            value_type=value_type,
            aliases=aliases,
            completion_policy=completion_policy,
            evidence_policy=evidence_policy,
        )

    def _default_aliases_for_variable(self, variable_name: str, *, value_type: str) -> list[str]:
        aliases: set[str] = set()
        normalized = self._normalize_identifier(variable_name)
        if value_type == "path":
            aliases.update(
                {
                    "deliverable_path",
                    "final_output_path",
                    "final_file_path",
                    "output_file",
                    "output_path",
                    "report_path",
                    "saved_file_path",
                    "saved_report_path",
                }
            )
        if "format" in normalized:
            aliases.update({"output_format", "deliverable_type", "file_format"})
        if "constraint" in normalized:
            aliases.update({"main_constraint", "required_constraint", "task_requirement"})
        aliases.discard(variable_name)
        return sorted(aliases)

    def _update_planned_progress_for_entry(
        self,
        entry: StateEntry,
        *,
        written_turn: int,
    ) -> PlannedVariableProgress | None:
        progress = self._find_planned_progress_for_entry(entry)
        if progress is None:
            return None
        if entry.name not in progress.bound_state_variables:
            progress.bound_state_variables.append(entry.name)
        for evidence_ref in entry.evidence_refs:
            if evidence_ref not in progress.evidence_refs:
                progress.evidence_refs.append(evidence_ref)
        status, reason = self._verify_entry_against_progress(entry, progress)
        self._set_progress_status(progress, status=status, reason=reason, turn=written_turn)
        return progress

    def _find_planned_progress_for_entry(self, entry: StateEntry) -> PlannedVariableProgress | None:
        requested_id = entry.matched_planned_variable_id
        entry_name = self._normalize_identifier(entry.name)
        for progress in self._all_planned_progress():
            spec = progress.spec
            if requested_id and requested_id in {spec.id, spec.canonical_name}:
                return progress
            if entry_name == self._normalize_identifier(spec.canonical_name):
                return progress
            alias_names = {self._normalize_identifier(alias) for alias in spec.aliases}
            if entry_name in alias_names:
                return progress
        return None

    def _verify_entry_against_progress(
        self,
        entry: StateEntry,
        progress: PlannedVariableProgress,
    ) -> tuple[str, str]:
        if entry.stale:
            return "stale", f"{entry.name} is stale"
        if not str(entry.value).strip():
            return "candidate", f"{entry.name} has no value"
        policy = progress.spec.completion_policy
        if policy == "state_only":
            return "satisfied", f"{entry.name} written to semantic state"
        if policy == "state_with_evidence":
            if entry.evidence_refs:
                return "satisfied", f"{entry.name} written with evidence"
            return "candidate", f"{entry.name} lacks evidence_refs"
        if policy == "runtime_verified":
            if self._path_value_is_finish_validated(entry.value):
                return "satisfied", f"{entry.name} is validated by finish/runtime file state"
            if self._path_value_is_generated(entry.value):
                return "candidate", f"{entry.name} exists in generated files but finish has not validated it"
            return "candidate", f"{entry.name} has not been runtime-verified"
        return "candidate", f"unknown completion policy {policy}"

    def _refresh_runtime_planned_progress(self, *, written_turn: int) -> list[PlannedVariableProgress]:
        changed: list[PlannedVariableProgress] = []
        for progress in self._all_planned_progress():
            if progress.spec.completion_policy != "runtime_verified":
                continue
            bound_entries = [
                self.state_dict[name]
                for name in progress.bound_state_variables
                if name in self.state_dict and self.state_dict[name].category != "env_state"
            ]
            if bound_entries:
                old = progress.status
                best_status = progress.status
                best_reason = progress.reason or ""
                for entry in bound_entries:
                    status, reason = self._verify_entry_against_progress(entry, progress)
                    if status == "satisfied":
                        best_status, best_reason = status, reason
                        break
                    if status == "candidate":
                        best_status, best_reason = status, reason
                self._set_progress_status(progress, status=best_status, reason=best_reason, turn=written_turn)
                if progress.status != old:
                    changed.append(progress)
        return changed

    def _set_progress_status(self, progress: PlannedVariableProgress, *, status: str, reason: str, turn: int) -> None:
        rank = {"pending": 0, "candidate": 1, "blocked": 1, "stale": 1, "satisfied": 2}
        if progress.status == "satisfied" and rank.get(status, 0) < rank["satisfied"]:
            return
        if progress.status != status or progress.reason != reason:
            progress.status = status
            progress.reason = reason
            progress.updated_turn = turn
            progress.updated_version = self.version

    def _mark_bound_progress_stale(self, variable_name: str, *, turn: int) -> None:
        for progress in self._all_planned_progress():
            if variable_name in progress.bound_state_variables:
                self._set_progress_status(progress, status="stale", reason=f"{variable_name} became stale", turn=turn)

    def _mark_dependents_stale(self, updated_name: str, *, written_turn: int) -> list[StateMutation]:
        mutations: list[StateMutation] = []
        queue = [updated_name]
        visited = {updated_name}
        while queue:
            current = queue.pop(0)
            for entry in list(self.state_dict.values()):
                if current not in entry.derived_from or entry.name in visited:
                    continue
                before = copy.deepcopy(entry)
                self.version += 1
                entry.stale = True
                entry.status = "stale"
                entry.version = self.version
                mutation = StateMutation(
                    version=self.version,
                    turn=written_turn,
                    kind="stale",
                    name=entry.name,
                    before=asdict(before),
                    after=asdict(entry),
                    reason=f"Upstream variable `{updated_name}` changed.",
                )
                mutations.append(mutation)
                visited.add(entry.name)
                queue.append(entry.name)
                self._mark_bound_progress_stale(entry.name, turn=written_turn)
        return mutations

    def _path_value_is_finish_validated(self, value: str) -> bool:
        return self._path_value_in_env_list(value, "env.finish.validated_paths")

    def _path_value_is_generated(self, value: str) -> bool:
        return self._path_value_in_env_list(value, "env.generated_files")

    def _path_value_in_env_list(self, value: str, env_name: str) -> bool:
        candidates = self._extract_path_candidates(value)
        if not candidates:
            return False
        env_paths = {self._normalize_path(path) for path in self._env_path_list(env_name)}
        return any(self._normalize_path(candidate) in env_paths for candidate in candidates)

    def _env_path_list(self, env_name: str) -> list[str]:
        entry = self.state_dict.get(env_name)
        if entry is None or entry.category != "env_state":
            return []
        try:
            parsed = json.loads(entry.value)
        except json.JSONDecodeError:
            parsed = entry.value
        if isinstance(parsed, dict) and isinstance(parsed.get("paths"), list):
            return [str(path) for path in parsed["paths"]]
        if isinstance(parsed, list):
            return [str(path) for path in parsed]
        return []

    def _extract_path_candidates(self, value: str) -> list[str]:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = value
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
        if isinstance(parsed, dict):
            paths = parsed.get("paths") or parsed.get("path") or parsed.get("validated_paths")
            if isinstance(paths, list):
                return [str(item) for item in paths]
            if isinstance(paths, str):
                return [paths]
        return [str(value)]

    def _all_planned_progress(self) -> list[PlannedVariableProgress]:
        return [progress for variable_map in self.planned_variables.values() for progress in variable_map.values()]

    def _all_planned_variable_names(self) -> set[str]:
        names: set[str] = set()
        for progress in self._all_planned_progress():
            names.add(progress.spec.canonical_name)
            names.update(progress.spec.aliases)
        return {self._normalize_identifier(name) for name in names}

    def _resolution_strategy_for_rule(self, rule_id: str) -> str:
        for rule in self.active_rules:
            if rule.rule_id == rule_id:
                return rule.resolution_strategy
        return "targeted_repair"

    def _append_mutation(self, mutation: StateMutation) -> None:
        self.mutation_log.append(mutation)

    def _env_source_can_overwrite(self, source: str, existing_source: str) -> bool:
        return ENV_STATE_SOURCE_PRIORITY.get(source, 0) >= ENV_STATE_SOURCE_PRIORITY.get(existing_source, 0)

    def _normalize_identifier(self, value: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")

    def _normalize_path(self, path: str) -> str:
        return path.strip().replace("\\", "/").lstrip("./")

    def _split_attr(self, value: str) -> list[str]:
        return [item.strip() for item in value.split(",") if item.strip()]

    def _escape_attr(self, value: str) -> str:
        return value.replace('"', "'")

    def _truncate(self, value: str, *, limit: int = 1200) -> str:
        normalized = re.sub(r"\s+", " ", str(value)).strip()
        if len(normalized) <= limit:
            return normalized
        return normalized[: limit - 3] + "..."

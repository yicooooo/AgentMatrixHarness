from __future__ import annotations

import json
from typing import Any, Mapping


SCHEMA_HINTS = {
    "PlanArtifact": (
        '{"task_understanding": str, "deliverables": [{"name": str, "format": str, '
        '"constraints": [str], "expected_paths": [str], "required_extensions": [str], '
        '"required_elements": [str], "key_fields": [str], "negative_constraints": [str]}], '
        '"phases": [{"name": str, "goal": str, '
        '"turn_budget": int, "variables_to_extract": [str]}], "total_turn_budget": int, '
        '"key_rules": [{"rule_id": str, "category": str, "text": str, '
        '"resolution_strategy": "targeted_repair|auto_patch|rollback|follow_rule"}], '
        '"risk_flags": [str]}'
    ),
    "ExtractorArtifact": (
        '{"variables": [{"name": str, "value": str, '
        '"category": "data_fact|task_constraint|intermediate_result|env_state", '
        '"source": str, "update_mode": "initial|overwrite", "reason": str|null, '
        '"derived_from": [str], "evidence_refs": [str], '
        '"matched_planned_variable_id": str|null}]}'
    ),
    "FindingArtifact": (
        '{"findings": [{"finding_id": str, "rule_id": str, "severity": "soft|hard", '
        '"problem_type": str, "expected": str, "actual": str, '
        '"why_it_is_wrong": str, "repair_instruction": str, '
        '"resolution_strategy": "follow_rule|targeted_repair|auto_patch|rollback", '
        '"evidence_refs": [str], "affected_variables": [str], '
        '"stale_dependents": [str], "rollback_turn": int|null, '
        '"suggested_fix": [], "dispute_allowed": bool}]}'
    ),
}


class OpenAIJSONStructuredLLM:
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None,
        base_url: str | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        if not api_key and not base_url:
            raise RuntimeError("Semantic guard LLM mode requires --api-key or OPENAI_API_KEY.")
        resolved_api_key = api_key or "EMPTY"
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise RuntimeError(
                "Semantic guard LLM mode requires the `openai` package. "
                "Install matrix_harness with an extra that provides openai or add openai to the environment."
            ) from exc

        self.client = AsyncOpenAI(api_key=resolved_api_key, base_url=base_url)
        self.model = model
        self.max_output_tokens = max_output_tokens

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema_name: str,
    ) -> Mapping[str, Any]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        system_prompt
                        + "\nReturn only one valid JSON object. Do not wrap it in markdown. "
                        + f"The object must match the requested semantic artifact: {schema_name}."
                        + "\nRequired JSON shape: "
                        + SCHEMA_HINTS.get(schema_name, "a JSON object")
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        if self.max_output_tokens is not None:
            request["max_tokens"] = self.max_output_tokens

        try:
            response = await self.client.chat.completions.create(**request)
        except Exception:
            fallback_request = dict(request)
            fallback_request.pop("response_format", None)
            response = await self.client.chat.completions.create(**fallback_request)
        content = response.choices[0].message.content or "{}"
        payload = self._parse_json_object(content)
        if not isinstance(payload, Mapping):
            raise ValueError(f"{schema_name} helper returned non-object JSON.")
        return payload

    def _parse_json_object(self, content: str) -> Any:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start < 0 or end < start:
                raise
            return json.loads(content[start : end + 1])

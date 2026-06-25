from __future__ import annotations

import asyncio
import os
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .agentif import _load_official_judge_modules, _read_jsonl, _write_json, _write_jsonl

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class GDPValGrade:
    question_id: str
    agent_name: str
    score: float
    max_score: float
    rubric_results: list[dict[str, Any]]


def _progress_printer(progress: Any) -> None:
    total = int(getattr(progress, "total_tasks", 0) or 0)
    completed = int(getattr(progress, "completed_tasks", 0) or 0)
    current = str(getattr(progress, "current_task", "") or "")
    pct = completed / total * 100 if total else 0.0
    print(
        f"\rGDPVal rubric judge: {completed}/{total} ({pct:.1f}%)"
        f"{' | ' + current[:80] if current else ''}",
        end="",
        flush=True,
    )


def _configure_llm_score_openai_compatible(
    *,
    config_module: Any,
    scorer_module: Any,
    model_name: str,
) -> None:
    os.environ.setdefault("CHATGPT_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    os.environ.setdefault("CHATGPT_BASE_URL", os.environ.get("OPENAI_BASE_URL", ""))
    if not os.environ.get("CHATGPT_API_KEY"):
        raise ValueError(
            f"Invalid GDPVal judge model {model_name!r}; non-prefixed OpenAI-compatible models "
            "require OPENAI_API_KEY or CHATGPT_API_KEY."
        )

    if hasattr(config_module, "_settings"):
        config_module._settings = None

    original_create_client = scorer_module.LLMClientFactory.create_client.__func__

    def create_client(cls: Any, requested_model_name: str) -> Any:
        if requested_model_name == model_name:
            from llm_score.llm.client.chatgpt import ChatGPTClient

            settings = config_module.get_settings()
            return ChatGPTClient(
                api_key=settings.chatgpt_api_key,
                model=requested_model_name,
                base_url=settings.chatgpt_base_url,
            )
        return original_create_client(cls, requested_model_name)

    scorer_module.LLMClientFactory.create_client = classmethod(create_client)


async def run_gdpval_rubric_judge(
    *,
    judge_input_dir: Path,
    llm_score_dir: Path | None,
    output_path: Path,
    model: str | None,
    max_concurrent: int | None,
    max_retries: int | None,
    question_ids: list[str] | None,
    agent_names: list[str] | None,
    overwrite: bool,
    verbose: bool,
) -> Path:
    questions_file = judge_input_dir / "questions.jsonl"
    answers_file = judge_input_dir / "answers.jsonl"
    attachments_dir = judge_input_dir / "Attachments"
    for path in (questions_file, answers_file, attachments_dir):
        if not path.exists():
            raise FileNotFoundError(f"Missing GDPVal judge input path: {path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and overwrite:
        output_path.unlink()
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Raw GDPVal judge output already exists: {output_path}")

    try:
        logging_config, config, data_loader_module, scorer_module = _load_official_judge_modules(llm_score_dir)
    except (FileNotFoundError, ImportError) as exc:
        raise type(exc)(
            "GDPVal rubric judge needs AgentIF-OneDay llm_score import utilities. "
            "Install with: pip install -e /home/leijiayun/Stirrup/evals/tool/agentif_oneday_llm_as_judge "
            "or pass --llm-score-dir /path/to/AgentIF-OneDay/llm_as_judge_script. "
            "This is not an official GDPVal judge."
        ) from exc

    logging_config.setup_logging()
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    os.environ.setdefault("CHATGPT_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
    os.environ.setdefault("CHATGPT_BASE_URL", os.environ.get("OPENAI_BASE_URL", ""))
    if hasattr(config, "_settings"):
        config._settings = None
    settings = config.get_settings()
    model_name = model or settings.llm_default_model
    valid_prefixes = ("gemini-", "gpt-", "openrouter/")
    if not any(model_name.startswith(prefix) for prefix in valid_prefixes):
        _configure_llm_score_openai_compatible(
            config_module=config,
            scorer_module=scorer_module,
            model_name=model_name,
        )

    loader = data_loader_module.DataLoader(str(attachments_dir))
    questions = loader.load_questions(str(questions_file))
    answers = loader.load_answers(str(answers_file))

    if question_ids:
        wanted = set(question_ids)
        questions = [question for question in questions if question.question_id in wanted]
        answers = [answer for answer in answers if answer.question_id in wanted]
    if agent_names:
        wanted_agents = set(agent_names)
        answers = [answer for answer in answers if answer.agent_name in wanted_agents]
    if not questions:
        raise ValueError("No GDPVal questions selected for judging.")
    if not answers:
        raise ValueError("No GDPVal answers selected for judging.")

    scorer = scorer_module.AsyncScorer(
        model_name=model_name,
        max_concurrent=max_concurrent or settings.llm_max_concurrent,
        max_retries=max_retries or settings.llm_max_retries,
        attachment_base_path=str(attachments_dir),
    )
    LOGGER.info("Running GDPVal rubric judge: %d questions, %d answers", len(questions), len(answers))
    await scorer.score_all(
        questions=questions,
        answers=answers,
        output_file=str(output_path),
        skip_existing=False,
        progress_callback=_progress_printer,
    )
    print()
    return output_path


def aggregate_gdpval_scores(score_rows: list[dict[str, Any]]) -> dict[tuple[str, str], GDPValGrade]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in score_rows:
        question_id = str(row.get("question_id", "")).strip()
        agent_name = str(row.get("agent_name", "")).strip()
        if not question_id or not agent_name:
            continue
        grouped.setdefault((question_id, agent_name), []).append(row)

    grades: dict[tuple[str, str], GDPValGrade] = {}
    for key, rows in grouped.items():
        rubric_results: list[dict[str, Any]] = []
        score = 0.0
        max_score = 0.0
        for row in rows:
            criterion_score = float(row.get("criterion_score", 0) or 0)
            satisfied = bool(row.get("satisfied", False))
            awarded = criterion_score if satisfied else 0.0
            score += awarded
            if criterion_score > 0:
                max_score += criterion_score
            rubric_results.append(
                {
                    "criterion": row.get("criterion_content", ""),
                    "criterion_score": criterion_score,
                    "satisfied": satisfied,
                    "awarded_score": awarded,
                    "judgment": row.get("reasoning", ""),
                    "method": row.get("method", ""),
                }
            )
        grades[key] = GDPValGrade(
            question_id=key[0],
            agent_name=key[1],
            score=max(score, 0.0),
            max_score=max_score,
            rubric_results=rubric_results,
        )
    return grades


def _grade_for_result(
    result: dict[str, Any],
    grades: dict[tuple[str, str], GDPValGrade],
) -> GDPValGrade | None:
    task_id = str(result.get("task_id", "") or result.get("question_id", ""))
    agent_name = str(result.get("agent_name", ""))
    direct = grades.get((task_id, agent_name))
    if direct is not None:
        return direct
    matches = [grade for (question_id, _agent), grade in grades.items() if question_id == task_id]
    if len(matches) == 1:
        return matches[0]
    return None


def merge_gdpval_scores(
    *,
    results_path: Path,
    raw_score_results_path: Path,
    scored_results_path: Path,
    summary_path: Path,
    overwrite_results: bool = False,
) -> dict[str, Any]:
    if not results_path.exists():
        raise FileNotFoundError(f"Missing GDPVal run results: {results_path}")
    if not raw_score_results_path.exists():
        raise FileNotFoundError(f"Missing GDPVal raw judge results: {raw_score_results_path}")

    results = _read_jsonl(results_path)
    grades = aggregate_gdpval_scores(_read_jsonl(raw_score_results_path))
    scored_results: list[dict[str, Any]] = []
    for result in results:
        merged = dict(result)
        grade = _grade_for_result(merged, grades)
        if grade is not None:
            merged["score"] = grade.score
            merged["max_score"] = grade.max_score
            merged["rubric_results"] = grade.rubric_results
        scored_results.append(merged)

    _write_jsonl(scored_results_path, scored_results)
    if overwrite_results:
        _write_jsonl(results_path, scored_results)

    summary = summarize_scored_gdpval_results(scored_results)
    _write_json(summary_path, summary)
    return summary


def summarize_scored_gdpval_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        key = f"{result.get('dataset')}/{result.get('framework')}/guard_{result.get('guard')}"
        groups.setdefault(key, []).append(result)

    summary: dict[str, Any] = {}
    for key, items in groups.items():
        scored = [item for item in items if item.get("score") is not None and item.get("max_score") is not None]
        summary[key] = {
            "num_tasks": len(items),
            "num_scored": len(scored),
            "success_rate": sum(1 for item in items if item.get("success")) / len(items) if items else 0,
            "score": sum(float(item.get("score") or 0) for item in scored),
            "max_score": sum(float(item.get("max_score") or 0) for item in scored),
            "mean_score_fraction": (
                sum(float(item.get("score") or 0) / (float(item.get("max_score") or 1) or 1) for item in scored)
                / len(scored)
                if scored
                else None
            ),
            "avg_input_tokens": (
                sum(float((item.get("token_usage") or {}).get("input") or 0) for item in items) / len(items)
                if items
                else 0
            ),
            "avg_output_tokens": (
                sum(float((item.get("token_usage") or {}).get("output") or 0) for item in items) / len(items)
                if items
                else 0
            ),
            "avg_output_files": sum(len(item.get("output_files") or []) for item in items) / len(items) if items else 0,
            "judge_kind": "self_built_gdpval_rubric_llm_judge",
        }
    return summary


async def grade_gdpval_combo(
    *,
    combo_dir: Path,
    llm_score_dir: Path | None,
    model: str | None,
    max_concurrent: int | None,
    max_retries: int | None,
    question_ids: list[str] | None,
    agent_names: list[str] | None,
    raw_score_results_path: Path | None,
    scored_results_path: Path | None,
    summary_path: Path | None,
    run_judge: bool,
    overwrite_raw_scores: bool,
    overwrite_results: bool,
    verbose: bool,
) -> dict[str, Any]:
    combo_dir = combo_dir.expanduser().resolve()
    judge_input_dir = combo_dir / "judge_input"
    raw_path = raw_score_results_path or (combo_dir / "gdpval_llm_judge_results.jsonl")
    scored_path = scored_results_path or (combo_dir / "scored_results.jsonl")
    summary_output_path = summary_path or (combo_dir / "scored_summary.json")

    if run_judge:
        await run_gdpval_rubric_judge(
            judge_input_dir=judge_input_dir,
            llm_score_dir=llm_score_dir,
            output_path=raw_path.expanduser().resolve(),
            model=model,
            max_concurrent=max_concurrent,
            max_retries=max_retries,
            question_ids=question_ids,
            agent_names=agent_names,
            overwrite=overwrite_raw_scores,
            verbose=verbose,
        )

    return merge_gdpval_scores(
        results_path=combo_dir / "results.jsonl",
        raw_score_results_path=raw_path.expanduser().resolve(),
        scored_results_path=scored_path.expanduser().resolve(),
        summary_path=summary_output_path.expanduser().resolve(),
        overwrite_results=overwrite_results,
    )


def grade_gdpval_combo_sync(**kwargs: Any) -> dict[str, Any]:
    return asyncio.run(grade_gdpval_combo(**kwargs))

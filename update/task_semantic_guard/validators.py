from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .schemas import DeliverableSpec


DELIVERABLE_EXTS = {
    ".xlsx",
    ".xls",
    ".xlsm",
    ".docx",
    ".pptx",
    ".pdf",
    ".csv",
    ".txt",
    ".md",
    ".json",
    ".zip",
    ".png",
    ".jpg",
    ".jpeg",
    ".ipynb",
    ".py",
    ".yaml",
    ".yml",
    ".wav",
    ".mp3",
}
SCRATCH_EXTS = {".py", ".json", ".txt", ".md", ".yaml", ".yml", ".ipynb"}
STRONG_DELIVERABLE_EXTS = {".xlsx", ".xls", ".xlsm", ".docx", ".pptx", ".pdf", ".zip", ".wav", ".mp3"}
TEMP_MARKERS = {
    "scratch",
    "tmp",
    "temp",
    "draft",
    "backup",
    "cache",
    "reference",
    "input",
    "source",
    "working",
}
FINAL_MARKERS = {"final", "corrected", "completed", "deliverable", "output", "answer", "submission"}


@dataclass
class FileValidationFinding:
    severity: str
    code: str
    message: str


@dataclass
class FileValidationReport:
    path: str
    exists: bool
    openable: bool
    findings: list[FileValidationFinding] = field(default_factory=list)

    @property
    def blocker_count(self) -> int:
        return sum(1 for item in self.findings if item.severity == "blocker")


def score_candidate_name(
    path_text: str,
    *,
    input_names: Iterable[str],
    expected_stems: Iterable[str],
    deliverables: Iterable[DeliverableSpec] | None = None,
) -> int | None:
    path = Path(path_text)
    name = path.name
    if not name or name.startswith(".") or name in set(input_names):
        return None

    suffix = path.suffix.lower()
    specs = list(deliverables or [])
    contract_exts = _contract_extensions(specs)
    if suffix not in DELIVERABLE_EXTS:
        return None

    normalized_stem = _normalize(path.stem)
    expected = {_normalize(stem) for stem in expected_stems if stem}
    contract_names = {_normalize(value) for value in _contract_names(specs)}

    if suffix in SCRATCH_EXTS and normalized_stem not in expected and normalized_stem not in contract_names:
        if not any(marker in normalized_stem for marker in FINAL_MARKERS):
            return None

    score = 0
    if normalized_stem in expected:
        score += 120
    if any(item and item in normalized_stem for item in expected):
        score += 60
    if normalized_stem in contract_names:
        score += 150
    if any(item and (item in normalized_stem or normalized_stem in item) for item in contract_names):
        score += 80
    if contract_exts:
        score += 45 if suffix in contract_exts else -15
    if suffix in STRONG_DELIVERABLE_EXTS:
        score += 12
    if any(marker in normalized_stem for marker in FINAL_MARKERS):
        score += 18
    if any(marker in normalized_stem for marker in TEMP_MARKERS):
        score -= 70

    for spec in specs:
        spec_text = _normalize(" ".join([spec.name, spec.format, *spec.constraints, *spec.required_elements, *spec.key_fields]))
        if spec_text and any(token and token in normalized_stem for token in spec_text.split("_")[:16]):
            score += 3

    return score if score > 0 else None


def validate_file_path(path: Path, spec: DeliverableSpec | None = None) -> FileValidationReport:
    findings: list[FileValidationFinding] = []
    if not path.exists():
        return FileValidationReport(
            path=str(path),
            exists=False,
            openable=False,
            findings=[FileValidationFinding("blocker", "missing_file", "File does not exist.")],
        )
    if not path.is_file():
        return FileValidationReport(
            path=str(path),
            exists=True,
            openable=False,
            findings=[FileValidationFinding("blocker", "not_file", "Path is not a file.")],
        )

    suffix = path.suffix.lower()
    required_exts = _normalize_extensions(spec.required_extensions) if spec else set()
    if required_exts and suffix not in required_exts:
        findings.append(FileValidationFinding("blocker", "wrong_extension", f"Expected one of {sorted(required_exts)}, got {suffix}."))

    openable = True
    try:
        if suffix in {".xlsx", ".xlsm", ".docx", ".pptx", ".zip"}:
            with zipfile.ZipFile(path) as archive:
                bad_member = archive.testzip()
                if bad_member is not None:
                    findings.append(FileValidationFinding("blocker", "bad_zip_member", f"Archive member failed CRC: {bad_member}."))
                    openable = False
        elif suffix == ".pdf":
            with path.open("rb") as handle:
                if handle.read(5) != b"%PDF-":
                    findings.append(FileValidationFinding("blocker", "bad_pdf_header", "PDF header is missing."))
                    openable = False
        else:
            with path.open("rb") as handle:
                handle.read(1)
    except Exception as exc:
        findings.append(FileValidationFinding("blocker", "open_failed", str(exc)))
        openable = False

    return FileValidationReport(path=str(path), exists=True, openable=openable, findings=findings)


def _contract_names(specs: Iterable[DeliverableSpec]) -> list[str]:
    names: list[str] = []
    for spec in specs:
        names.extend([spec.name, *spec.expected_paths])
    return [Path(name).stem if Path(name).suffix else name for name in names if str(name).strip()]


def _contract_extensions(specs: Iterable[DeliverableSpec]) -> set[str]:
    exts: set[str] = set()
    for spec in specs:
        exts.update(_normalize_extensions(spec.required_extensions))
        for value in [spec.name, *spec.expected_paths, spec.format]:
            raw = str(value).strip().lower()
            suffix = Path(raw).suffix.lower()
            if suffix:
                exts.add(suffix)
            elif raw in {"xlsx", "xls", "xlsm", "docx", "pptx", "pdf", "zip", "csv", "wav", "mp3"}:
                exts.add("." + raw)
            elif raw in {"excel", "workbook", "spreadsheet", "excel_workbook"}:
                exts.add(".xlsx")
            elif raw in {"word", "document", "word_document"}:
                exts.add(".docx")
            elif raw in {"presentation", "slides"}:
                exts.add(".pptx")
            elif raw in {"archive"}:
                exts.add(".zip")
            elif raw in {"audio"}:
                exts.update({".wav", ".mp3"})
    return exts


def _normalize_extensions(values: Iterable[str]) -> set[str]:
    exts = set()
    for value in values:
        item = str(value).strip().lower()
        if not item:
            continue
        if not item.startswith("."):
            item = "." + item
        exts.add(item)
    return exts


def _normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")

from __future__ import annotations

import contextlib
import io
from typing import Any

from .extraction import (
    FAIL_TO_EXTRACT,
    extract_longdocurl,
    extract_mmlongbench,
    parse_longdocurl_extraction,
    parse_mmlongbench_extraction,
)
from .official_longdocurl import eval_acc_and_f1 as longdocurl_acc_and_f1
from .official_longdocurl import eval_score as longdocurl_eval_score
from .official_longdocurl import literal_eval_expression
from .official_mmlongbench import eval_acc_and_f1 as mmlongbench_acc_and_f1
from .official_mmlongbench import eval_score as mmlongbench_eval_score

MMLONGBENCH_DATASET = "mmlongbench-doc"
LONGDOCURL_DATASET = "longdocurl"

def dataset_of(record: dict[str, Any]) -> str:
    sample = record.get("sample", record)
    return str(sample.get("dataset", "") or "").strip().lower()

def mmlongbench_score(record: dict[str, Any], extracted_answer: str) -> float:
    sample = record.get("sample", record)
    return float(
        mmlongbench_eval_score(sample["answer"], extracted_answer, sample.get("answer_format"))
    )

def longdocurl_normalize(answer: str) -> Any:
    try:
        value = literal_eval_expression(answer)
    except Exception:
        return answer
    return list(value) if isinstance(value, set) else value

def longdocurl_score(record: dict[str, Any], extracted_answer: str) -> float:
    if extracted_answer == FAIL_TO_EXTRACT:
        return 0.0
    sample = record.get("sample", record)
    prediction = longdocurl_normalize(extracted_answer)
    with contextlib.redirect_stdout(io.StringIO()):
        return float(
            longdocurl_eval_score(sample["answer"], prediction, sample.get("answer_format"))
        )

def score_extraction(record: dict[str, Any], extraction: dict[str, Any]) -> dict[str, Any]:
    if dataset_of(record) == LONGDOCURL_DATASET:
        score = longdocurl_score(record, extraction["extracted_answer"])
        scorer = "longdocurl-v3"
    else:
        score = mmlongbench_score(record, extraction["extracted_answer"])
        scorer = "mmlongbench-doc"
    return {**extraction, "official_score": score, "scorer": scorer}

def extract_and_score(record: dict[str, Any]) -> dict[str, Any]:
    if dataset_of(record) == LONGDOCURL_DATASET:
        extraction = extract_longdocurl(record)
    else:
        extraction = extract_mmlongbench(record)
    return {**record, **score_extraction(record, extraction)}

def score_existing_extraction(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("extractor_raw_response", "")
    if dataset_of(record) == LONGDOCURL_DATASET:
        answer, answer_format = parse_longdocurl_extraction(raw)
    else:
        answer, answer_format = parse_mmlongbench_extraction(raw)
    extraction = {
        "extracted_answer": answer,
        "extracted_answer_format": answer_format,
        "extractor_raw_response": raw,
        "extractor_model": record.get("extractor_model", ""),
    }
    return {**record, **score_extraction(record, extraction)}

def _dataset_summary(samples: list[dict[str, Any]], dataset: str) -> dict[str, Any]:
    longdocurl = dataset == LONGDOCURL_DATASET
    score_key = "score_v3" if longdocurl else "score"
    rows = [
        {
            score_key: sample.get("official_score", 0.0),
            "answer": (sample.get("sample") or {}).get("answer"),
            "pred": sample.get("extracted_answer"),
        }
        for sample in samples
    ]
    accuracy, f1 = longdocurl_acc_and_f1(rows) if longdocurl else mmlongbench_acc_and_f1(rows)
    return {"completed": len(rows), "accuracy": accuracy, "f1": f1, "scorer": dataset}

def summarize(samples: list[dict[str, Any]], *, requested: int | None = None) -> dict[str, Any]:
    answered = [sample for sample in samples if str(sample.get("reviewer_response", "")).strip()]
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for sample in answered:
        by_dataset.setdefault(dataset_of(sample) or MMLONGBENCH_DATASET, []).append(sample)
    answered_ids = {sample.get("question_id") for sample in answered}
    return {
        "requested": len(samples) if requested is None else requested,
        "completed": len(answered),
        "datasets": {
            dataset: _dataset_summary(rows, dataset)
            for dataset, rows in sorted(by_dataset.items())
        },
        "answered_question_ids": sorted(str(qid) for qid in answered_ids if qid),
    }

__all__ = [
    "LONGDOCURL_DATASET",
    "MMLONGBENCH_DATASET",
    "dataset_of",
    "extract_and_score",
    "longdocurl_score",
    "mmlongbench_score",
    "score_existing_extraction",
    "summarize",
]

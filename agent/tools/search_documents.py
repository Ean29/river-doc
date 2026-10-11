
from __future__ import annotations

import base64
import json
import math
import re
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any

from agents import function_tool
from agents.exceptions import ModelBehaviorError
from agents.tool import ToolOutputImage, ToolOutputText

from ..doc_processing.prepare_pages import SKIP_TYPES, _body_text, _field_text

TOKEN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u4e00-\u9fff]", re.IGNORECASE)
RETRIEVAL_METHODS = {"dense", "bm25", "rrf"}
RECALL_ONLY_CONTENT_TYPES = {"page_representation"}
EXCLUDE_PAGE_REPRESENTATION = "exclude_page_representation"
AGENT_OCR_FORMATS = {"raw_json", "plain_text"}
EMPTY_RETRIEVAL_MESSAGE = "No relevant results found for this query"
PAGE_NOT_FOUND_MESSAGE = "Page not found"


class RetrievalServiceError(RuntimeError):
    pass

def classify_empty_recall(
    candidates: list[dict[str, Any]],
    dense_points: list[dict[str, Any]],
    retrieval_method: str,
) -> str:
    if not candidates:
        return "no_candidate_points"
    if retrieval_method in {"dense", "rrf"} and not dense_points:
        return "dense_returned_nothing"
    return "no_token_match"


def _request_with_retries(operation: Callable[[], Any], max_attempts: int = 3) -> Any:
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    for attempt in range(max_attempts):
        try:
            return operation()
        except Exception:
            if attempt + 1 == max_attempts:
                raise
            time.sleep(2**attempt)
    raise AssertionError("unreachable retrieval retry state")


def aggregate_pages(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for point in points:
        payload = point.get("payload") or {}
        meta = payload.get("meta_info") or {}
        doc_id, page = payload.get("doc_id"), meta.get("page")
        if isinstance(doc_id, str) and type(page) is int:
            grouped[(doc_id, page)].append(point)
    pages = []
    for (doc_id, page), hits in grouped.items():
        hits.sort(key=lambda hit: (-float(hit["score"]), str(hit["id"])))
        page = {
            "doc_id": doc_id,
            "page": page,
            "score": float(hits[0]["score"]),
            "related_to_next_page": any(
                bool((hit.get("payload") or {}).get("meta_info", {}).get("related_to_next_page"))
                for hit in hits
            ),
            "matched_points": hits,
        }
        for field in ("dense_rank", "dense_score", "bm25_rank", "bm25_score"):
            values = [hit[field] for hit in hits if hit.get(field) is not None]
            if values:
                page[field] = min(values) if field.endswith("_rank") else max(values)
        pages.append(page)
    return sorted(pages, key=lambda page: (-page["score"], page["doc_id"], page["page"]))


def reciprocal_rank_fusion(
    dense: list[dict[str, Any]],
    bm25: list[dict[str, Any]],
    *,
    rrf_k: int,
    limit: int,
) -> list[dict[str, Any]]:
    if rrf_k < 1 or limit < 1:
        raise ValueError("rrf_k and limit must be positive")
    fused: dict[tuple[str, int], dict[str, Any]] = {}
    for source, pages in (("dense", dense), ("bm25", bm25)):
        for rank, page in enumerate(pages, 1):
            key = (page["doc_id"], page["page"])
            result = fused.setdefault(
                key,
                {
                    "doc_id": page["doc_id"],
                    "page": page["page"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "related_to_next_page": False,
                    "matched_points": [],
                },
            )
            result["rrf_score"] += 1.0 / (rrf_k + rank)
            result[f"{source}_rank"] = rank
            result[f"{source}_score"] = page["score"]
            result["related_to_next_page"] |= bool(page.get("related_to_next_page"))
            known_ids = {point["id"] for point in result["matched_points"]}
            result["matched_points"].extend(
                point for point in page["matched_points"] if point["id"] not in known_ids
            )
    return sorted(
        fused.values(), key=lambda page: (-page["rrf_score"], page["doc_id"], page["page"])
    )[:limit]


def reciprocal_rank_fusion_points(
    dense: list[dict[str, Any]],
    bm25: list[dict[str, Any]],
    *,
    rrf_k: int,
    limit: int,
) -> list[dict[str, Any]]:
    if rrf_k < 1 or limit < 1:
        raise ValueError("rrf_k and limit must be positive")
    fused: dict[str, dict[str, Any]] = {}
    for source, points in (("dense", dense), ("bm25", bm25)):
        for rank, point in enumerate(points, 1):
            point_id = str(point["id"])
            result = fused.setdefault(
                point_id,
                {
                    "id": point_id,
                    "score": 0.0,
                    "payload": point["payload"],
                    "dense_rank": None,
                    "dense_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                },
            )
            result["score"] += 1.0 / (rrf_k + rank)
            result[f"{source}_rank"] = rank
            result[f"{source}_score"] = point["score"]
    return sorted(fused.values(), key=lambda point: (-point["score"], point["id"]))[:limit]


def rank_single_source_pages(
    pages: list[dict[str, Any]], *, source: str, limit: int
) -> list[dict[str, Any]]:
    if source not in {"dense", "bm25"}:
        raise ValueError("single-source ranking must be dense or bm25")
    ranked: list[dict[str, Any]] = []
    for rank, page in enumerate(pages[:limit], 1):
        ranked.append({
            "doc_id": page["doc_id"],
            "page": page["page"],
            "retrieval_score": page["score"],
            "dense_rank": rank if source == "dense" else None,
            "dense_score": page["score"] if source == "dense" else None,
            "bm25_rank": rank if source == "bm25" else None,
            "bm25_score": page["score"] if source == "bm25" else None,
            "related_to_next_page": page.get("related_to_next_page", False),
            "matched_points": page["matched_points"],
        })
    return ranked


def _tokens(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN.finditer(text)]


def bm25_search(
    query: str,
    corpus: list[dict[str, Any]],
    *,
    limit: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    documents = [
        _tokens(str((point.get("payload") or {}).get("embedding_text", ""))) for point in corpus
    ]
    query_tokens = set(_tokens(query))
    if not documents or not query_tokens:
        return []
    frequencies = [Counter(document) for document in documents]
    document_frequency = Counter(
        token for token in query_tokens for counts in frequencies if token in counts
    )
    average_length = sum(map(len, documents)) / len(documents) or 1.0
    scored: list[dict[str, Any]] = []
    for point, tokens, counts in zip(corpus, documents, frequencies, strict=True):
        score = 0.0
        for token in query_tokens:
            frequency = counts[token]
            if not frequency:
                continue
            inverse_frequency = math.log(
                1.0
                + (len(documents) - document_frequency[token] + 0.5)
                / (document_frequency[token] + 0.5)
            )
            denominator = frequency + k1 * (1.0 - b + b * len(tokens) / average_length)
            score += inverse_frequency * frequency * (k1 + 1.0) / denominator
        if score > 0:
            scored.append({"id": str(point["id"]), "score": score, "payload": point["payload"]})
    return sorted(scored, key=lambda point: (-point["score"], point["id"]))[:limit]


def expand_page_groups(
    ranked_pages: list[dict[str, Any]],
    corpus_by_page: dict[tuple[str, int], list[dict[str, Any]]],
    *,
    include_continuation: bool = True,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    for ranked in ranked_pages:
        page_numbers = [ranked["page"]]
        if (
            include_continuation
            and ranked.get("related_to_next_page")
            and (ranked["doc_id"], ranked["page"] + 1) in corpus_by_page
        ):
            page_numbers.append(ranked["page"] + 1)
        group = dict(ranked)
        group["pages"] = [
            {
                "page": page,
                "points": corpus_by_page.get((ranked["doc_id"], page), []),
            }
            for page in page_numbers
        ]
        groups.append(group)
    return groups


def compact_page_groups(
    groups: list[dict[str, Any]], *, max_points: int = 3
) -> list[dict[str, Any]]:
    compact: list[dict[str, Any]] = []
    for group in groups:
        result = {
            key: value for key, value in group.items() if key not in {"pages", "matched_points"}
        }
        result["pages"] = [
            page["page"] if isinstance(page, dict) else page for page in group.get("pages", [])
        ]
        result["matched_points"] = []
        for point in group.get("matched_points", [])[:max_points]:
            payload = point.get("payload") or {}
            result["matched_points"].append({
                "id": str(point["id"]),
                "score": float(point["score"]),
                "chunk_id": payload.get("chunk_id"),
                "content_type": payload.get("content_type"),
                "text": payload.get("text"),
            })
        compact.append(result)
    return compact


def plain_ocr_reference(reference: object) -> str:
    if not isinstance(reference, list):
        raise ValueError("MinerU page reference must be a block list")
    lines: list[str] = []
    for block in reference:
        if not isinstance(block, dict):
            continue
        block_type = str(block.get("type", ""))
        content = block.get("content")
        if block_type in SKIP_TYPES or not isinstance(content, dict):
            continue
        body = _body_text(block_type, content)
        if body:
            lines.append(f"[{block_type}] {body}")
        for field in content:
            if field.endswith(("_caption", "_footnote")):
                supplemental = _field_text(content, field)
                if supplemental:
                    lines.append(f"[{field}] {supplemental}")
    return "\n".join(lines)


def retrieval_context_output(
    results: list[dict[str, Any]],
    render_page: Callable[[str, int], bytes] | None = None,
    page_reference: Callable[[str, int], object] | None = None,
    *,
    include_ocr_text: bool = True,
    ocr_format: str = "raw_json",
) -> list[Any]:
    if include_ocr_text and page_reference is None:
        raise ValueError("page_reference is required when ocr text is included")
    if ocr_format not in AGENT_OCR_FORMATS:
        raise ValueError(f"unknown Agent OCR format: {ocr_format}")
    parts: list[Any] = []
    text = ["<retrieved_evidences>"]
    for rank, result in enumerate(results, 1):
        doc_id = str(result.get("doc_id", ""))
        pages = [int(page) for page in result.get("pages", [])]
        primary_page = int(result.get("page", pages[0] if pages else 0))
        text.extend([
            f'<evidence index="{rank}">',
            f"<pages>{json.dumps(pages)}</pages>",
        ])
        if include_ocr_text:
            text.append("<ocr_reference_text>")
            reference = page_reference(doc_id, primary_page)
            text.append(
                plain_ocr_reference(reference)
                if ocr_format == "plain_text"
                else json.dumps(reference, ensure_ascii=False)
            )
            text.append("</ocr_reference_text>")
        text.append(f'<page_image page="{primary_page}">')
        parts.append(ToolOutputText(text="\n".join(text)))
        text = ["</page_image>"]
        if render_page is not None:
            parts.append(
                ToolOutputImage(
                    image_url="data:image/jpeg;base64,"
                    + base64.b64encode(render_page(doc_id, primary_page)).decode(),
                    detail="high",
                )
            )
        for continuation_page in pages:
            if continuation_page == primary_page:
                continue
            text.append(f'<continuation_page_image page="{continuation_page}">')
            parts.append(ToolOutputText(text="\n".join(text)))
            text = ["</continuation_page_image>"]
            if render_page is not None:
                parts.append(
                    ToolOutputImage(
                        image_url="data:image/jpeg;base64,"
                        + base64.b64encode(render_page(doc_id, continuation_page)).decode(),
                        detail="high",
                    )
                )
        text.append("</evidence>")
    text.append("</retrieved_evidences>")
    parts.append(ToolOutputText(text="\n".join(text)))
    return parts


def identify_results(
    results: list[dict[str, Any]], search_number: int, question: str, first_evidence: int
) -> tuple[str, list[dict[str, Any]]]:
    search_id = f"search_{search_number}"
    for rank, result in enumerate(results, 1):
        result["result_id"] = f"{question}_evidence_{first_evidence + rank - 1}"
        result["returned_rank"] = rank
    return search_id, results


class QdrantRetriever:

    def __init__(
        self,
        client: Any,
        collection: str,
        top_k: int,
        exact: bool,
        vector_size: int,
        embed_query: Callable[[str], list[float]],
        *,
        retrieval_method: str = "rrf",
        point_top_k: int | None = None,
        rrf_k: int = 60,
        corpus_batch_size: int = 256,
        document_id: str | None = None,
        include_continuation: bool = True,
        candidate_content_type: str | None = None,
    ) -> None:
        self.client, self.collection, self.top_k, self.exact, self.vector_size, self.embed_query = (
            client,
            collection,
            top_k,
            exact,
            vector_size,
            embed_query,
        )
        self.point_top_k = point_top_k or top_k * 5
        if retrieval_method not in RETRIEVAL_METHODS:
            raise ValueError(f"retrieval_method must be one of {sorted(RETRIEVAL_METHODS)}")
        self.retrieval_method = retrieval_method
        self.rrf_k = rrf_k
        self.corpus_batch_size = corpus_batch_size
        self.document_id = document_id
        self.include_continuation = include_continuation
        if candidate_content_type is not None and not candidate_content_type.strip():
            raise ValueError("candidate_content_type must be null or a non-empty string")
        self.candidate_content_type = candidate_content_type
        self._corpus: list[dict[str, Any]] | None = None
        self._search_local = threading.local()

    @property
    def last_rrf_candidates(self) -> list[dict[str, Any]]:
        return getattr(self._search_local, "rrf_candidates", [])

    def _load_corpus(self) -> list[dict[str, Any]]:
        if self._corpus is not None:
            return self._corpus
        points: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            batch, next_offset = _request_with_retries(
                lambda: self.client.scroll(
                    collection_name=self.collection,
                    limit=self.corpus_batch_size,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            )
            points.extend({"id": str(point.id), "payload": point.payload or {}} for point in batch)
            if next_offset is None:
                break
            if next_offset == offset:
                raise RuntimeError("Qdrant scroll returned a repeated offset")
            offset = next_offset
        self._corpus = [
            point
            for point in points
            if self.document_id is None
            or (point.get("payload") or {}).get("doc_id") == self.document_id
        ]
        return self._corpus

    def _candidate_corpus(self, corpus: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.candidate_content_type is None:
            return corpus
        if self.candidate_content_type == EXCLUDE_PAGE_REPRESENTATION:
            return [
                point for point in corpus
                if (point.get("payload") or {}).get("content_type") != "page_representation"
            ]
        return [
            point
            for point in corpus
            if (point.get("payload") or {}).get("content_type") == self.candidate_content_type
        ]

    @staticmethod
    def _evidence_corpus(corpus: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            point
            for point in corpus
            if (point.get("payload") or {}).get("content_type") not in RECALL_ONLY_CONTENT_TYPES
        ]

    @staticmethod
    def _replace_recall_matches_with_evidence(groups: list[dict[str, Any]]) -> None:
        for group in groups:
            matched = [
                point
                for point in group.get("matched_points", [])
                if (point.get("payload") or {}).get("content_type") not in RECALL_ONLY_CONTENT_TYPES
            ]
            if not matched:
                primary = next(
                    (
                        page
                        for page in group.get("pages", [])
                        if page.get("page") == group.get("page")
                    ),
                    None,
                )
                matched = [
                    {**point, "score": float(point.get("score", 0.0))}
                    for point in (primary or {}).get("points", [])
                ]
            group["matched_points"] = matched

    def search(self, query: str) -> list[dict[str, Any]]:
        params: Any = {"exact": self.exact}
        if self.client.__class__.__module__.startswith("qdrant_client"):
            from qdrant_client.models import SearchParams

            params = SearchParams(exact=self.exact)
        query_filter = None
        if (self.document_id or self.candidate_content_type) and self.client.__class__.__module__.startswith("qdrant_client"):
            from qdrant_client.models import FieldCondition, Filter, MatchValue

            conditions = []
            if self.document_id:
                conditions.append(
                    FieldCondition(key="doc_id", match=MatchValue(value=self.document_id))
                )
            if self.candidate_content_type == EXCLUDE_PAGE_REPRESENTATION:
                query_filter = Filter(
                    must=conditions,
                    must_not=[FieldCondition(key="content_type", match=MatchValue(value="page_representation"))],
                )
            elif self.candidate_content_type:
                conditions.append(
                    FieldCondition(
                        key="content_type",
                        match=MatchValue(value=self.candidate_content_type),
                    )
                )
            if query_filter is None:
                query_filter = Filter(must=conditions)
        dense_points: list[dict[str, Any]] = []
        if self.retrieval_method in {"dense", "rrf"}:
            vector = self.embed_query(query)
            if len(vector) != self.vector_size:
                raise ValueError("query embedding dimension does not match the artifact")
            if hasattr(self.client, "query_points"):
                query_args = {"query_filter": query_filter} if query_filter is not None else {}
                result = _request_with_retries(
                    lambda: self.client.query_points(
                        collection_name=self.collection,
                        query=vector,
                        limit=self.point_top_k,
                        search_params=params,
                        **query_args,
                    )
                )
                points = result.points
            else:
                search_args = {"query_filter": query_filter} if query_filter is not None else {}
                points = _request_with_retries(
                    lambda: self.client.search(
                        collection_name=self.collection,
                        query_vector=vector,
                        limit=self.point_top_k,
                        search_params=params,
                        **search_args,
                    )
                )
            dense_points = [
                {"id": str(point.id), "score": point.score, "payload": point.payload}
                for point in points
            ]
        corpus = self._load_corpus()
        bm25_points = (
            bm25_search(query, self._candidate_corpus(corpus), limit=self.point_top_k)
            if self.retrieval_method in {"bm25", "rrf"}
            else []
        )
        if self.retrieval_method == "rrf":
            fused_points = reciprocal_rank_fusion_points(
                dense_points, bm25_points, rrf_k=self.rrf_k, limit=self.point_top_k
            )
            ranked = aggregate_pages(fused_points)[: self.top_k]
            for page in ranked:
                page["rrf_score"] = page.pop("score")
                page["retrieval_score"] = page["rrf_score"]
        else:
            source_pages = aggregate_pages(
                dense_points if self.retrieval_method == "dense" else bm25_points
            )
            ranked = rank_single_source_pages(
                source_pages,
                source=self.retrieval_method,
                limit=self.top_k,
            )
        self._search_local.rrf_candidates = [
            {
                "doc_id": page["doc_id"],
                "pages": [page["page"]],
                "rank": rank,
                "retrieval_method": self.retrieval_method,
                "retrieval_score": page.get("retrieval_score", page.get("rrf_score")),
                "rrf_score": page.get("rrf_score"),
                "dense_rank": page.get("dense_rank"),
                "dense_score": page.get("dense_score"),
                "bm25_rank": page.get("bm25_rank"),
                "bm25_score": page.get("bm25_score"),
            }
            for rank, page in enumerate(ranked, 1)
        ]
        if not ranked:
            reason = classify_empty_recall(
                self._candidate_corpus(corpus), dense_points, self.retrieval_method
            )
            if reason != "no_token_match":
                raise RetrievalServiceError(
                    f"retrieval returned no candidates for {self.document_id!r} ({reason})"
                )
        corpus_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for point in self._evidence_corpus(corpus):
            payload = point["payload"]
            meta = payload.get("meta_info") or {}
            if isinstance(payload.get("doc_id"), str) and type(meta.get("page")) is int:
                corpus_by_page[(payload["doc_id"], meta["page"])].append(point)
        groups = expand_page_groups(
            ranked, corpus_by_page, include_continuation=self.include_continuation
        )
        self._replace_recall_matches_with_evidence(groups)
        return compact_page_groups(groups)

    def search_page(self, page: int | list[int]) -> list[dict[str, Any]]:
        requested_pages = [page] if type(page) is int else page
        if (
            not isinstance(requested_pages, list)
            or not requested_pages
            or any(type(item) is not int or item < 1 for item in requested_pages)
        ):
            raise ValueError(
                "page must be a positive integer or a non-empty list of positive integers"
            )
        requested_pages = list(dict.fromkeys(requested_pages))
        if self.document_id is None:
            raise ValueError("exact page retrieval requires document scope")
        corpus_by_page: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for point in self._load_corpus():
            payload = point.get("payload") or {}
            meta = payload.get("meta_info") or {}
            if isinstance(payload.get("doc_id"), str) and type(meta.get("page")) is int:
                corpus_by_page[(payload["doc_id"], meta["page"])].append({**point, "score": 0.0})
        self._search_local.rrf_candidates = []
        ranked = []
        for requested_page in requested_pages:
            points = corpus_by_page.get((self.document_id, requested_page), [])
            if not points:
                continue
            ranked.append({
                "doc_id": self.document_id,
                "page": requested_page,
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
                "related_to_next_page": any(
                    bool((point["payload"].get("meta_info") or {}).get("related_to_next_page"))
                    for point in points
                ),
                "matched_points": points,
                "retrieval_rank": len(ranked) + 1,
                "retrieval_mode": "exact_page",
                "requested_page": requested_page,
            })
        if not ranked:
            return []
        groups = expand_page_groups(
            ranked, corpus_by_page, include_continuation=self.include_continuation
        )
        self._replace_recall_matches_with_evidence(groups)
        return compact_page_groups(groups)


def search_documents_failure_message(context: Any, error: Exception) -> str | None:
    if not isinstance(error, ModelBehaviorError):
        return None
    return (
        f"search_documents call rejected: {error}\n"
        "Arguments must be one JSON object: "
        '{"query": "<search text>"} for a keyword search, or '
        '{"page": <page number>} / {"page": [<page number>, ...]} to reread exact pages.\n'
        "Page numbers are numbers, not text: send {\"page\": [22, 23]}, "
        "never {\"page\": \"[22, 23]\"} and never an empty list.\n"
        "Fix the arguments and call search_documents again."
    )


def search_documents_tool(
    retriever: QdrantRetriever,
    admit: Callable[[], None],
    record_results: Callable[[list[dict[str, Any]]], None] | None = None,
    record_rewrite: Callable[[str, str], None] | None = None,
    record_search: Callable[..., None] | None = None,
    default_query: str = "",
    record_support: Callable[[list[dict[str, Any]]], None] | None = None,
    next_search_number: Callable[[], int] | None = None,
    max_searches: int = 5,
    render_page: Callable[[str, int], bytes] | None = None,
    page_reference: Callable[[str, int], object] | None = None,
    evidence_question: str = "question",
    include_ocr_text: bool = True,
    ocr_format: str = "raw_json",
) -> Any:
    if max_searches < 1:
        raise ValueError("max_searches must be positive")
    if render_page is not None and page_reference is None:
        raise ValueError("page_reference is required when render_page is configured")
    if ocr_format not in AGENT_OCR_FORMATS:
        raise ValueError(f"unknown Agent OCR format: {ocr_format}")
    seen_queries: set[str] = set()
    search_calls = 0
    next_evidence = 1

    @function_tool(
        name_override="search_documents",
        failure_error_function=search_documents_failure_message,
        strict_mode=False,
    )
    def search_documents(query: str | None = None, page: int | list[int] | None = None) -> str:
        nonlocal search_calls, next_evidence
        admit()
        if page is not None and (
            not isinstance(page, (int, list))
            or isinstance(page, bool)
            or (isinstance(page, list) and not page)
            or (isinstance(page, list) and any(type(item) is not int or item < 1 for item in page))
            or (type(page) is int and page < 1)
        ):
            return json.dumps(
                {
                    "ok": False,
                    "error": "page must be a positive integer or a non-empty list of positive integers",
                },
                ensure_ascii=False,
            )
        supplied_query = query if isinstance(query, str) else ""
        has_query = bool(supplied_query.strip())
        if has_query == (page is not None):
            return json.dumps(
                {
                    "ok": False,
                    "error": "provide exactly one of query or page",
                    "instruction": "Use query for configured retrieval or page for exact-page retrieval, never both or neither. page may be one positive integer or a list of positive integers.",
                },
                ensure_ascii=False,
            )
        if search_calls >= max_searches:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"search_documents call limit reached ({max_searches})",
                    "instruction": "Stop searching and complete the current task using the evidence collected so far while preserving unresolved gaps.",
                },
                ensure_ascii=False,
            )
        search_calls += 1
        source_query = supplied_query or default_query or f"page {page}"
        rewritten = source_query
        if record_rewrite is not None:
            record_rewrite(source_query, rewritten)
        if page is None and rewritten in seen_queries:
            return json.dumps(
                {
                    "duplicate_query": rewritten,
                    "page": page,
                    "do_not_search_again": True,
                    "instruction": (
                        "Use the evidence already returned for this query. If evidence remains "
                        "incomplete and budget remains, use a materially different query or an "
                        "exact page; otherwise complete the current task."
                    ),
                },
                ensure_ascii=False,
            )
        try:
            results = (
                retriever.search_page(page)
                if page is not None
                else retriever.search(rewritten)
            )
        except RetrievalServiceError:
            raise
        except Exception as error:
            raise RetrievalServiceError(f"document retrieval failed: {error}") from error
        if not results:
            return PAGE_NOT_FOUND_MESSAGE if page is not None else EMPTY_RETRIEVAL_MESSAGE
        search_number = next_search_number() if next_search_number is not None else search_calls
        search_id, results = identify_results(
            results, search_number, evidence_question, next_evidence
        )
        next_evidence += len(results)
        if page is None:
            seen_queries.add(rewritten)
        if record_results is not None:
            record_results(results)
        if record_support is not None:
            record_support(results)
        if record_search is not None:
            retrieval_method = getattr(retriever, "retrieval_method", "rrf")
            record_search(
                search_id=search_id,
                source_query=source_query,
                rewritten_query=rewritten,
                retrieval_mode=("exact_page" if page is not None else retrieval_method),
                requested_page=page,
                top_result_id=results[0]["result_id"] if results else None,
                rrf_candidates=retriever.last_rrf_candidates,
                retrieval_candidates=retriever.last_rrf_candidates,
                results=results,
            )
        if render_page is None:
            return json.dumps(results, ensure_ascii=False)
        return retrieval_context_output(
            results,
            render_page,
            page_reference,
            include_ocr_text=include_ocr_text,
            ocr_format=ocr_format,
        )

    return search_documents

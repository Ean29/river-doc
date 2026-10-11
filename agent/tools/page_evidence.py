
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..doc_processing.prepare_pages import _page_records, _render_page


class PageEvidenceRenderer:

    def __init__(self, document_root: Path) -> None:
        self.document_root = document_root.resolve()
        self._records: dict[str, dict[int, dict[str, Any]]] = {}

    def _document_records(self, doc_id: str) -> dict[int, dict[str, Any]]:
        if doc_id in self._records:
            return self._records[doc_id]
        candidates = (self.document_root / Path(doc_id).stem, self.document_root / doc_id)
        document = next((path for path in candidates if (path / "_SUCCESS.json").is_file()), None)
        if document is None or self.document_root not in document.resolve().parents:
            raise ValueError(f"document output not found for {doc_id!r}")
        _, records = _page_records(document)
        self._records[doc_id] = {record["page"]: record for record in records}
        return self._records[doc_id]

    def render_page(self, doc_id: str, page: int) -> bytes:
        record = self._document_records(doc_id).get(page)
        if record is None:
            raise ValueError(f"page {page} not found for {doc_id!r}")
        return _render_page(record["pdf"], record["local_page"])

    def page_reference(self, doc_id: str, page: int) -> list[dict[str, Any]]:
        record = self._document_records(doc_id).get(page)
        if record is None:
            raise ValueError(f"page {page} not found for {doc_id!r}")
        return record["blocks"]

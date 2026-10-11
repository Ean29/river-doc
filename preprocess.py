
from __future__ import annotations

import argparse
import ast
import hashlib
import ipaddress
import json
import os
import shutil
import sys
import time
import zipfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import requests
import urllib3
from dns import resolver


SCRIPT_DIR = Path(__file__).resolve().parent
MMLONGBENCH_DATASET = "mmlongbench-doc"
LONGDOCURL_DATASET = "longdocurl"
DATASET_ROOT = SCRIPT_DIR / "data" / MMLONGBENCH_DATASET
DATASET_ROOTS = {
    MMLONGBENCH_DATASET: DATASET_ROOT,
    LONGDOCURL_DATASET: SCRIPT_DIR / "data" / LONGDOCURL_DATASET,
}
BACKEND = "mineru-precision-api-v4"
MODEL_VERSION = "vlm"


@dataclass(frozen=True)
class Chunk:
    number: int
    path: Path
    first_page: int
    last_page: int

    @property
    def key(self) -> str:
        return f"chunk_{self.number:04d}"


def find_parquet(dataset_root: Path, parquet: Path | None) -> Path:
    if parquet is not None:
        path = parquet.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Parquet not found: {path}")
        return path
    matches = sorted(dataset_root.glob("raw/hf-*/train-*.parquet"))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one parquet under {dataset_root / 'raw'}, found {len(matches)}. "
            "Pass --parquet explicitly."
        )
    return matches[0]


def load_rows(parquet: Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(parquet).to_pylist()


def parse_list_field(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value
    return list(parsed) if isinstance(parsed, (list, tuple)) else value


def relative_to(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


LONGDOCURL_QA_FILE = "raw/LongDocURL_public_with_subtask_category.jsonl"


def load_longdocurl_rows(dataset_root: Path) -> list[dict[str, Any]]:
    qa_file = dataset_root / LONGDOCURL_QA_FILE
    if not qa_file.is_file():
        raise FileNotFoundError(f"LongDocURL QA file not found: {qa_file}")
    rows: list[dict[str, Any]] = []
    for line in qa_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        official = json.loads(line)
        doc_no = str(official["doc_no"])
        rows.append(
            {
                "doc_id": f"{doc_no}.pdf",
                "question": official["question"],
                "answer": official["answer"],
                "evidence_pages": official.get("evidence_pages") or [],
                "evidence_sources": official.get("evidence_sources") or [],
                "answer_format": official.get("answer_format"),
                "task_tag": official.get("task_tag"),
                "question_type": official.get("question_type"),
                "sub_task": parse_list_field(official.get("subTask")),
                "total_pages": official.get("total_pages"),
                "start_end_idx": official.get("start_end_idx"),
                "detailed_evidences": official.get("detailed_evidences"),
                "source_question_id": official.get("question_id"),
            }
        )
    return rows


def dataset_revision(dataset_root: Path) -> str:
    meta = dataset_root / "raw" / "hf_dataset_api.json"
    if not meta.is_file():
        return "unknown"
    try:
        return str(json.loads(meta.read_text(encoding="utf-8")).get("sha") or "unknown")
    except (OSError, json.JSONDecodeError):
        return "unknown"


def parquet_revision(parquet: Path) -> str:
    for parent in parquet.parents:
        if parent.name.startswith("hf-"):
            return parent.name[3:]
    return "unknown"


def success_is_vlm_api(parsed_dir: Path) -> bool:
    marker = parsed_dir / "_SUCCESS.json"
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return data.get("backend") == BACKEND and data.get("model_version") == MODEL_VERSION


def build_records(
    rows: list[dict[str, Any]],
    pdf_root: Path,
    dataset_root: Path,
    output_root: Path,
    dataset: str,
    revision: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    question_ids_by_doc: dict[str, list[str]] = defaultdict(list)
    questions: list[dict[str, Any]] = []
    stem_to_doc_id: dict[str, str] = {}
    for index, row in enumerate(rows):
        doc_id = str(row["doc_id"])
        doc_key = Path(doc_id).stem
        previous = stem_to_doc_id.setdefault(doc_key, doc_id)
        if previous != doc_id:
            raise RuntimeError(f"PDF stem collision: {previous!r} and {doc_id!r}")
        question_id = f"q{index:05d}"
        question_ids_by_doc[doc_id].append(question_id)
        record = dict(row)
        record.update(
            {
                "question_id": question_id,
                "source_index": index,
                "doc_key": doc_key,
                "dataset": dataset,
                "dataset_revision": revision,
                "source_pdf": relative_to(pdf_root / doc_id, dataset_root),
                "parsed_dir": relative_to(output_root / "documents" / doc_key, SCRIPT_DIR),
            }
        )
        record["evidence_pages"] = parse_list_field(record.get("evidence_pages"))
        record["evidence_sources"] = parse_list_field(record.get("evidence_sources"))
        questions.append(record)

    documents = []
    for doc_id, question_ids in question_ids_by_doc.items():
        doc_key = Path(doc_id).stem
        source_pdf = pdf_root / doc_id
        if not source_pdf.is_file():
            raise FileNotFoundError(f"PDF referenced by dataset is missing: {source_pdf}")
        parsed_dir = output_root / "documents" / doc_key
        documents.append(
            {
                "doc_id": doc_id,
                "doc_key": doc_key,
                "dataset": dataset,
                "dataset_revision": revision,
                "source_pdf": relative_to(source_pdf, dataset_root),
                "parsed_dir": relative_to(parsed_dir, SCRIPT_DIR),
                "question_count": len(question_ids),
                "question_ids": question_ids,
                "parsed": success_is_vlm_api(parsed_dir),
            }
        )
    return questions, documents


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_chunks(source_pdf: Path, chunks_root: Path, page_limit: int) -> list[Chunk]:
    from pypdf import PdfReader, PdfWriter

    reader = PdfReader(source_pdf)
    page_count = len(reader.pages)
    if page_count <= page_limit:
        return [Chunk(1, source_pdf, 1, page_count)]
    chunks_root.mkdir(parents=True, exist_ok=True)
    chunks = []
    for number, start in enumerate(range(0, page_count, page_limit), start=1):
        end = min(start + page_limit, page_count)
        chunk_path = chunks_root / f"chunk_{number:04d}_pages_{start + 1}-{end}.pdf"
        if not chunk_path.is_file():
            writer = PdfWriter()
            for page in reader.pages[start:end]:
                writer.add_page(page)
            temporary = chunk_path.with_suffix(".pdf.tmp")
            with temporary.open("wb") as stream:
                writer.write(stream)
            temporary.replace(chunk_path)
        chunks.append(Chunk(number, chunk_path, start + 1, end))
    return chunks


def load_existing_chunks(
    source_pdf: Path,
    parsed_dir: Path,
    chunks_root: Path,
    page_limit: int | None = None,
) -> list[Chunk] | None:
    chunk_dirs = sorted(path for path in (parsed_dir / "chunks").glob("chunk_*") if path.is_dir())
    if not chunk_dirs:
        return None

    from pypdf import PdfReader

    page_count = len(PdfReader(source_pdf).pages)
    chunks: list[Chunk] = []
    expected_number = 1
    expected_page = 1
    for chunk_dir in chunk_dirs:
        try:
            number = int(chunk_dir.name.removeprefix("chunk_"))
        except ValueError as exc:
            raise RuntimeError(f"Invalid existing chunk directory: {chunk_dir}") from exc
        if number != expected_number:
            raise RuntimeError(f"Existing chunk numbering is not contiguous: {chunk_dir}")
        metadata_path = chunk_dir / "_SUCCESS.json"
        if not metadata_path.is_file():
            metadata_path = chunk_dir / "_API_TASK.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            first_page = int(metadata["first_page"])
            last_page = int(metadata["last_page"])
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Existing chunk has no usable page range: {chunk_dir}") from exc
        if first_page != expected_page or last_page < first_page or last_page > page_count:
            raise RuntimeError(f"Existing chunk page ranges are not contiguous: {chunk_dir}")
        chunk_path = source_pdf if first_page == 1 and last_page == page_count else (
            chunks_root / f"chunk_{number:04d}_pages_{first_page}-{last_page}.pdf"
        )
        if not chunk_path.is_file():
            raise RuntimeError(f"Existing chunk source PDF is missing: {chunk_path}")
        chunks.append(Chunk(number, chunk_path, first_page, last_page))
        expected_number += 1
        expected_page = last_page + 1
    if expected_page != page_count + 1:
        if page_limit is None:
            raise RuntimeError(f"Existing chunks do not cover all pages of {source_pdf}")
        for first_page in range(expected_page, page_count + 1, page_limit):
            last_page = min(first_page + page_limit - 1, page_count)
            chunk_path = write_chunk_range(
                source_pdf, chunks_root, expected_number, first_page, last_page
            )
            chunks.append(Chunk(expected_number, chunk_path, first_page, last_page))
            expected_number += 1
        expected_page = page_count + 1
    return chunks


def write_chunk_range(
    source_pdf: Path, chunks_root: Path, number: int, first_page: int, last_page: int
) -> Path:
    from pypdf import PdfReader, PdfWriter

    chunks_root.mkdir(parents=True, exist_ok=True)
    destination = chunks_root / f"chunk_{number:04d}_pages_{first_page}-{last_page}.pdf"
    if destination.is_file():
        return destination
    reader = PdfReader(source_pdf)
    writer = PdfWriter()
    for page in reader.pages[first_page - 1 : last_page]:
        writer.add_page(page)
    temporary = destination.with_suffix(".pdf.tmp")
    with temporary.open("wb") as stream:
        writer.write(stream)
    temporary.replace(destination)
    return destination


def prepare_force_chunks(
    source_pdf: Path,
    parsed_dir: Path,
    chunks_root: Path,
    page_limit: int,
    source_hash: str,
) -> tuple[list[Chunk], set[int]]:
    persisted = load_existing_chunks(source_pdf, parsed_dir, chunks_root, page_limit)
    if not persisted:
        return make_chunks(source_pdf, chunks_root, page_limit), set()

    preserved: list[Chunk] = []
    failed_ranges: list[tuple[int, int]] = []
    failed_seen = False
    for chunk in persisted:
        chunk_dir = parsed_dir / "chunks" / chunk.key
        marker_path = chunk_dir / "_SUCCESS.json"
        complete = False
        if marker_path.is_file():
            try:
                marker = json.loads(marker_path.read_text(encoding="utf-8"))
                result_dir = chunk_dir / marker.get("result_dir", "result")
                complete = (
                    marker.get("backend") == BACKEND
                    and marker.get("model_version") == MODEL_VERSION
                    and marker.get("source_sha256") == source_hash
                    and marker.get("first_page") == chunk.first_page
                    and marker.get("last_page") == chunk.last_page
                    and (chunk_dir / "result.zip").is_file()
                    and any(path.is_file() and path.stat().st_size for path in result_dir.rglob("full.md"))
                )
            except (OSError, TypeError, AttributeError, json.JSONDecodeError):
                complete = False
        if complete:
            if failed_seen:
                raise RuntimeError(
                    f"Cannot safely split non-suffix failed chunks for {source_pdf}; "
                    "resolve later successful chunks first"
                )
            preserved.append(chunk)
            continue
        failed_seen = True
        failed_ranges.append((chunk.first_page, chunk.last_page))

    if not failed_ranges:
        return persisted, {chunk.number for chunk in preserved}

    for chunk in persisted[len(preserved) :]:
        shutil.rmtree(parsed_dir / "chunks" / chunk.key, ignore_errors=True)

    chunks = list(preserved)
    number = len(chunks) + 1
    for first_page, last_page in failed_ranges:
        for start in range(first_page, last_page + 1, page_limit):
            end = min(start + page_limit - 1, last_page)
            path = write_chunk_range(source_pdf, chunks_root, number, start, end)
            chunks.append(Chunk(number, path, start, end))
            number += 1
    return chunks, {chunk.number for chunk in preserved}


class MinerUApi:
    def __init__(
        self, token: str, base_url: str, request_timeout: float, retries: int, retry_delay: float
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout
        self.retries = retries
        self.retry_delay = retry_delay
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token}"})

    def request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                response = self.session.request(method, url, timeout=self.request_timeout, **kwargs)
                if response.status_code >= 500:
                    raise requests.HTTPError(
                        f"HTTP {response.status_code}: {response.text[:500]}", response=response
                    )
                response.raise_for_status()
                return response
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.retries:
                    raise
                time.sleep(self.retry_delay)
        raise RuntimeError("unreachable") from last_error

    def api_json(self, method: str, endpoint: str, **kwargs: Any) -> dict[str, Any]:
        response = self.request(method, f"{self.base_url}{endpoint}", **kwargs)
        payload = response.json()
        if payload.get("code") != 0:
            raise RuntimeError(
                f"MinerU API error {payload.get('code')}: {payload.get('msg', 'unknown error')}"
            )
        return payload

    def create_upload(self, chunk: Chunk, data_id: str, language: str, ocr: bool) -> dict[str, Any]:
        payload = {
            "files": [{"name": chunk.path.name, "data_id": data_id, "is_ocr": ocr}],
            "model_version": MODEL_VERSION,
            "enable_formula": True,
            "enable_table": True,
            "language": language,
        }
        result = self.api_json("POST", "/api/v4/file-urls/batch", json=payload)
        data = result["data"]
        return {"batch_id": data["batch_id"], "upload_url": data["file_urls"][0]}

    def upload(self, upload_url: str, path: Path) -> None:
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                with path.open("rb") as stream:
                    response = requests.put(upload_url, data=stream, timeout=self.request_timeout)
                response.raise_for_status()
                return
            except requests.RequestException as exc:
                last_error = exc
                if attempt >= self.retries:
                    raise
                time.sleep(self.retry_delay)
        raise RuntimeError("unreachable") from last_error

    def poll(self, batch_id: str, poll_interval: float, task_timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + task_timeout
        last_state = ""
        while time.monotonic() < deadline:
            payload = self.api_json("GET", f"/api/v4/extract-results/batch/{batch_id}")
            results = payload["data"].get("extract_result", [])
            if results:
                result = results[0]
                state = result.get("state", "unknown")
                progress = result.get("extract_progress") or {}
                progress_text = ""
                if progress:
                    progress_text = (
                        f" {progress.get('extracted_pages', '?')}/{progress.get('total_pages', '?')} pages"
                    )
                current = f"{state}{progress_text}"
                if current != last_state:
                    print(f"MinerU batch {batch_id}: {current}")
                    last_state = current
                if state == "done":
                    return result
                if state == "failed":
                    raise RuntimeError(result.get("err_msg") or "MinerU extraction failed")
            time.sleep(poll_interval)
        raise TimeoutError(f"Timed out waiting for MinerU batch {batch_id}")

    def download_zip(self, url: str, destination: Path) -> None:
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        for attempt in range(self.retries + 1):
            try:
                with requests.get(
                    url, stream=True, timeout=self.request_timeout
                ) as response, temporary.open("wb") as stream:
                    response.raise_for_status()
                    for block in response.iter_content(1024 * 1024):
                        if block:
                            stream.write(block)
                if not zipfile.is_zipfile(temporary):
                    raise RuntimeError("Downloaded MinerU result is not a valid ZIP archive")
                temporary.replace(destination)
                return
            except (OSError, RuntimeError, requests.RequestException):
                temporary.unlink(missing_ok=True)
                try:
                    self.download_zip_via_public_dns(url, temporary)
                    if not zipfile.is_zipfile(temporary):
                        raise RuntimeError("Downloaded MinerU result is not a valid ZIP archive")
                    temporary.replace(destination)
                    return
                except (OSError, RuntimeError, requests.RequestException, urllib3.exceptions.HTTPError):
                    temporary.unlink(missing_ok=True)
                    if attempt >= self.retries:
                        raise
                    time.sleep(self.retry_delay)

    def download_zip_via_public_dns(self, url: str, destination: Path) -> None:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname:
            raise RuntimeError(f"Expected an HTTPS MinerU result URL, got: {url}")
        public_resolver = resolver.Resolver(configure=False)
        public_resolver.nameservers = ["1.1.1.1", "8.8.8.8"]
        public_resolver.timeout = min(self.request_timeout, 10)
        public_resolver.lifetime = min(self.request_timeout, 30)
        addresses = []
        for answer in public_resolver.resolve(parsed.hostname, "A"):
            try:
                address = ipaddress.ip_address(answer.address)
            except (AttributeError, ValueError):
                continue
            if address.version == 4 and address.is_global:
                addresses.append(str(address))
        if not addresses:
            raise RuntimeError(f"Public DNS returned no usable IPv4 address for {parsed.hostname}")

        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        last_error: Exception | None = None
        for address in addresses:
            pool = urllib3.HTTPSConnectionPool(
                address,
                port=443,
                assert_hostname=parsed.hostname,
                server_hostname=parsed.hostname,
                timeout=urllib3.Timeout(
                    connect=self.request_timeout, read=self.request_timeout
                ),
                retries=False,
            )
            try:
                result = pool.request(
                    "GET", path, headers={"Host": parsed.hostname}, preload_content=False
                )
                if result.status != 200:
                    raise RuntimeError(f"CDN returned HTTP {result.status} via {address}")
                with destination.open("wb") as stream:
                    while block := result.read(1024 * 1024):
                        stream.write(block)
                result.release_conn()
                return
            except (OSError, RuntimeError, urllib3.exceptions.HTTPError) as exc:
                last_error = exc
                destination.unlink(missing_ok=True)
            finally:
                pool.close()
        raise RuntimeError(f"All public CDN addresses failed for {parsed.hostname}") from last_error


def safe_extract_zip(archive: Path, destination: Path) -> None:
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    temporary.mkdir(parents=True)
    try:
        with zipfile.ZipFile(archive) as zipped:
            root = temporary.resolve()
            for member in zipped.infolist():
                target = (temporary / member.filename).resolve()
                if target != root and root not in target.parents:
                    raise RuntimeError(f"Unsafe path in MinerU ZIP: {member.filename}")
            zipped.extractall(temporary)
        if destination.exists():
            shutil.rmtree(destination)
        temporary.replace(destination)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def process_chunk(
    api: MinerUApi,
    chunk: Chunk,
    document: dict[str, Any],
    parsed_dir: Path,
    source_hash: str,
    language: str,
    ocr: bool,
    poll_interval: float,
    task_timeout: float,
    force: bool,
) -> dict[str, Any]:
    chunk_dir = parsed_dir / "chunks" / chunk.key
    task_path = chunk_dir / "_API_TASK.json"
    success_path = chunk_dir / "_SUCCESS.json"
    if success_path.is_file() and not force:
        success = json.loads(success_path.read_text(encoding="utf-8"))
        if success.get("source_sha256") != source_hash:
            raise RuntimeError(f"Source changed for {document['doc_id']}; use --force")
        if (
            success.get("first_page") != chunk.first_page
            or success.get("last_page") != chunk.last_page
        ):
            raise RuntimeError(
                f"Existing API result range differs for {document['doc_id']} {chunk.key}; "
                "resume with its persisted chunk plan or use --force"
            )
        return success
    if force and chunk_dir.exists():
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    data_id = f"{hashlib.sha256(document['doc_id'].encode()).hexdigest()[:20]}_{chunk.key}"
    if task_path.is_file():
        task = json.loads(task_path.read_text(encoding="utf-8"))
    else:
        created = api.create_upload(chunk, data_id, language, ocr)
        task = {
            "backend": BACKEND,
            "model_version": MODEL_VERSION,
            "batch_id": created["batch_id"],
            "upload_url": created["upload_url"],
            "uploaded": False,
            "data_id": data_id,
            "source_sha256": source_hash,
            "first_page": chunk.first_page,
            "last_page": chunk.last_page,
        }
        write_json(task_path, task)
        task_path.chmod(0o600)
    if task.get("source_sha256") != source_hash:
        raise RuntimeError(f"Stale API task for {document['doc_id']}; use --force")
    if (
        task.get("first_page") != chunk.first_page
        or task.get("last_page") != chunk.last_page
    ):
        raise RuntimeError(
            f"Existing API task range differs for {document['doc_id']} {chunk.key}; use --force"
        )
    if not task.get("uploaded"):
        api.upload(task["upload_url"], chunk.path)
        task["uploaded"] = True
        write_json(task_path, task)
        task_path.chmod(0o600)

    result = api.poll(task["batch_id"], poll_interval, task_timeout)
    archive = chunk_dir / "result.zip"
    api.download_zip(result["full_zip_url"], archive)
    safe_extract_zip(archive, chunk_dir / "result")
    success = {
        "backend": BACKEND,
        "model_version": MODEL_VERSION,
        "batch_id": task["batch_id"],
        "source_sha256": source_hash,
        "first_page": chunk.first_page,
        "last_page": chunk.last_page,
        "result_dir": "result",
    }
    write_json(success_path, success)
    return success


def assemble_document(parsed_dir: Path, chunks: list[dict[str, Any]]) -> None:
    parts = []
    for number, chunk in enumerate(chunks, start=1):
        result_dir = parsed_dir / "chunks" / f"chunk_{number:04d}" / "result"
        markdown_files = sorted(result_dir.rglob("full.md")) or sorted(result_dir.rglob("*.md"))
        if not markdown_files:
            raise RuntimeError(f"MinerU result has no Markdown file: {result_dir}")
        text = markdown_files[0].read_text(encoding="utf-8")
        prefix = f"chunks/chunk_{number:04d}/result/"
        text = text.replace("](images/", f"]({prefix}images/")
        text = text.replace('src="images/', f'src="{prefix}images/')
        parts.append(
            f"<!-- source pages {chunk['first_page']}-{chunk['last_page']} -->\n\n{text.strip()}\n"
        )
    (parsed_dir / "document.md").write_text("\n\n".join(parts), encoding="utf-8")


def parse_document(
    api: MinerUApi,
    document: dict[str, Any],
    dataset_root: Path,
    output_root: Path,
    page_limit: int,
    language: str,
    ocr: bool,
    poll_interval: float,
    task_timeout: float,
    force: bool,
) -> str:
    source_pdf = dataset_root / document["source_pdf"]
    parsed_dir = output_root / "documents" / document["doc_key"]
    source_hash = sha256(source_pdf)
    marker = parsed_dir / "_SUCCESS.json"
    if marker.is_file() and not force:
        success = json.loads(marker.read_text(encoding="utf-8"))
        if (
            success.get("backend") != BACKEND
            or success.get("model_version") != MODEL_VERSION
            or success.get("source_sha256") != source_hash
        ):
            raise RuntimeError(f"Existing result is not current VLM API output: {parsed_dir}")
        return "skipped"
    if parsed_dir.exists() and not force and not (parsed_dir / "chunks").is_dir():
        raise RuntimeError(f"Non-API output exists at {parsed_dir}; use --force to replace it")

    chunks_root = output_root / "source_chunks" / document["doc_key"]
    if force:
        chunk_specs, preserved_numbers = prepare_force_chunks(
            source_pdf, parsed_dir, chunks_root, page_limit, source_hash
        )
    else:
        persisted_chunks = load_existing_chunks(
            source_pdf, parsed_dir, chunks_root, page_limit
        )
        chunk_specs = persisted_chunks or make_chunks(source_pdf, chunks_root, page_limit)
        preserved_numbers = set()
    chunk_results = []
    for chunk in chunk_specs:
        print(f"{document['doc_id']} {chunk.key}: source pages {chunk.first_page}-{chunk.last_page}")
        chunk_results.append(
            process_chunk(
                api, chunk, document, parsed_dir, source_hash, language, ocr,
                poll_interval, task_timeout, force and chunk.number not in preserved_numbers,
            )
        )
    assemble_document(parsed_dir, chunk_results)
    write_json(
        marker,
        {
            "backend": BACKEND,
            "model_version": MODEL_VERSION,
            "doc_id": document["doc_id"],
            "source_pdf": document["source_pdf"],
            "source_sha256": source_hash,
            "page_count": chunk_results[-1]["last_page"],
            "chunks": chunk_results,
            "markdown": "document.md",
        },
    )
    return "parsed"


def add_shared_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        choices=sorted(DATASET_ROOTS),
        default=MMLONGBENCH_DATASET,
        help=(
            "Input dataset. Defaults to mmlongbench-doc, which keeps the existing "
            "pipeline and output paths unchanged; use longdocurl for the second long-document "
            "benchmark (questions from the official jsonl, PDFs under <dataset-root>/pdfs)"
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        help="dataset root directory; defaults to data/<dataset> inside this repository",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        help="mmlongbench-doc only: explicit HF parquet path; defaults to auto-discovering raw/hf-*/train-*.parquet",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="output root; defaults to output for mmlongbench-doc and output/<dataset> otherwise, so dataset artifacts never overwrite each other",
    )


def make_parser() -> argparse.ArgumentParser:
    """构建数据索引与 MinerU 解析 CLI；输入为无，输出为配置完成的参数解析器。"""
    parser = argparse.ArgumentParser(
        description=(
            "Build the question-to-document index for a long-document QA benchmark, "
            "then parse the referenced PDFs through the MinerU VLM API."
        )
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    index_parser = subparsers.add_parser("index", help="Build document/question mappings only")
    add_shared_arguments(index_parser)
    for name in ("parse", "all"):
        subparser = subparsers.add_parser(name, help="Parse unique PDFs through MinerU VLM API")
        add_shared_arguments(subparser)
        # MinerU 服务地址不再写死默认域名，统一由 MINERU_BASE_URL 环境变量维护；
        # CLI --api-base 可覆盖 env，便于临时切换私有部署实例
        subparser.add_argument(
            "--api-base",
            default=os.getenv("MINERU_BASE_URL", ""),
            help="MinerU API base URL; falls back to the MINERU_BASE_URL env var",
        )
        subparser.add_argument("--token-env", default="MINERU_TOKEN")
        subparser.add_argument("--language", default="en")
        subparser.add_argument("--ocr", action=argparse.BooleanOptionalAction, default=False)
        subparser.add_argument("--page-limit", type=int, default=50)
        subparser.add_argument("--poll-interval", type=float, default=5.0)
        subparser.add_argument("--task-timeout", type=float, default=3600.0)
        subparser.add_argument("--request-timeout", type=float, default=300.0)
        subparser.add_argument("--retries", type=int, default=3)
        subparser.add_argument("--retry-delay", type=float, default=5.0)
        subparser.add_argument("--doc-id", action="append")
        subparser.add_argument(
            "--limit",
            type=int,
            help="parse only the first N documents in mapping order (documents, not questions)",
        )
        subparser.add_argument(
            "--question-budget",
            type=int,
            help=(
                "Question budget: take a document prefix in mapping order until the covered "
                "question count reaches this value, parsing each selected document in full. "
                "Documents are ordered by first question appearance, so a selected document "
                "brings all of its questions (the budget may be exceeded)"
            ),
        )
        subparser.add_argument("--force", action="store_true")
        subparser.add_argument("--fail-fast", action="store_true")
        subparser.add_argument(
            "--max-consecutive-failures",
            type=int,
            default=4,
            help="Stop after N consecutive document failures; 0 disables the circuit breaker",
        )
    return parser


def main() -> int:
    """执行数据集索引或 MinerU 解析流程；输入为命令行参数，输出为进程状态码。"""
    args = make_parser().parse_args()
    dataset = args.dataset
    dataset_root = (args.dataset_root or DATASET_ROOTS[dataset]).expanduser().resolve()
    output_root = (
        args.output_root
        or (SCRIPT_DIR / "output" if dataset == MMLONGBENCH_DATASET else SCRIPT_DIR / "output" / dataset)
    ).expanduser().resolve()
    if dataset == LONGDOCURL_DATASET:
        if args.parquet is not None:
            raise RuntimeError("--parquet applies to mmlongbench-doc only; LongDocURL uses the official jsonl under <dataset-root>/raw")
        rows = load_longdocurl_rows(dataset_root)
        pdf_root = dataset_root / "pdfs"
        revision = dataset_revision(dataset_root)
    else:
        parquet = find_parquet(dataset_root, args.parquet)
        rows = load_rows(parquet)
        pdf_root = parquet.parent / "documents"
        revision = parquet_revision(parquet)
    questions, documents = build_records(rows, pdf_root, dataset_root, output_root, dataset, revision)
    write_jsonl(output_root / "questions.jsonl", questions)
    write_jsonl(output_root / "documents.jsonl", documents)
    print(f"[{dataset}] Indexed {len(questions)} questions -> {len(documents)} unique PDFs")
    if args.command == "index":
        return 0

    token = os.environ.get(args.token_env)
    if not token:
        raise RuntimeError(f"Set {args.token_env} to a MinerU API token before parsing")
    if args.page_limit < 1 or args.page_limit > 200:
        raise ValueError("--page-limit must be between 1 and the API maximum of 200")
    if min(args.poll_interval, args.task_timeout, args.request_timeout) <= 0:
        raise ValueError("Timeouts and polling interval must be positive")
    if min(args.retries, args.retry_delay) < 0:
        raise ValueError("Retries and retry delay must be non-negative")
    if args.max_consecutive_failures < 0:
        raise ValueError("--max-consecutive-failures must be non-negative")

    selected = documents
    if args.doc_id:
        requested = set(args.doc_id)
        selected = [item for item in selected if item["doc_id"] in requested]
        missing = requested - {item["doc_id"] for item in selected}
        if missing:
            raise RuntimeError(f"Unknown doc_id(s): {', '.join(sorted(missing))}")
    if args.limit is not None:
        if args.limit < 0:
            raise ValueError("--limit must be non-negative")
        selected = selected[: args.limit]

    if args.question_budget is not None:
        if args.question_budget < 1:
            raise ValueError("--question-budget must be at least 1")
        if args.limit is not None:
            raise RuntimeError("--limit and --question-budget are mutually exclusive")
        budgeted: list[dict[str, Any]] = []
        covered = 0
        for document in selected:
            budgeted.append(document)
            covered += document["question_count"]
            if covered >= args.question_budget:
                break
        selected = budgeted
        print(
            f"[{dataset}] Question budget {args.question_budget} -> "
            f"{len(selected)} documents covering {covered} questions"
        )

    if not args.api_base:
        raise ValueError(
            "MinerU API base URL is not configured: set MINERU_BASE_URL or pass --api-base"
        )
    api = MinerUApi(token, args.api_base, args.request_timeout, args.retries, args.retry_delay)
    failures = 0
    consecutive_failures = 0
    interrupted = False
    try:
        for position, document in enumerate(selected, start=1):
            try:
                outcome = parse_document(
                    api, document, dataset_root, output_root, args.page_limit, args.language,
                    args.ocr, args.poll_interval, args.task_timeout, args.force,
                )
                consecutive_failures = 0
                print(f"[{position}/{len(selected)}] {outcome}: {document['doc_id']}")
            except Exception as exc:
                failures += 1
                consecutive_failures += 1
                print(
                    f"[{position}/{len(selected)}] failed: {document['doc_id']}: {exc}",
                    file=sys.stderr,
                )
                if args.fail_fast:
                    break
                if (
                    args.max_consecutive_failures
                    and consecutive_failures >= args.max_consecutive_failures
                ):
                    print(
                        f"Circuit breaker: stopped after {consecutive_failures} consecutive failures",
                        file=sys.stderr,
                    )
                    break
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted; saved tasks can be resumed without resubmission", file=sys.stderr)
    finally:
        _, refreshed = build_records(rows, pdf_root, dataset_root, output_root, dataset, revision)
        write_jsonl(output_root / "documents.jsonl", refreshed)
    print(f"[{dataset}] Finished with {failures} failure(s)")
    if interrupted:
        return 130
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Download the public benchmark inputs without storing them in Git."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import quote
from urllib.request import urlopen

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPOSITORY_ROOT / "data"

MMLONGBENCH_DATASET = "mmlongbench-doc"
MMLONGBENCH_REPOSITORY = "yubo2333/MMLongBench-Doc"
MMLONGBENCH_REVISION = "2ff6aa9237fc777b6627dc57a486e9225ac5fb86"
MMLONGBENCH_PARQUET_SHA256 = "bcdac3c96669634c34184814cede4fe57cf7ac0f98dde0e85936394f6a56a02d"
MMLONGBENCH_LICENSE = "CC BY-NC 4.0"

LONGDOCURL_DATASET = "longdocurl"
LONGDOCURL_REPOSITORY = "dengchao/LongDocURL"
LONGDOCURL_REVISION = "5c96dbe9055f0382f207228d0f84b77206b6bcb6"
LONGDOCURL_QA_SHA256 = "cf4497a6067f80cb915b1d6fe5d1a4ecd43fc99b35e9536a3f6594dcd224725f"
LONGDOCURL_ARCHIVE_SHA256 = "0cfc0984417f7a3d309c68a9afd9243768bf5767b1132860846ab4a5d940d8ab"
LONGDOCURL_LICENSE = "Apache-2.0"


def dataset_paths(data_root: Path, dataset: str) -> dict[str, Path]:
    """返回数据集的标准目录和文件路径；输入为数据根目录与数据集名。"""
    if dataset == MMLONGBENCH_DATASET:
        raw = data_root / dataset / "raw" / f"hf-{MMLONGBENCH_REVISION}"
        return {
            "root": data_root / dataset,
            "raw": raw,
            "parquet": raw / "train-00000-of-00001.parquet",
            "documents": raw / "documents",
            "manifest": data_root / dataset / "raw" / "hf_dataset_api.json",
        }
    if dataset == LONGDOCURL_DATASET:
        raw = data_root / dataset / "raw"
        return {
            "root": data_root / dataset,
            "raw": raw,
            "qa": raw / "LongDocURL_public_with_subtask_category.jsonl",
            "archive": raw / "pdf_files.tar.gz",
            "documents": data_root / dataset / "pdfs",
            "manifest": raw / "hf_dataset_api.json",
        }
    raise ValueError(f"unsupported dataset: {dataset}")


def sha256_file(path: Path) -> str:
    """计算文件 SHA-256；输入为文件路径，输出为十六进制摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_url(dataset: str, relative_path: str) -> str:
    """构造固定 revision 的 Hugging Face 下载 URL；输入为数据集和仓库相对路径。"""
    repository = MMLONGBENCH_REPOSITORY if dataset == MMLONGBENCH_DATASET else LONGDOCURL_REPOSITORY
    revision = MMLONGBENCH_REVISION if dataset == MMLONGBENCH_DATASET else LONGDOCURL_REVISION
    return f"https://huggingface.co/datasets/{repository}/resolve/{revision}/{relative_path}"


def mmlongbench_document_url(doc_id: str) -> str:
    """构造 MMLongBench-Doc 文档 URL；输入为 PDF 文件名，输出为固定 revision URL。"""
    return _download_url(MMLONGBENCH_DATASET, f"documents/{quote(doc_id, safe='')}")


def _write_download(url: str, destination: Path, expected_sha256: str | None, force: bool) -> str:
    """下载并校验单个文件；输入为 URL、目标路径和可选摘要，输出为实际摘要。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file() and not force:
        digest = sha256_file(destination)
        if expected_sha256 and digest != expected_sha256:
            raise ValueError(f"checksum mismatch for existing file: {destination}")
        return digest

    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        partial.unlink()
    digest = hashlib.sha256()
    try:
        with urlopen(url, timeout=120) as response, partial.open("wb") as output:
            while block := response.read(1024 * 1024):
                digest.update(block)
                output.write(block)
        actual = digest.hexdigest()
        if expected_sha256 and actual != expected_sha256:
            raise ValueError(f"checksum mismatch for downloaded file: {destination}")
        partial.replace(destination)
        return actual
    except Exception:
        if partial.exists():
            partial.unlink()
        raise


def _read_manifest_hashes(path: Path) -> dict[str, str]:
    """读取已保存的相对路径摘要；输入为 manifest 路径，输出为路径到摘要的映射。"""
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return {
        str(item["path"]): str(item["sha256"])
        for item in payload.get("files", [])
        if isinstance(item, dict) and item.get("path") and item.get("sha256")
    }


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    """原子写入数据来源清单；输入为清单路径和可 JSON 序列化内容。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _mmlongbench_doc_ids(parquet: Path) -> list[str]:
    """从 MMLongBench parquet 提取唯一 PDF 名称；输入为 parquet 路径，输出为稳定排序的文件名。"""
    import pyarrow.parquet as pq

    table = pq.read_table(parquet, columns=["doc_id"])
    values = {str(value) for value in table.column("doc_id").to_pylist() if str(value).strip()}
    if not values:
        raise ValueError("MMLongBench parquet has no doc_id values")
    return sorted(values)


def download_mmlongbench(data_root: Path, force: bool = False) -> dict[str, Any]:
    """下载 MMLongBench parquet 与文档 PDF；输入为数据根目录和覆盖开关，输出为下载摘要。"""
    paths = dataset_paths(data_root, MMLONGBENCH_DATASET)
    parquet_relative = f"hf-{MMLONGBENCH_REVISION}/train-00000-of-00001.parquet"
    parquet_url = _download_url(MMLONGBENCH_DATASET, "data/train-00000-of-00001.parquet")
    previous = _read_manifest_hashes(paths["manifest"])
    parquet_sha = _write_download(parquet_url, paths["parquet"], MMLONGBENCH_PARQUET_SHA256, force)
    doc_ids = _mmlongbench_doc_ids(paths["parquet"])
    files: list[dict[str, Any]] = [
        {"role": "questions", "path": parquet_relative, "url": parquet_url, "sha256": parquet_sha}
    ]
    for doc_id in doc_ids:
        relative = f"hf-{MMLONGBENCH_REVISION}/documents/{doc_id}"
        url = mmlongbench_document_url(doc_id)
        known_sha = previous.get(relative)
        digest = _write_download(url, paths["documents"] / doc_id, known_sha, force)
        files.append({"role": "document", "path": relative, "url": url, "sha256": digest})
    _write_manifest(
        paths["manifest"],
        {
            "dataset": MMLONGBENCH_DATASET,
            "repository": MMLONGBENCH_REPOSITORY,
            "revision": MMLONGBENCH_REVISION,
            "sha": MMLONGBENCH_REVISION,
            "license": MMLONGBENCH_LICENSE,
            "updated_at": datetime.now(UTC).isoformat(),
            "files": files,
        },
    )
    return {"dataset": MMLONGBENCH_DATASET, "documents": len(doc_ids), "root": str(paths["root"])}


def _longdocurl_doc_ids(qa_path: Path) -> list[str]:
    """读取 LongDocURL QA 文件中的文档编号；输入为 JSONL 路径，输出为唯一 PDF 文件名。"""
    values: set[str] = set()
    for line in qa_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            values.add(f"{json.loads(line)['doc_no']}.pdf")
    if not values:
        raise ValueError("LongDocURL QA file has no doc_no values")
    return sorted(values)


def safe_extract_tar(archive: Path, destination: Path, expected_names: set[str], force: bool = False) -> list[str]:
    """安全解压 PDF 归档并扁平化文件名；输入为归档、目标目录和预期文件名集合。"""
    destination.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    seen: set[str] = set()
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            member_path = PurePosixPath(member.name)
            if member.isdir():
                continue
            if member.issym() or member.islnk() or member_path.is_absolute() or ".." in member_path.parts:
                raise ValueError(f"unsafe archive member: {member.name}")
            name = member_path.name
            if not name.endswith(".pdf"):
                continue
            if name in seen:
                raise ValueError(f"duplicate archive basename: {name}")
            seen.add(name)
            if expected_names and name not in expected_names:
                raise ValueError(f"unexpected archive PDF: {name}")
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError(f"cannot read archive member: {member.name}")
            target = destination / name
            if target.exists() and not force:
                extracted.append(name)
                continue
            partial = target.with_name(target.name + ".part")
            if partial.exists():
                partial.unlink()
            with source, partial.open("wb") as output:
                while block := source.read(1024 * 1024):
                    output.write(block)
            partial.replace(target)
            extracted.append(name)
    return extracted


def download_longdocurl(data_root: Path, force: bool = False) -> dict[str, Any]:
    """下载 LongDocURL QA 与 PDF 归档并校验布局；输入为数据根目录和覆盖开关。"""
    paths = dataset_paths(data_root, LONGDOCURL_DATASET)
    qa_url = _download_url(LONGDOCURL_DATASET, "LongDocURL_public_with_subtask_category.jsonl")
    archive_url = _download_url(LONGDOCURL_DATASET, "pdf_files.tar.gz")
    qa_sha = _write_download(qa_url, paths["qa"], LONGDOCURL_QA_SHA256, force)
    doc_ids = set(_longdocurl_doc_ids(paths["qa"]))
    previous = _read_manifest_hashes(paths["manifest"])
    existing = {path.name for path in paths["documents"].glob("*.pdf")} if paths["documents"].is_dir() else set()
    existing_hashes_valid = existing == doc_ids and all(
        previous.get(f"pdfs/{name}") == sha256_file(paths["documents"] / name) for name in doc_ids
    )
    if force or not existing_hashes_valid:
        archive_sha = _write_download(archive_url, paths["archive"], LONGDOCURL_ARCHIVE_SHA256, force)
        extracted = set(safe_extract_tar(paths["archive"], paths["documents"], doc_ids, force=force))
        if extracted != doc_ids:
            raise ValueError(f"LongDocURL PDF set mismatch: expected {len(doc_ids)}, got {len(extracted)}")
        paths["archive"].unlink()
    else:
        archive_sha = LONGDOCURL_ARCHIVE_SHA256
    _write_manifest(
        paths["manifest"],
        {
            "dataset": LONGDOCURL_DATASET,
            "repository": LONGDOCURL_REPOSITORY,
            "revision": LONGDOCURL_REVISION,
            "sha": LONGDOCURL_REVISION,
            "license": LONGDOCURL_LICENSE,
            "updated_at": datetime.now(UTC).isoformat(),
            "files": [
                {"role": "questions", "path": "LongDocURL_public_with_subtask_category.jsonl", "url": qa_url, "sha256": qa_sha},
                {"role": "pdf_archive", "path": "pdf_files.tar.gz", "url": archive_url, "sha256": archive_sha, "removed_after_extract": True},
            ]
            + [
                {"role": "document", "path": f"pdfs/{name}", "sha256": sha256_file(paths["documents"] / name)}
                for name in sorted(doc_ids)
            ],
        },
    )
    return {"dataset": LONGDOCURL_DATASET, "documents": len(doc_ids), "root": str(paths["root"])}


def main() -> int:
    """解析下载参数并执行选定数据集下载；输入为命令行参数，输出为进程状态码。"""
    parser = argparse.ArgumentParser(description="Download RIVER-DOC benchmark inputs into ignored data/.")
    parser.add_argument("--dataset", choices=(MMLONGBENCH_DATASET, LONGDOCURL_DATASET, "all"), default=MMLONGBENCH_DATASET)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--force", action="store_true", help="redownload files and replace extracted PDFs")
    args = parser.parse_args()
    data_root = args.data_root.expanduser().resolve()
    selected = (MMLONGBENCH_DATASET, LONGDOCURL_DATASET) if args.dataset == "all" else (args.dataset,)
    results = []
    for dataset in selected:
        results.append(
            download_mmlongbench(data_root, args.force)
            if dataset == MMLONGBENCH_DATASET
            else download_longdocurl(data_root, args.force)
        )
    print(json.dumps({"data_root": str(data_root), "datasets": results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

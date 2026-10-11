# RIVER-DOC: Long-Document Multimodal Question Answering

A long-document multimodal question-answering system for MMLongBench-Doc and LongDocURL. The project provides a reproducible, auditable pipeline that answers complex multimodal questions through page-level retrieval and an Agent workflow.

## Workflow

Run the following steps in order. Each step depends on the output of the preceding step. Steps with existing successful outputs can be skipped according to the scripts' resume behavior.

### 1. Install dependencies

Python 3.12+ and uv are required:

```bash
pip install uv
uv sync
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env to supply the keys and endpoints for your services
set -a; source .env; set +a
```

Required environment variables (see `.env.example` for the complete list and comments):

| Variables | Purpose |
| --- | --- |
| `MINERU_TOKEN`, `MINERU_BASE_URL` | MinerU document parsing service; the code has no default service address |
| `AGENT_MODEL`, `AGENT_API_KEY`, `AGENT_BASE_URL` | Agent generation service with an OpenAI-compatible endpoint |
| `EXTRACTOR_MODEL`, `EXTRACTOR_API_KEY`, `EXTRACTOR_BASE_URL` | Answer extraction service |
| `EMBEDDING_MODEL`, `EMBEDDING_API_KEY`, `EMBEDDING_BASE_URL` | Embedding service |
| `STRUCTURE_VLM_*` | Page structure VLM for visual summaries and cross-page continuation checks |
| `PAGE_REPRESENTATION_VLM_*` | Page representation VLM; required for the paper's full index |
| `QDRANT_URL` | Qdrant vector database address |
| `EMBEDDING_ARTIFACT_ROOT`, `QUERY_EMBEDDING_CACHE`, `AGENT_RUNS_DIR` | Local storage paths |

Thinking is disabled by default through `AGENT_DISABLE_THINKING`. Set `AGENT_THINKING_BODY_STYLE=flat` to use the top-level `enable_thinking` parameter expected by some hosted services. Leave it unset to use the vLLM-style `chat_template_kwargs.enable_thinking` parameter. The code does not infer the parameter format from the base URL.

Agent generation, answer extraction, embedding, and page VLM services use separate model, key, and endpoint settings. Answer extraction reads `EXTRACTOR_*`; embedding credentials and endpoints come from `EMBEDDING_*`. The code does not fall back to or map credentials from another service. The public version has no provider-specific profiles. After copying `.env.example`, explicitly fill in the required variables.

The paper uses the same vision-language model to generate element descriptions and page representations. Set `STRUCTURE_VLM_MODEL` and `PAGE_REPRESENTATION_VLM_MODEL` to the same model, and explicitly provide the key and endpoint for each role. Enable page representations with the `--page-representation` option shown below.

### 3. Start Qdrant

```bash
docker run --rm -p 6333:6333 \
  -v "$PWD/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant:v1.19.0
```

### 4. Download the datasets

Dataset files are not included in the Git repository. Use the download script to save pinned dataset versions in the Git-ignored `data/` directory, or use `--data-root` to save them outside the repository. The script only downloads and verifies raw data; it does not call MinerU, embedding services, or Qdrant.

```bash
# Download MMLongBench-Doc (the default dataset)
uv run python scripts/download_data.py --dataset mmlongbench-doc

# Download LongDocURL; it contains about 3 GB of PDFs and needs extra disk space during extraction
uv run python scripts/download_data.py --dataset longdocurl

# Download both datasets
uv run python scripts/download_data.py --dataset all
```

The script pins the download sources and revisions: MMLongBench-Doc uses Hugging Face `yubo2333/MMLongBench-Doc@2ff6aa9237fc777b6627dc57a486e9225ac5fb86` under CC BY-NC 4.0; LongDocURL uses `dengchao/LongDocURL@5c96dbe9055f0382f207228d0f84b77206b6bcb6`, whose dataset card lists Apache-2.0. Each dataset directory contains `raw/hf_dataset_api.json` with the source, revision, URLs, and SHA-256 records. The LongDocURL archive is deleted after successful verification and extraction to avoid keeping both the archive and the extracted PDFs.

Use `preprocess.py --dataset-root` to select another downloaded dataset directory. The resulting layout is:

```text
data/
├── mmlongbench-doc/
│   └── raw/hf-<revision>/
│       ├── train-00000-of-00001.parquet
│       └── documents/              # PDFs supplied by the dataset
└── longdocurl/
    ├── raw/LongDocURL_public_with_subtask_category.jsonl
    └── pdfs/                       # PDFs supplied by the dataset
```

### 5. Build the question-to-document mapping

```bash
uv run python preprocess.py index
# LongDocURL: uv run python preprocess.py index --dataset longdocurl
```

### 6. Parse PDFs with the MinerU API

```bash
# Validate one document before parsing the full dataset
uv run python preprocess.py parse --limit 1 --fail-fast
uv run python preprocess.py all
```

### 7. Prepare embedding points

```bash
uv run python agent/doc_processing/prepare_pages.py \
  output/documents --output output/point_inputs.jsonl \
  --page-representation
```

This command generates parsed text blocks, visual element descriptions, and one page representation per physical page. Together, these three record types form the paper's full index. Retrieval records identify relevant pages; the Agent answers from the original page images returned by the tool. If an existing artifact lacks page representations, use a new `artifact_id` to build the updated artifact and collection, and use a new `batch-id` for evaluation.

### 8. Build the embedding artifact

```bash
uv run python -m agent.embeddings.build_embeddings \
  --chunks output/point_inputs.jsonl \
  --source-revision <dataset-revision>
```

### 9. Import into Qdrant

```bash
uv run python -m agent.qdrant.import_qdrant
```

### 10. Run the Agent and evaluation

Single question:

```bash
uv run python -m agent.agent "Your question" \
  --question-id q00000 --batch-id test-run \
  --document-id example.pdf --output-mode direct_agent
```

Batch evaluation runs questions concurrently, extracts each answer as it finishes, and scores it using the dataset's official rules:

```bash
uv run python -m agent.evaluate \
  --limit 10 --workers 4 \
  --output-mode direct_agent --batch-id first10
```

Batch evaluation supports resuming: rerunning the same command skips questions with existing successful responses. Use `--only q00001,q00002` to rerun specific questions. A run with zero tool calls is treated as a failure and retried. After three unsuccessful attempts, the question remains pending. Results are appended to `agent/runs/<batch-id>/results.jsonl`; `summary.json` is written when the batch finishes.

Scoring is implemented in `agent/evaluation/`. MMLongBench-Doc uses its official `eval_score.py` rules, and LongDocURL uses its official v3 rules. The question record's `dataset` field selects the scoring path.

## Runtime configuration

`agent/config/agent.json` defines the runtime identity and retrieval settings. Check that it matches the experiment before running:

- `artifact_id` and `embedding_model` define the retrieval identity. At startup, the Agent validates the manifest and Qdrant collection schema against these settings. A mismatch raises an error instead of silently switching vector spaces.
- `retrieval.method` selects `dense` (semantic), `bm25` (keyword), or `rrf` (hybrid) retrieval.
- `retrieval.top_k` sets the number of pages to return. With `retrieval.candidate_content_type=null`, the paper's main method searches all record types: parsed text, element descriptions, and page representations.
- `direct_max_searches` sets the maximum number of retrieval calls per question.

The default paper settings use retrieval within a single document, record-level RRF, up to 40 records per retrieval channel, up to 40 records after fusion, maximum-score aggregation within each page, up to 10 returned pages, an RRF smoothing constant of 60, a shared tool-call budget of 3, and `temperature=0`. Explicit page reads and query searches share the same budget. The Agent receives original page images and page numbers; OCR text is disabled. In tool outputs, `<evidence index="n">` identifies the retrieval rank, while `<pages>` and `<page_image page="p">` provide PDF page numbers.

`agent/config/qdrant.json` defines the collection schema. Its `vector_size` must match the embedding model's dimension; changing the model requires rebuilding the artifact and collection. The importer checks `server_version` against the running Qdrant version and rejects mismatches.

## License

MIT; see [LICENSE](LICENSE).

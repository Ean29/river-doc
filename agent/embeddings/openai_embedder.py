
from __future__ import annotations

import os
import hashlib
import json
import math
import sqlite3
import threading
import time
from pathlib import Path

from agents.usage import Usage


ENV_LOCK = threading.Lock()


class OpenAIEmbedder:

    revision = "provider-not-reported"
    max_retries = 3

    def __init__(self, model: str) -> None:
        """创建 Embedding 客户端；输入为模型名，输出为绑定独立 Embedding 配置的实例。"""
        from openai import (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            OpenAI,
            RateLimitError,
        )

        with ENV_LOCK:
            api_key = os.getenv("EMBEDDING_API_KEY", "").strip()
            base_url = os.getenv("EMBEDDING_BASE_URL", "").strip()
            missing = [
                name
                for name, value in (
                    ("EMBEDDING_API_KEY", api_key),
                    ("EMBEDDING_BASE_URL", base_url),
                )
                if not value
            ]
            if missing:
                raise RuntimeError(
                    "embedding configuration is incomplete: set " + ", ".join(missing)
                )
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.base_url = base_url.rstrip("/")
        self.model = os.getenv("EMBEDDING_MODEL", "").strip() or model
        configured_cache = os.getenv("QUERY_EMBEDDING_CACHE", "").strip()
        self.query_cache = (
            Path(configured_cache).expanduser()
            if configured_cache
            else Path(__file__).resolve().parents[1] / "cache/query_embeddings.sqlite3"
        )
        self.usage = Usage()
        self._usage_lock = threading.Lock()
        self._retryable_errors = (
            APIConnectionError,
            APITimeoutError,
            InternalServerError,
            RateLimitError,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        response = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.embeddings.create(model=self.model, input=texts)
                break
            except self._retryable_errors as error:
                if attempt + 1 == self.max_retries:
                    raise
                delay = min(2**attempt, 8)
                print(
                    f"embedding request failed ({type(error).__name__}); "
                    f"retrying in {delay}s ({attempt + 1}/{self.max_retries - 1})",
                    flush=True,
                )
                time.sleep(delay)
        assert response is not None
        usage = getattr(response, "usage", None)
        if usage is not None:
            batch_input = int(getattr(usage, "prompt_tokens", 0))
            batch_total = int(getattr(usage, "total_tokens", batch_input))
            batch_usage = Usage(
                requests=1,
                input_tokens=batch_input,
                total_tokens=batch_total,
            )
            with self._usage_lock:
                self.usage.add(batch_usage)
                print(
                    f"embedding tokens: input={batch_input}, total={batch_total}; "
                    f"cumulative requests={self.usage.requests}, input={self.usage.input_tokens}, "
                    f"total={self.usage.total_tokens}",
                    flush=True,
                )
        return [item.embedding for item in response.data]

    def embed_one(self, text: str) -> list[float]:
        cache_key = hashlib.sha256(
            json.dumps(
                [1, self.base_url, self.model, text],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.query_cache.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.query_cache, timeout=30) as database:
            database.execute(
                "CREATE TABLE IF NOT EXISTS query_embeddings "
                "(cache_key TEXT PRIMARY KEY, vector_json TEXT NOT NULL)"
            )
            row = database.execute(
                "SELECT vector_json FROM query_embeddings WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row is not None:
                try:
                    vector = json.loads(row[0])
                    if not isinstance(vector, list) or not all(
                        isinstance(value, (int, float)) and math.isfinite(value)
                        for value in vector
                    ):
                        raise ValueError("invalid cached vector")
                    return [float(value) for value in vector]
                except (TypeError, ValueError, json.JSONDecodeError):
                    database.execute(
                        "DELETE FROM query_embeddings WHERE cache_key = ?", (cache_key,)
                    )

        vector = self.embed([text])[0]
        with sqlite3.connect(self.query_cache, timeout=30) as database:
            database.execute(
                "INSERT OR REPLACE INTO query_embeddings(cache_key, vector_json) VALUES (?, ?)",
                (cache_key, json.dumps(vector, separators=(",", ":"))),
            )
        return vector

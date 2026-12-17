"""Logging: plain text for a terminal, one JSON object per line for log aggregators.

Set DOCS_RAG_LOG_FORMAT=json in deployments (Azure Monitor / Log Analytics, Loki,
CloudWatch all parse it into queryable fields). Fields passed with `extra=` (request_id,
route, status, duration_ms) become top-level keys, so "p95 latency of /ask by status"
is a query, not a regex.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

from docs_rag.config import LOG_FORMAT

# Attributes every LogRecord has; anything else on a record came from `extra=`.
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload |= {k: v for k, v in vars(record).items() if k not in _STANDARD}
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(fmt: str = LOG_FORMAT, level: int = logging.INFO) -> None:
    handler = logging.StreamHandler()
    if fmt == "json":
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)

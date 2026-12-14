from __future__ import annotations

import json
import logging
import math
import os
import sys
from typing import Any

_CONFIGURED = False
_ENV_LEVEL = "STAXPOSE_LOG_LEVEL"
_ENV_JSON = "STAXPOSE_LOG_JSON"


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (str, bytes, bool, int)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        try:
            obj = obj.item()
        except Exception:
            tolist = getattr(obj, "tolist", None)
            if callable(tolist):
                try:
                    return json_safe(tolist())
                except Exception:
                    return obj
            return obj
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extra = getattr(record, "kv", None)
        if extra:
            payload["kv"] = extra
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        if record.stack_info:
            payload["stack_info"] = self.formatStack(record.stack_info)
        return json.dumps(json_safe(payload), default=str, allow_nan=False)


def _configure() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    level = os.environ.get(_ENV_LEVEL, "INFO").upper()
    handler = logging.StreamHandler(stream=sys.stderr)
    if os.environ.get(_ENV_JSON, "") == "1":
        handler.setFormatter(_JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter(
            "%(asctime)s %(levelname)-7s %(name)-24s %(message)s",
            datefmt="%H:%M:%S",
        ))
    root = logging.getLogger("staxpose")
    root.handlers[:] = [handler]
    root.setLevel(getattr(logging, level, logging.INFO))
    root.propagate = False
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    _configure()
    short = name.rsplit(".", 1)[-1]
    return logging.getLogger(f"staxpose.{short}")


def log_kv(log: logging.Logger, event: str, level: int = logging.INFO, **kv: Any) -> None:
    rendered = " ".join(f"{k}={v}" for k, v in kv.items())
    log.log(level, "%s %s", event, rendered, extra={"kv": {"event": event, **kv}})


def log_param_count(log: logging.Logger, module: Any, name: str, **kv: Any) -> float:
    n = sum(p.numel() for p in module.parameters())
    log_kv(log, "model.params", module=name, params=n, params_m=round(n / 1e6, 3), **kv)
    return n / 1e6

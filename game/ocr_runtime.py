"""Process-local lazy RapidOCR singleton shared by live signal readers."""
from __future__ import annotations

from typing import Any

_engine: Any | None = None


def get_ocr_engine() -> Any:
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR
        _engine = RapidOCR()
    return _engine

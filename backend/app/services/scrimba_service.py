"""
Scrimba Explain API service (https://scrimba.com/api/v1).

The SCRIMBA_API_KEY stays strictly on the server (backend/.env); the frontend calls
/api/v1/videos/explain and /api/v1/videos/explain/{id}.
Results are cached in memory so revisiting a topic does not spend extra monthly quota.
"""
from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional, Tuple

import httpx

from app.core.config import settings

logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("scrimba")

EXPLAINERS_URL = "https://scrimba.com/api/v1/explainers"
EMBED_BASE_URL = "https://scrimba.com/explain"

_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_id_to_cache_key: Dict[str, str] = {}


def _headers(api_key: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def _build_prompt(topic_title: str, prompt: Optional[str], level: str) -> str:
    custom = " ".join((prompt or "").split())
    if custom:
        return custom[:1000]
    clean_title = " ".join((topic_title or "this topic").split())
    clean_level = " ".join((level or "Beginner").split())
    return (
        f"Explain {clean_title} clearly for a {clean_level} learner in AI and Data Science. "
        f"Start with simple intuition, walk through a concrete example, and explain why it matters in practice."
    )


def _normalize(data: Dict[str, Any], fallback_title: str = "") -> Dict[str, Any]:
    explainer_id = data.get("id")
    status = data.get("status") or ("ready" if data.get("finished_at") else "generating")
    url = data.get("url") or (f"{EMBED_BASE_URL}/{explainer_id}" if explainer_id else None)
    embed_url = f"{EMBED_BASE_URL}/{explainer_id}" if explainer_id else url
    return {
        "mode": "scrimba",
        "id": explainer_id,
        "status": status,
        "title": data.get("title") or fallback_title,
        "url": url,
        "embed_url": embed_url,
        "duration_ms": data.get("duration_ms"),
        "error": data.get("error"),
        "message": data.get("error") or "",
    }


def _error_payload(title: str, mode: str, status: str, message: str) -> Dict[str, Any]:
    return {
        "mode": mode,
        "id": None,
        "status": status,
        "title": title,
        "url": None,
        "embed_url": None,
        "duration_ms": None,
        "error": message if status == "failed" else None,
        "message": message,
    }


def _http_error_hint(status_code: int) -> str:
    if status_code in (401, 403):
        return "Scrimba API key is invalid or unauthorized."
    if status_code == 429:
        return "Scrimba API rate or monthly quota limit reached."
    if status_code == 404:
        return "Scrimba explainer was not found."
    return f"Scrimba API returned HTTP {status_code}."


def create_explainer(
    topic_title: str,
    prompt: Optional[str] = None,
    level: str = "Beginner",
    topic_id: Optional[str] = None,
    mode: str = "landscape",
) -> Dict[str, Any]:
    """Start (or return cached) Scrimba AI explainer video generation."""
    clean_title = " ".join((topic_title or "").split())[:150]
    if not clean_title:
        return _error_payload("", "error", "failed", "Provide a topic title to generate an explainer video.")

    key = settings.SCRIMBA_API_KEY
    if not key:
        return _error_payload(
            clean_title,
            "unconfigured",
            "unconfigured",
            "Scrimba API key is not configured. Add SCRIMBA_API_KEY to backend/.env.",
        )

    layout = mode if mode in ("landscape", "portrait") else "landscape"
    cache_key = f"{(topic_id or clean_title).lower()}|{level.lower()}|{(prompt or '').strip().lower()}|{layout}"
    hit = _cache.get(cache_key)
    if hit and time.time() - hit[0] < settings.SCRIMBA_CACHE_HOURS * 3600:
        cached = hit[1]
        if cached.get("status") == "ready":
            return cached
        if cached.get("status") == "generating" and cached.get("id"):
            refreshed = get_explainer(cached["id"])
            if refreshed.get("status") != "failed":
                return refreshed
        _cache.pop(cache_key, None)

    payload = {
        "prompt": _build_prompt(clean_title, prompt, level),
        "privacy": "unlisted",
        "mode": layout,
    }

    try:
        with httpx.Client(timeout=15) as client:
            resp = client.post(EXPLAINERS_URL, headers=_headers(key), json=payload)
            resp.raise_for_status()
            result = _normalize(resp.json(), fallback_title=clean_title)
    except httpx.HTTPStatusError as exc:
        logger.warning("Scrimba POST error %s", exc.response.status_code)
        return _error_payload(clean_title, "error", "failed", _http_error_hint(exc.response.status_code))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Scrimba POST request failed: %s", type(exc).__name__)
        return _error_payload(clean_title, "error", "failed", "Could not reach Scrimba API right now.")

    if result.get("id") and result.get("status") != "failed":
        _cache[cache_key] = (time.time(), result)
        _id_to_cache_key[result["id"]] = cache_key
    return result


def get_explainer(explainer_id: str) -> Dict[str, Any]:
    """Poll Scrimba Explain API for current generation status and embed URL."""
    clean_id = (explainer_id or "").strip()
    if not clean_id:
        return _error_payload("", "error", "failed", "Explainer ID is required.")

    key = settings.SCRIMBA_API_KEY
    if not key:
        return _error_payload(
            "",
            "unconfigured",
            "unconfigured",
            "Scrimba API key is not configured. Add SCRIMBA_API_KEY to backend/.env.",
        )

    try:
        with httpx.Client(timeout=15) as client:
            resp = client.get(f"{EXPLAINERS_URL}/{clean_id}", headers=_headers(key))
            resp.raise_for_status()
            result = _normalize(resp.json())
    except httpx.HTTPStatusError as exc:
        logger.warning("Scrimba GET error %s", exc.response.status_code)
        return _error_payload("", "error", "failed", _http_error_hint(exc.response.status_code))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Scrimba GET request failed: %s", type(exc).__name__)
        return _error_payload("", "error", "failed", "Could not reach Scrimba API right now.")

    cache_key = _id_to_cache_key.get(clean_id)
    if cache_key:
        if result.get("status") == "failed":
            _cache.pop(cache_key, None)
            _id_to_cache_key.pop(clean_id, None)
        else:
            _cache[cache_key] = (time.time(), result)
    return result

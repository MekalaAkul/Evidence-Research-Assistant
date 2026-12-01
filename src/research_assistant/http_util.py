"""Small helpers for turning an HTTP error reply into one readable line, shared by every service client."""
import json

MAX_ERROR_TEXT = 300
_KEYS = ("error", "message", "detail", "msg", "title")


def _text(v, depth: int = 0) -> str | None:
    if isinstance(v, str):
        return v.strip() or None
    if depth >= 3:
        return None
    if isinstance(v, list):
        parts = [t for t in (_text(x, depth + 1) for x in v) if t]
        return "; ".join(parts) or None
    if isinstance(v, dict):
        for k in _KEYS:
            t = _text(v.get(k), depth + 1)
            if t:
                return t
    return None


def message_from(body: str) -> str | None:
    """Error bodies seen so far: {"detail": "..."}, {"detail": [{"msg": ...}]}, {"detail": {"error": "..."}} (Tavily),
    {"error": {"message", "code"}}, {"error": "..."}, {"title": ...}, and plain text such as `404 page not found`.
    Returns the most useful line, or None if there is nothing readable."""
    try:
        data = json.loads(body)
    except ValueError:
        return body.strip() or None
    if not isinstance(data, dict):
        return body.strip() or None
    for k in ("detail", "message", "error", "title", "msg"):
        t = _text(data.get(k))
        if t:
            return t
    return None


def code_from(body: str) -> str | None:
    """The provider's own error code, when the body has {"error": {"code": ...}}."""
    try:
        err = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return None
    return str(err["code"]) if isinstance(err, dict) and err.get("code") else None


def clip(text: str, limit: int = MAX_ERROR_TEXT) -> str:
    return text if len(text) <= limit else text[:limit] + "..."

"""URL helpers shared by search and fetching: one canonical spelling per page, a key for spotting the same document under
different URLs, the site (registrable domain) a host belongs to, and a log-safe form that carries no secrets."""
import ipaddress
import re
import socket
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from publicsuffixlist import PublicSuffixList

_PSL = PublicSuffixList()  # the list ships inside the package: no network, and it includes private suffixes such as github.io
_TRACKING = re.compile(r"^(utm_.*|gclid|fbclid)$", re.I)
_ARXIV = re.compile(r"/(?:abs|pdf)/(.+?)(?:\.pdf)?")
_NUMERICISH = re.compile(r"[0-9a-fA-FxX.]+")


def is_ip_literal_host(host: str) -> bool:
    """True if `host` is an IP address in ANY spelling the system resolver would accept: 127.0.0.1, ::1, [::1], 2130706433,
    127.1, 0x7f.0.0.1, 0177.0.0.1. Such hosts are refused outright: there is no good reason for a search result to be one."""
    h = host.strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        pass
    if not _NUMERICISH.fullmatch(h):
        return False
    try:
        socket.inet_aton(h)  # the old C library rules: shorthand, hex, octal, one big integer
        return True
    except OSError:
        return False


def registrable_domain(host: str) -> str:
    """The site a host belongs to: etc.worldhistory.org -> worldhistory.org, www.bbc.co.uk -> bbc.co.uk. Look-alikes stay
    distinct (evil-nature.com is not nature.com; nature.com.evil.net is evil.net) and so do tenants of a shared host
    (alice.github.io, bob.github.io). IP addresses and single-label names are returned as they are."""
    h = host.strip().strip(".").lower()
    if not h or is_ip_literal_host(h):
        return h
    return _PSL.privatesuffix(h) or h


def canonical_url(url: str) -> str:
    """One spelling per page: lower-case scheme and host (punycode for international names), default port and fragment
    removed, tracking parameters (utm_*, gclid, fbclid) dropped, remaining parameters sorted. Everything else is kept: the
    path is never rewritten, and other query parameters often ARE the page. Raises ValueError for anything we would never
    fetch (not http/https, no host, credentials in the URL, a bad port)."""
    if not isinstance(url, str):
        raise ValueError("url must be a string")
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported scheme {scheme!r}")
    if "@" in parts.netloc:
        raise ValueError("credentials in a url")
    host = parts.hostname
    if not host:
        raise ValueError("no host")
    try:
        port = parts.port
        host = host.rstrip(".").encode("idna").decode("ascii")
    except (ValueError, UnicodeError) as e:
        raise ValueError(f"bad host or port: {e}") from e
    if ":" in host:
        host = f"[{host}]"
    netloc = host if port in (None, 443 if scheme == "https" else 80) else f"{host}:{port}"
    pairs = sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _TRACKING.match(k))
    return urlunsplit((scheme, netloc, parts.path or "/", urlencode(pairs), ""))


def dedupe_key(url: str) -> str:
    """Two URLs with the same key are the same document for our purposes: http vs https, a leading www., a trailing slash, and
    arXiv's abs / pdf / .pdf / version forms. Anything else, including different query parameters, stays different."""
    c = urlsplit(canonical_url(url))
    netloc = c.netloc[4:] if c.netloc.startswith("www.") else c.netloc
    path = c.path.rstrip("/")
    if netloc == "arxiv.org":
        m = _ARXIV.fullmatch(path)
        if m:
            path = "/abs/" + re.sub(r"v\d+$", "", m.group(1))
    return netloc + path + (f"?{c.query}" if c.query else "")


def redact_url(url: str) -> str:
    """Scheme, host, port and path only: no credentials, query string or fragment. This is what goes in logs, because query
    strings sometimes carry tokens."""
    try:
        p = urlsplit(url.strip())
        host, port = p.hostname, p.port
    except (ValueError, AttributeError):
        return "[unparseable url]"
    if not p.scheme or not host:
        return "[unparseable url]"
    netloc = f"[{host}]" if ":" in host else host
    if port:
        netloc += f":{port}"
    return urlunsplit((p.scheme.lower(), netloc, p.path or "/", "", ""))

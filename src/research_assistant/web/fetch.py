"""Fetching the pages that search found, safely.

A search result is a URL somebody else chose, so fetching it is an invitation to make our machine talk to wherever that URL
points. Every rule here exists to keep that invitation harmless (blueprint invariants I7 and I9):

  * URL policy: http/https only, ports 80/443, no credentials in the URL, and no IP addresses as hosts in any spelling.
  * Address policy (the guard): a name is resolved ONCE per connection, EVERY address it resolves to must be public, and the
    connection then goes to that checked address. So a DNS answer that changes between "check" and "connect" cannot send us
    somewhere else, and one private address among public ones refuses the whole name. TLS still verifies the real host name,
    because the guard sits below TLS (it only decides which socket to open).
  * Redirects are followed by us, at most 5, each hop held to the same policy; https never goes down to http.
  * Bodies are read as a stream with hard limits on DECODED bytes (so a gzip bomb is stopped by what it expands to), a
    wall-clock limit for the whole fetch (so a server that drips one byte a second is stopped too), and a content-type check
    that also looks at the first bytes.
  * robots.txt is respected. No cookies are kept, no credentials or referer are sent, proxy environment variables are ignored.

Failures are values (FetchFailure with a reason), not exceptions: one bad page must never stop a run.
Not covered: DNS lookups use the system resolver and cannot be interrupted, so a hung resolver can overrun the time limit.
"""
import contextvars
import http.cookiejar
import ipaddress
import socket
import ssl
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable
from urllib import robotparser
from urllib.parse import urljoin, urlsplit

import httpcore
import httpx

from research_assistant.config import Settings
from research_assistant.logging_setup import get_logger
from research_assistant.web.urls import is_ip_literal_host, redact_url

log = get_logger("fetch")

USER_AGENT = "research-assistant/0.2"   # generic on purpose: no personal contact details
ROBOTS_TOKEN = "research-assistant"
MAX_REDIRECTS = 5
MAX_HTML_BYTES = 5_000_000
MAX_PDF_BYTES = 15_000_000
MAX_ROBOTS_BYTES = 500_000              # RFC 9309: a crawler must parse at least the first 500 KiB
MAX_URL_CHARS = 2000
WORKERS = 8
ALLOWED_PORTS = (80, 443)
KINDS = {"text/html": "html", "application/xhtml+xml": "html", "text/plain": "text", "application/pdf": "pdf"}
REDIRECT_STATUSES = (301, 302, 303, 307, 308)
BINARY_MAGIC = (b"\x89PNG", b"GIF8", b"\xff\xd8\xff", b"PK\x03\x04", b"\x1f\x8b", b"\x7fELF", b"MZ", b"RIFF", b"OggS", b"\xca\xfe\xba\xbe")


# ---------------------------------------------------------------------------------------------------- the address guard
_NEVER = [ipaddress.ip_network(n) for n in ("64:ff9b::/96", "64:ff9b:1::/48", "2002::/16", "2001::/32")]  # NAT64, 6to4, Teredo


def ip_allowed(ip: str) -> bool:
    """May we open a connection to this address? Only globally routable unicast addresses. Python's is_global alone is not
    enough: it calls multicast and NAT64 addresses global, and an IPv4 address wearing an IPv6 coat (::ffff:127.0.0.1)
    must be judged as what it really is, so mapped addresses are refused outright (no real site is published that way)."""
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    if isinstance(a, ipaddress.IPv6Address):
        if a.ipv4_mapped is not None or any(a in n for n in _NEVER):
            return False
    return a.is_global and not a.is_multicast


class BlockedAddressError(httpcore.ConnectError):
    """The name resolved to an address we refuse to connect to."""


class DnsError(httpcore.ConnectError):
    """The name did not resolve."""


def system_resolver(host: str, port: int) -> list[str]:
    seen: list[str] = []
    for _fam, _typ, _proto, _canon, sockaddr in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
        ip = sockaddr[0].split("%")[0]
        if ip not in seen:
            seen.append(ip)
    return seen


class GuardedBackend(httpcore.SyncBackend):
    """httpcore's network layer with one extra rule: resolve, check every answer, connect to a checked address."""

    def __init__(self, resolver: Callable[[str, int], list[str]] = system_resolver, connector: Callable | None = None,
                 allow: Callable[[str], bool] = ip_allowed):
        self._resolve, self._connector, self._allow = resolver, connector, allow

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            ips = self._resolve(host, port)
        except (OSError, UnicodeError) as e:  # socket.gaierror is an OSError
            raise DnsError(f"could not resolve {host}: {e}") from e
        if not ips:
            raise DnsError(f"no addresses for {host}")
        refused = [ip for ip in ips if not self._allow(ip)]
        if refused:  # one bad answer among good ones spoils the name: it is not ours to pick which a retry would use
            raise BlockedAddressError(f"{host} resolves to {refused[0]}, which is not a public address")
        last: Exception | None = None
        for ip in ips:
            try:
                if self._connector is not None:
                    return self._connector(ip, port, timeout, local_address, socket_options)
                return super().connect_tcp(ip, port, timeout=timeout, local_address=local_address, socket_options=socket_options)
            except (OSError, httpcore.ConnectError) as e:
                last = e
        raise httpcore.ConnectError(f"could not connect to {host}: {last}") from last


class GuardedTransport(httpx.HTTPTransport):
    """httpx's normal transport with its connection pool replaced by one that uses our backend. Relies on the private
    attribute HTTPTransport._pool (httpx 0.28); tests/test_fetch_guard.py pins both the attribute and, with a real socket,
    the behaviour, so an httpx upgrade that breaks this fails loudly instead of silently dropping the guard."""

    def __init__(self, backend: GuardedBackend):
        super().__init__(verify=True, trust_env=False, http1=True, http2=False, retries=0)
        self._pool.close()
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(verify=True, trust_env=False), max_connections=32,
            max_keepalive_connections=0,  # every request opens a new connection, so every request is re-resolved and re-checked
            keepalive_expiry=0.0, http1=True, http2=False, network_backend=backend)


# ---------------------------------------------------------------------------------------------------- results
@dataclass(frozen=True)
class FetchResult:
    url: str                    # what was asked for
    final_url: str              # where the redirects ended
    kind: str                   # "html" | "text" | "pdf", decided by the label AND the first bytes
    content: bytes              # the DECODED body (gzip etc. already undone), within the size cap
    content_type: str | None    # the label, lower-cased, parameters removed
    charset: str | None         # from the Content-Type header only; the extractor decides what to do with it
    status: int
    redirects: tuple[str, ...]  # every redirect target we followed, in order
    elapsed_s: float


@dataclass(frozen=True)
class FetchFailure:
    url: str                    # what was asked for, exactly as given
    reason: str                 # one of the strings below: callers branch on it, so keep them stable
    detail: str | None = None
    status: int | None = None   # the HTTP status, when there was one


# reasons: bad_url bad_scheme bad_port userinfo ip_literal url_too_long | deadline timeout | blocked_address dns_failure
# connect_failed tls_error read_error | too_many_redirects redirect_downgrade redirect_bad_location | robots_disallowed
# robots_unavailable | http_error unsupported_type type_mismatch too_large empty_body decode_error | internal_error


def check_url(url: str) -> str | None:
    """The reason this URL must never be fetched, or None if it is acceptable. Runs on the first URL and on every redirect."""
    if not url or any(ord(c) <= 32 or ord(c) == 127 for c in url):  # also catches what urlsplit would silently strip (\n, \t)
        return "bad_url"
    if len(url) > MAX_URL_CHARS:
        return "url_too_long"
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return "bad_url"
    if parts.scheme.lower() not in ("http", "https"):
        return "bad_scheme"
    if "@" in parts.netloc:
        return "userinfo"
    host = parts.hostname
    if not host:
        return "bad_url"
    if is_ip_literal_host(host):
        return "ip_literal"
    if port is not None and port not in ALLOWED_PORTS:
        return "bad_port"
    return None


def _walk_causes(exc: BaseException):
    for _ in range(8):
        yield exc
        exc = exc.__cause__ or exc.__context__
        if exc is None:
            return


def _detail_for(exc: BaseException) -> str:
    """The guard's own message says which address was refused or which name did not resolve; anything else is just a type name,
    because exception text from the network layer can carry more than we want in a log."""
    for e in _walk_causes(exc):
        if isinstance(e, (BlockedAddressError, DnsError)):
            return str(e)[:200]
    return type(exc).__name__


def _reason_for(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "timeout"
    if isinstance(exc, httpx.UnsupportedProtocol):
        return "bad_url"
    for e in _walk_causes(exc):
        if isinstance(e, BlockedAddressError):
            return "blocked_address"
        if isinstance(e, DnsError):
            return "dns_failure"
        if isinstance(e, ssl.SSLError):
            return "tls_error"
    return "connect_failed" if isinstance(exc, httpx.ConnectError) else "read_error"


@dataclass
class _Redirect:
    location: str | None


@dataclass
class _Body:
    status: int
    content: bytes
    media: str | None
    charset: str | None
    kind: str


HOST_PROBLEMS = ("blocked_address", "dns_failure", "tls_error", "connect_failed")  # about the HOST, so they name the real cause


@dataclass
class _Robots:
    parser: robotparser.RobotFileParser | None   # None = no rules (allow everything)
    unavailable: str | None = None               # why we cannot tell, if so
    reason: str = "robots_unavailable"           # the reason to report: the host's own problem if that is what it is


class SafeFetcher:
    """`transport` exists for tests: passing one REPLACES the guard (a mock has no network to guard). Production code never does."""

    def __init__(self, settings: Settings, *, transport: httpx.BaseTransport | None = None,
                 resolver: Callable[[str, int], list[str]] | None = None, connector: Callable | None = None,
                 allow_ip: Callable[[str], bool] | None = None, clock: Callable[[], float] = time.monotonic):
        self.s, self._clock = settings, clock
        if transport is None:
            transport = GuardedTransport(GuardedBackend(resolver or system_resolver, connector, allow_ip or ip_allowed))
        self.http = httpx.Client(
            transport=transport, follow_redirects=False, trust_env=False, timeout=settings.fetch_timeout_s,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,text/plain,application/pdf;q=0.9",
                     "Accept-Encoding": "gzip, deflate"})  # only encodings httpx can decode here
        self.http.cookies.jar.set_policy(http.cookiejar.DefaultCookiePolicy(allowed_domains=[]))  # accept no cookie, ever
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._locks_guard = threading.Lock()
        self._robots: dict[str, _Robots] = {}

    # ------------------------------------------------------------------------------------------------ public API
    def fetch(self, url: str, deadline: float | None = None) -> FetchResult | FetchFailure:
        """`deadline` is an absolute time on this fetcher's clock (time.monotonic by default)."""
        try:
            out = self._fetch(url, deadline)
        except Exception as e:  # a bug in OUR code must cost one page, not the run: log it loudly and carry on
            log.error("fetch_internal_error", url=redact_url(url), error_type=type(e).__name__, exc_info=True)
            out = FetchFailure(url, "internal_error", type(e).__name__)
        if isinstance(out, FetchResult):
            log.info("fetch_ok", url=redact_url(url), final_url=redact_url(out.final_url), kind=out.kind, bytes=len(out.content),
                     redirects=len(out.redirects), elapsed_s=out.elapsed_s)
        else:
            log.info("fetch_failed", url=redact_url(url), reason=out.reason, detail=out.detail, status=out.status)
        return out

    def fetch_many(self, urls: list[str], deadline: float | None = None) -> list[FetchResult | FetchFailure]:
        """Results in the order of `urls`. Up to 8 pages at once, never two requests to the same host at the same moment."""
        if not urls:
            return []
        with ThreadPoolExecutor(max_workers=min(WORKERS, len(urls))) as pool:
            # each task gets its own copy of the context, so log lines in worker threads still carry the run's request_id
            futures = [pool.submit(contextvars.copy_context().run, self.fetch, u, deadline) for u in urls]
            return [f.result() for f in futures]

    # ------------------------------------------------------------------------------------------------ one page
    def _fetch(self, url: str, deadline: float | None) -> FetchResult | FetchFailure:
        start = self._clock()
        if deadline is not None and start >= deadline:
            return FetchFailure(url, "deadline", "the run's time limit had already passed")
        given = url.strip()
        reason = check_url(given)
        if reason:
            return FetchFailure(url, reason)
        current = given.split("#", 1)[0]
        budget_end = self._budget_end(start, deadline)
        redirects: list[str] = []
        for hop in range(MAX_REDIRECTS + 1):
            if hop:
                reason = check_url(current)
                if reason:
                    return FetchFailure(url, reason, f"redirect to {redact_url(current)}")
            verdict = self._robots_verdict(current, deadline)
            if verdict:
                return FetchFailure(url, verdict[0], verdict[1])
            got = self._get(current, budget_end)
            if isinstance(got, FetchFailure):
                return FetchFailure(url, got.reason, got.detail, got.status)
            if isinstance(got, _Body):
                return FetchResult(url, current, got.kind, got.content, got.media, got.charset, got.status, tuple(redirects),
                                   round(self._clock() - start, 3))
            if not got.location:
                return FetchFailure(url, "redirect_bad_location", f"{redact_url(current)} redirected nowhere")
            if hop == MAX_REDIRECTS:
                return FetchFailure(url, "too_many_redirects", f"more than {MAX_REDIRECTS} redirects")
            nxt = urljoin(current, got.location.strip()).split("#", 1)[0]
            reason = check_url(nxt)
            if reason:
                return FetchFailure(url, reason, f"redirect to {redact_url(nxt)}")
            if urlsplit(current).scheme == "https" and urlsplit(nxt).scheme == "http":
                return FetchFailure(url, "redirect_downgrade", f"{redact_url(current)} tried to move to plain http")
            redirects.append(nxt)
            current = nxt
        return FetchFailure(url, "too_many_redirects")  # unreachable: the loop returns on its last turn

    def _budget_end(self, start: float, deadline: float | None) -> float:
        end = start + self.s.fetch_timeout_s
        return end if deadline is None else min(end, deadline)

    def _lock_for(self, host: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks[host]

    # ------------------------------------------------------------------------------------------------ one request
    def _get(self, url: str, budget_end: float, *, robots: bool = False) -> _Redirect | _Body | FetchFailure:
        remaining = budget_end - self._clock()
        if remaining <= 0:
            return FetchFailure(url, "timeout", "the time limit for this fetch had passed")
        host = urlsplit(url).hostname or ""
        try:
            with self._lock_for(host):  # one request per host at a time
                with self.http.stream("GET", url, timeout=httpx.Timeout(remaining)) as r:
                    return self._read(r, url, budget_end, robots)
        except httpx.DecodingError as e:
            return FetchFailure(url, "decode_error", str(e)[:200])
        except httpx.HTTPError as e:
            return FetchFailure(url, _reason_for(e), _detail_for(e))

    def _read(self, r: httpx.Response, url: str, budget_end: float, robots: bool) -> _Redirect | _Body | FetchFailure:
        if r.status_code in REDIRECT_STATUSES:
            return _Redirect(r.headers.get("location"))
        if r.status_code != 200:
            return FetchFailure(url, "http_error", f"HTTP {r.status_code}", r.status_code)
        ctype = r.headers.get("content-type")
        media = ctype.split(";")[0].strip().lower() if ctype else None
        charset = None
        if ctype and "charset=" in ctype.lower():
            charset = ctype.lower().split("charset=", 1)[1].split(";")[0].strip().strip("\"'") or None
        declared = KINDS.get(media) if media else None
        if not robots and media and declared is None:
            return FetchFailure(url, "unsupported_type", media)
        cap = MAX_ROBOTS_BYTES if robots else (MAX_PDF_BYTES if declared == "pdf" else MAX_HTML_BYTES)
        length = r.headers.get("content-length", "")
        if not robots and length.isdigit() and int(length) > cap:
            return FetchFailure(url, "too_large", f"declared {length} bytes")
        buf = bytearray()
        # DECODED bytes, one network read at a time. NOT iter_bytes(chunk_size): that waits until it has a full chunk, so a server
        # dripping one byte a second would never let the wall-clock check below run. A single read can still expand to a few
        # tens of megabytes when it is a gzip bomb; the cap check right after bounds what we keep.
        for chunk in r.iter_bytes():
            buf.extend(chunk)
            if not robots and declared is None and cap == MAX_HTML_BYTES and buf[:5] == b"%PDF-":
                cap = MAX_PDF_BYTES
            if len(buf) > cap:
                if robots:
                    del buf[cap:]
                    break
                return FetchFailure(url, "too_large", f"more than {cap} bytes")
            if self._clock() > budget_end:
                return FetchFailure(url, "timeout", "the body was still arriving when the time limit passed")
        content = bytes(buf)
        if robots:
            return _Body(200, content, media, charset, "text")
        if not content:
            return FetchFailure(url, "empty_body")
        kind = self._kind(declared, content)
        if kind is None:
            return FetchFailure(url, "type_mismatch" if media else "unsupported_type", media or "no content type, and not recognisable")
        return _Body(200, content, media, charset, kind)

    @staticmethod
    def _kind(declared: str | None, content: bytes) -> str | None:
        """The label says what the sender claims; the first bytes say what it is. A PDF is a PDF whatever it is called."""
        head = content[:2048]
        if head.startswith(b"%PDF-"):
            return "pdf"
        if declared == "pdf" or head.startswith(BINARY_MAGIC) or b"\x00" in head:
            return None
        if declared:
            return declared
        low = head.lower()
        return "html" if any(t in low for t in (b"<!doctype html", b"<html", b"<head", b"<body")) else "text"

    # ------------------------------------------------------------------------------------------------ robots.txt
    def _robots_verdict(self, url: str, deadline: float | None) -> tuple[str, str] | None:
        """None if we may fetch `url`; otherwise (reason, detail)."""
        parts = urlsplit(url)
        origin = f"{parts.scheme.lower()}://{parts.netloc.lower()}"
        with self._lock_for("robots:" + origin):  # concurrent fetches from one site look the file up once
            entry = self._robots.get(origin)
            if entry is None:
                entry = self._robots[origin] = self._load_robots(origin, deadline)
        if entry.unavailable:
            return entry.reason, f"{origin}/robots.txt: {entry.unavailable}"
        if entry.parser is not None and not entry.parser.can_fetch(ROBOTS_TOKEN, url):
            return "robots_disallowed", f"{origin}/robots.txt forbids this path"
        return None

    def _load_robots(self, origin: str, deadline: float | None) -> _Robots:
        start = self._clock()
        budget_end = self._budget_end(start, deadline)
        current = f"{origin}/robots.txt"
        for hop in range(MAX_REDIRECTS + 1):
            if hop and check_url(current):
                return _Robots(None, f"redirected somewhere unacceptable ({check_url(current)})")
            got = self._get(current, budget_end, robots=True)
            if isinstance(got, FetchFailure):
                if got.status is not None and 400 <= got.status < 500 and got.status != 429:
                    return _Robots(None)           # no robots file: no rules
                return _Robots(None, got.detail or got.reason, got.reason if got.reason in HOST_PROBLEMS else "robots_unavailable")
            if isinstance(got, _Body):
                parser = robotparser.RobotFileParser()
                parser.parse(got.content.decode("utf-8", errors="replace").splitlines())
                parser.modified()                  # current Pythons do this inside parse(); kept because without it can_fetch() refuses everything
                return _Robots(parser)
            if not got.location or hop == MAX_REDIRECTS:
                return _Robots(None, "robots.txt redirected too many times or nowhere")
            nxt = urljoin(current, got.location.strip()).split("#", 1)[0]
            if urlsplit(current).scheme == "https" and urlsplit(nxt).scheme == "http":
                return _Robots(None, "robots.txt tried to move to plain http")
            current = nxt
        return _Robots(None, "robots.txt redirected too many times")

"""SafeFetcher behaviour against a scripted HTTP server (httpx.MockTransport). The network guard itself (which addresses may
be connected to) is tested in test_fetch_guard.py; here the transport is a mock, so what is under test is URL policy,
redirects, size/time limits, content types, robots.txt, cookies, concurrency and what gets logged."""
import gzip
import ssl
import threading
import time
from collections import defaultdict

import httpx
import pytest

from research_assistant.web.fetch import BlockedAddressError, DnsError, FetchFailure, FetchResult, SafeFetcher
from helpers import make_settings

PAGE = "<html><head><title>T</title></head><body>" + "<p>Some page text about the Bronze Age collapse.</p>" * 20 + "</body></html>"
PDF = b"%PDF-1.7\n" + b"1 0 obj\n<< /Type /Catalog >>\nendobj\n" * 20


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Routes:
    """MockTransport handler. Keys: "/path" (any host) or "host/path". A value may be an httpx.Response (single use), a callable
    taking the request, or an Exception (raised). /robots.txt is a 404 unless routed. Anything else unrouted is a test bug."""

    def __init__(self, routes=None):
        self.routes, self.requests, self.lock = dict(routes or {}), [], threading.Lock()

    def __call__(self, request):
        with self.lock:
            self.requests.append(request)
        path = request.url.raw_path.decode()
        value = self.routes.get(f"{request.url.host}{path}", self.routes.get(path))
        if value is None:
            if request.url.path == "/robots.txt":
                return httpx.Response(404, text="no robots")
            raise AssertionError(f"unrouted request: {request.method} {request.url}")
        if isinstance(value, Exception):
            raise value
        return value(request) if callable(value) else value

    def paths(self, host=None):
        return [r.url.raw_path.decode() for r in self.requests if host is None or r.url.host == host]

    def pages(self):
        return [r for r in self.requests if r.url.path != "/robots.txt"]


def html(body=PAGE, ctype="text/html; charset=utf-8", status=200, headers=None):
    return httpx.Response(status, content=body.encode() if isinstance(body, str) else body,
                          headers={"content-type": ctype, **(headers or {})} if ctype else (headers or {}))


def redirect(to, status=302):
    return httpx.Response(status, headers={"location": to})


def make(routes, settings=None, clock=None, **kw):
    r = routes if isinstance(routes, Routes) else Routes(routes)
    return SafeFetcher(settings or make_settings(), transport=httpx.MockTransport(r), clock=clock or Clock(), **kw), r


URL = "https://example.com/page"


def ok_fetch(f, url=URL, **kw):
    r = f.fetch(url, **kw)
    assert isinstance(r, FetchResult), r
    return r


def fails(f, url=URL, **kw):
    r = f.fetch(url, **kw)
    assert isinstance(r, FetchFailure), r
    return r


# ---- the happy path and what we send --------------------------------------------------------------------------------------
def test_a_page_comes_back_with_its_metadata():
    f, routes = make({"/page": html()})
    r = ok_fetch(f)
    assert (r.url, r.final_url, r.kind, r.status, r.content_type, r.charset) == (URL, URL, "html", 200, "text/html", "utf-8")
    assert r.content == PAGE.encode() and r.redirects == () and r.elapsed_s >= 0


def test_we_send_a_generic_agent_and_no_credentials_cookies_or_referer():
    seen = []
    f, routes = make({"/page": lambda req: seen.append(req) or html()})
    ok_fetch(f)
    req = seen[0]
    assert req.method == "GET" and req.headers["user-agent"] == "research-assistant/0.2"
    assert req.headers["accept-encoding"] == "gzip, deflate"          # nothing we cannot decode
    assert not {"authorization", "cookie", "referer", "proxy-authorization"} & set(req.headers)


def test_the_fragment_is_not_sent():
    f, routes = make({"/page": html()})
    ok_fetch(f, "https://example.com/page#section-2")
    assert routes.paths() == ["/robots.txt", "/page"]


def test_the_http_client_is_locked_down(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")      # a proxy named in the environment must never be used
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    f, _ = make({"/page": html()})
    assert f.http.trust_env is False and f.http.follow_redirects is False
    assert isinstance(f.fetch(URL), FetchResult)


def test_no_cookies_are_kept_between_requests():
    seen = []
    f, _ = make({"/a": httpx.Response(200, content=PAGE.encode(), headers={"content-type": "text/html", "set-cookie": "sid=abc; Path=/"}),
                 "/b": lambda req: seen.append(req.headers.get("cookie")) or html()})
    ok_fetch(f, "https://example.com/a")
    ok_fetch(f, "https://example.com/b")
    assert seen == [None]


# ---- URL policy: refused before any request --------------------------------------------------------------------------------
@pytest.mark.parametrize("url,reason", [
    ("ftp://example.com/x", "bad_scheme"), ("file:///etc/passwd", "bad_scheme"), ("javascript:alert(1)", "bad_scheme"),
    ("//example.com/x", "bad_scheme"), ("example.com/page", "bad_scheme"), ("gopher://example.com/", "bad_scheme"),
    ("", "bad_url"), ("   ", "bad_url"), ("http://", "bad_url"), ("https://example.com:notaport/", "bad_url"),
    ("http://example.com/a b", "bad_url"), ("http://example.com/a\nb", "bad_url"), ("http://example.com/a\x00b", "bad_url"),
    ("http://user@example.com/", "userinfo"), ("http://user:pw@example.com/", "userinfo"), ("http://@example.com/", "userinfo"),
    ("https://example.com:8443/", "bad_port"), ("http://example.com:22/", "bad_port"), ("http://example.com:0/", "bad_port"),
    ("http://127.0.0.1/", "ip_literal"), ("http://[::1]/", "ip_literal"), ("http://2130706433/", "ip_literal"),
    ("http://127.1/", "ip_literal"), ("http://0x7f.0.0.1/", "ip_literal"), ("http://0177.0.0.1/", "ip_literal"),
    ("http://169.254.169.254/latest/meta-data/", "ip_literal"), ("http://93.184.216.34/", "ip_literal"),
    ("http://[fe80::1%25eth0]/", "ip_literal"),
    ("http://example.com/" + "a" * 2100, "url_too_long"),
])
def test_urls_we_will_never_fetch_are_refused_before_any_request(url, reason):
    f, routes = make({})
    assert fails(f, url).reason == reason
    assert routes.requests == []


@pytest.mark.parametrize("url", ["http://example.com:80/page", "https://example.com:443/page", "HTTP://EXAMPLE.COM/page"])
def test_the_ports_and_spellings_we_do_allow(url):
    f, _ = make({"/page": html()})
    assert isinstance(f.fetch(url), FetchResult)


# ---- redirects --------------------------------------------------------------------------------------------------------------
def test_relative_and_absolute_redirects_are_followed_and_recorded():
    f, _ = make({"/a": redirect("/b", 301), "/b": redirect("https://example.com/c", 307), "/c": html()})
    r = ok_fetch(f, "https://example.com/a")
    assert r.final_url == "https://example.com/c" and r.redirects == ("https://example.com/b", "https://example.com/c")


def test_five_redirects_are_followed_but_not_six():
    chain = {f"/r{i}": (lambda req, i=i: redirect(f"/r{i + 1}")) for i in range(7)}
    chain["/r7"] = lambda req: html()
    f, routes = make(chain)
    assert ok_fetch(f, "https://example.com/r2").final_url == "https://example.com/r7"      # r2 -> r7 is 5 redirects
    r = fails(make(chain)[0], "https://example.com/r1")                                         # r1 -> r7 is 6
    assert r.reason == "too_many_redirects"


def test_a_redirect_loop_stops():
    f, routes = make({"/a": lambda req: redirect("/b"), "/b": lambda req: redirect("/a")})
    assert fails(f, "https://example.com/a").reason == "too_many_redirects"
    assert len(routes.pages()) == 6          # the first request plus five followed redirects, then it gave up


@pytest.mark.parametrize("target,reason", [
    ("http://169.254.169.254/latest/meta-data/", "ip_literal"), ("http://127.0.0.1:8080/", "ip_literal"),
    ("file:///etc/passwd", "bad_scheme"), ("gopher://example.com/", "bad_scheme"),
    ("https://user:pw@example.com/x", "userinfo"), ("https://example.com:8443/x", "bad_port"),
])
def test_every_redirect_hop_is_held_to_the_same_policy(target, reason):
    f, routes = make({"/a": redirect(target)})
    r = fails(f, "https://example.com/a")
    assert r.reason == reason and len(routes.pages()) == 1       # we never even asked the second place


def test_an_https_page_cannot_redirect_us_down_to_http_but_http_may_go_up():
    f, _ = make({"/a": redirect("http://example.com/b"), "/c": redirect("https://example.com/b"), "/b": html()})
    assert fails(f, "https://example.com/a").reason == "redirect_downgrade"
    assert ok_fetch(f, "http://example.com/c").final_url == "https://example.com/b"


@pytest.mark.parametrize("response", [httpx.Response(302), httpx.Response(301, headers={"location": ""})])
def test_a_redirect_without_a_destination_is_a_failure(response):
    assert fails(make({"/a": response})[0], "https://example.com/a").reason == "redirect_bad_location"


def test_a_redirect_to_another_host_checks_that_hosts_robots_too():
    f, routes = make({"/a": redirect("https://other.example/z"), "other.example/z": html()})
    ok_fetch(f, "https://example.com/a")
    assert [(r.url.host, r.url.path) for r in routes.requests] == [
        ("example.com", "/robots.txt"), ("example.com", "/a"), ("other.example", "/robots.txt"), ("other.example", "/z")]


@pytest.mark.parametrize("status", [404, 410, 429, 500, 503])
def test_http_errors_are_failures_that_carry_the_status(status):
    r = fails(make({"/page": httpx.Response(status, text="nope")})[0])
    assert r.reason == "http_error" and r.status == status


@pytest.mark.parametrize("status", [204, 300, 304])
def test_other_non_page_statuses_are_failures_too(status):
    assert fails(make({"/page": httpx.Response(status)})[0]).reason in ("http_error", "empty_body")


def test_an_empty_200_is_a_failure():
    assert fails(make({"/page": html(b"")})[0]).reason == "empty_body"


# ---- content types -----------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("ctype,body,kind", [
    ("text/html", PAGE, "html"), ("text/html; charset=ISO-8859-1", PAGE, "html"), ("application/xhtml+xml", PAGE, "html"),
    ("TEXT/HTML", PAGE, "html"), ("text/plain; charset=utf-8", "plain words " * 30, "text"),
    ("application/pdf", PDF, "pdf"),
    ("text/html", PDF, "pdf"),                       # mislabelled PDF: the bytes win
    (None, PAGE, "html"), (None, PDF, "pdf"), (None, "plain words " * 30, "text"),
])
def test_the_kinds_we_accept(ctype, body, kind):
    r = ok_fetch(make({"/page": html(body, ctype)})[0])
    assert r.kind == kind


def test_the_charset_is_reported_when_the_header_gives_one():
    assert ok_fetch(make({"/page": html(PAGE, "text/html; charset=ISO-8859-1")})[0]).charset == "iso-8859-1"
    assert ok_fetch(make({"/page": html(PAGE, "text/html")})[0]).charset is None


@pytest.mark.parametrize("ctype", ["image/png", "application/json", "application/zip", "application/octet-stream",
                                   "video/mp4", "text/css", "application/javascript", "text/xml"])
def test_types_we_do_not_read_are_refused(ctype):
    assert fails(make({"/page": html(b"whatever" * 20, ctype)})[0]).reason == "unsupported_type"


@pytest.mark.parametrize("ctype,body", [
    ("text/html", b"\x89PNG\r\n\x1a\n" + b"x" * 100), ("text/html", b"PK\x03\x04" + b"x" * 100), ("text/plain", b"\x1f\x8b\x08" + b"x" * 100),
    ("text/html", b"MZ" + b"\x00" * 100), ("application/pdf", PAGE.encode()), (None, b"\x00\x01\x02\x03" * 50),
])
def test_a_body_that_contradicts_its_label_is_refused(ctype, body):
    assert fails(make({"/page": html(body, ctype)})[0]).reason in ("type_mismatch", "unsupported_type")


# ---- size ---------------------------------------------------------------------------------------------------------------------
def test_a_declared_oversize_body_is_refused_without_reading_it():
    def trap():
        raise AssertionError("the body must not be read")
        yield b""
    f, _ = make({"/page": httpx.Response(200, headers={"content-type": "text/html", "content-length": str(5_000_001)}, content=trap())})
    assert fails(f).reason == "too_large"


def test_html_over_five_megabytes_is_cut_off_but_exactly_five_is_fine():
    assert len(ok_fetch(make({"/page": html(b"<p>" + b"a" * (5_000_000 - 3))})[0]).content) == 5_000_000
    assert fails(make({"/page": html(b"<p>" + b"a" * 5_000_000)})[0]).reason == "too_large"


def test_a_pdf_may_be_larger_but_not_over_fifteen_megabytes():
    assert ok_fetch(make({"/page": html(PDF + b"x" * 6_000_000, "application/pdf")})[0]).kind == "pdf"
    assert fails(make({"/page": html(PDF + b"x" * 15_000_000, "application/pdf")})[0]).reason == "too_large"


def test_a_gzip_bomb_is_stopped_by_its_decoded_size_not_its_compressed_size():
    bomb = gzip.compress(b"A" * 60_000_000)
    assert len(bomb) < 100_000                                       # tiny on the wire, huge once decoded
    # stream= keeps httpx from decoding it while the test is being set up: the FETCHER must be the one that meets the 60 MB
    f, _ = make({"/page": httpx.Response(200, stream=httpx.ByteStream(bomb), headers={"content-type": "text/html", "content-encoding": "gzip"})})
    assert fails(f).reason == "too_large"


def test_an_endless_body_is_stopped_at_the_cap():
    produced = []

    def endless():
        while True:
            produced.append(1)
            yield b"x" * 65536
    f, _ = make({"/page": httpx.Response(200, headers={"content-type": "text/html"}, content=endless())})
    assert fails(f).reason == "too_large" and len(produced) < 100


def test_a_corrupt_compressed_body_is_a_failure_not_a_crash():
    f, _ = make({"/page": httpx.Response(200, stream=httpx.ByteStream(b"definitely not gzip"),
                                         headers={"content-type": "text/html", "content-encoding": "gzip"})})
    assert fails(f).reason == "decode_error"


# ---- time ------------------------------------------------------------------------------------------------------------------------
def test_a_slow_drip_that_never_trips_a_read_timeout_still_hits_the_overall_limit():
    clock, produced = Clock(), []

    def drip():
        for _ in range(100):
            clock.t += 3.0                                           # one chunk every 3 seconds, forever
            produced.append(1)
            yield b"x" * 10
    f, _ = make({"/page": httpx.Response(200, headers={"content-type": "text/html"}, content=drip())}, make_settings(fetch_timeout_s=10),
                clock=clock)
    r = fails(f)
    assert r.reason == "timeout" and len(produced) <= 5


def test_the_run_deadline_wins_when_it_is_sooner():
    seen, clock = [], Clock()
    f, _ = make({"/page": lambda req: seen.append(req) or html()}, clock=clock)
    ok_fetch(f, deadline=clock() + 4.0)
    assert seen[0].extensions["timeout"]["read"] <= 4.0


def test_a_deadline_that_has_already_passed_sends_nothing():
    clock = Clock()
    f, routes = make({"/page": html()}, clock=clock)
    r = fails(f, deadline=clock() - 1)
    assert r.reason == "deadline" and routes.requests == []


def test_the_per_fetch_limit_comes_from_settings():
    seen = []
    f, _ = make({"/page": lambda req: seen.append(req) or html()}, make_settings(fetch_timeout_s=7))
    ok_fetch(f)
    assert seen[0].extensions["timeout"]["read"] <= 7.0


# ---- transport failures ---------------------------------------------------------------------------------------------------------
def _tls():
    e = httpx.ConnectError("handshake failed")
    e.__cause__ = ssl.SSLCertVerificationError("self signed certificate")
    return e


def _blocked():
    e = httpx.ConnectError("blocked")
    e.__cause__ = BlockedAddressError("10.0.0.5 is not a public address")
    return e


def _dns():
    e = httpx.ConnectError("no such host")
    e.__cause__ = DnsError("could not resolve nope.example")
    return e


@pytest.mark.parametrize("exc,reason", [
    (httpx.ConnectTimeout("t"), "timeout"), (httpx.ReadTimeout("t"), "timeout"), (httpx.PoolTimeout("t"), "timeout"),
    (httpx.ConnectError("refused"), "connect_failed"), (_tls(), "tls_error"), (_blocked(), "blocked_address"), (_dns(), "dns_failure"),
    (httpx.RemoteProtocolError("peer closed"), "read_error"), (httpx.ReadError("reset"), "read_error"),
    (httpx.UnsupportedProtocol("x"), "bad_url"),
])
def test_transport_problems_become_failures_with_a_specific_reason(exc, reason):
    assert fails(make({"/page": exc})[0]).reason == reason


def test_an_unexpected_bug_is_a_logged_failure_not_a_crash_of_the_whole_run(logs):
    f, _ = make({"/page": ValueError("a bug in our own code")})
    r = fails(f)
    assert r.reason == "internal_error" and r.detail == "ValueError"
    assert logs.events("fetch_internal_error")


# ---- robots.txt ---------------------------------------------------------------------------------------------------------------
def robots(text, status=200):
    return httpx.Response(status, text=text, headers={"content-type": "text/plain"})


def test_a_disallowed_path_is_not_fetched():
    f, routes = make({"/robots.txt": robots("User-agent: *\nDisallow: /private\n"), "/private/x": html(), "/public": html()})
    r = fails(f, "https://example.com/private/x")
    assert r.reason == "robots_disallowed" and "/private/x" not in routes.paths()
    assert isinstance(f.fetch("https://example.com/public"), FetchResult)


def test_rules_aimed_at_our_name_apply_and_rules_for_others_do_not():
    f, _ = make({"/robots.txt": robots("User-agent: Googlebot\nDisallow: /\n\nUser-agent: research-assistant\nDisallow: /nope\n"),
                 "/ok": html(), "/nope": html()})
    assert isinstance(f.fetch("https://example.com/ok"), FetchResult)
    assert fails(f, "https://example.com/nope").reason == "robots_disallowed"


def test_disallow_everything_for_us_means_nothing_is_fetched():
    f, routes = make({"/robots.txt": robots("User-agent: research-assistant\nDisallow: /\n"), "/page": html()})
    assert fails(f).reason == "robots_disallowed" and routes.pages() == []


@pytest.mark.parametrize("status", [401, 403, 404, 410, 451])
def test_a_client_error_on_robots_means_there_are_no_rules(status):
    f, _ = make({"/robots.txt": httpx.Response(status, text="no"), "/page": html()})
    assert isinstance(f.fetch(URL), FetchResult)


@pytest.mark.parametrize("response", [httpx.Response(429), httpx.Response(500), httpx.Response(503), httpx.ReadTimeout("slow"),
                                      httpx.ReadError("reset")])
def test_a_server_problem_on_robots_means_we_do_not_fetch_directly(response):
    f, routes = make({"/robots.txt": response, "/page": html()})
    r = fails(f)
    assert r.reason == "robots_unavailable" and routes.pages() == []


@pytest.mark.parametrize("exc,reason", [(httpx.ConnectError("refused"), "connect_failed"), (_tls(), "tls_error"),
                                        (_blocked(), "blocked_address"), (_dns(), "dns_failure")])
def test_when_the_host_itself_is_the_problem_the_failure_names_that_not_robots(exc, reason):
    """If robots.txt cannot even be reached because the host is blocked, unresolvable or refusing connections, the page could
    not be reached either, and 'robots_unavailable' would hide the real cause."""
    f, routes = make({"/robots.txt": exc, "/page": html()})
    assert fails(f).reason == reason and routes.pages() == []


def test_robots_is_fetched_once_per_host_and_remembered():
    f, routes = make({"/robots.txt": lambda req: robots("User-agent: *\nDisallow: /x\n"), "/a": html(), "/b": html(), "other.example/a": html()})
    for url in ("https://example.com/a", "https://example.com/b", "https://other.example/a"):
        assert isinstance(f.fetch(url), FetchResult)
    assert [(r.url.host) for r in routes.requests if r.url.path == "/robots.txt"] == ["example.com", "other.example"]


def test_a_failed_robots_lookup_is_remembered_too():
    f, routes = make({"/robots.txt": httpx.Response(503), "/a": html(), "/b": html()})
    fails(f, "https://example.com/a")
    fails(f, "https://example.com/b")
    assert [r.url.path for r in routes.requests].count("/robots.txt") == 1


def test_robots_may_redirect_and_the_rules_at_the_end_apply():
    f, _ = make({"/robots.txt": redirect("/real-robots.txt", 301), "/real-robots.txt": robots("User-agent: *\nDisallow: /secret\n"),
                 "/secret": html()})
    assert fails(f, "https://example.com/secret").reason == "robots_disallowed"


def test_only_the_first_half_megabyte_of_robots_counts():
    text = ("# padding\n" * 60000) + "User-agent: *\nDisallow: /\n"                     # the Disallow sits beyond 500 KB
    assert len(text) > 500_000
    f, _ = make({"/robots.txt": robots(text), "/page": html()})
    assert isinstance(f.fetch(URL), FetchResult)


def test_a_robots_url_that_returns_a_web_page_gives_no_rules():
    f, _ = make({"/robots.txt": html("<html><body>Not found, sorry</body></html>"), "/page": html()})
    assert isinstance(f.fetch(URL), FetchResult)


# ---- logging ------------------------------------------------------------------------------------------------------------------------
def test_logs_never_carry_query_strings_or_credentials(logs):
    f, _ = make({"/page?token=SECRETTOKEN": html(), "/nope?token=SECRETTOKEN": httpx.Response(404, text="x")})
    ok_fetch(f, "https://example.com/page?token=SECRETTOKEN")
    fails(f, "https://example.com/nope?token=SECRETTOKEN")
    fails(f, "http://user:SECRETPW@example.com/x?token=SECRETTOKEN")
    raw = logs.path.read_text()
    assert "SECRETTOKEN" not in raw and "SECRETPW" not in raw
    ok_ev, bad_ev = logs.events("fetch_ok")[0], logs.events("fetch_failed")
    assert ok_ev["url"] == "https://example.com/page" and ok_ev["kind"] == "html" and ok_ev["bytes"] == len(PAGE.encode())
    assert [e["reason"] for e in bad_ev] == ["http_error", "userinfo"]


def test_the_failure_object_keeps_the_url_it_was_given_for_the_caller():
    f, _ = make({})
    assert fails(f, "ftp://example.com/x?keep=1").url == "ftp://example.com/x?keep=1"


# ---- many at once ---------------------------------------------------------------------------------------------------------------------
def test_fetch_many_keeps_order_runs_hosts_in_parallel_and_never_hits_one_host_twice_at_once():
    state = {"in": defaultdict(int), "max_host": 0, "now": 0, "max_total": 0}
    lock = threading.Lock()

    def handler(request):
        host = request.url.host
        with lock:
            state["in"][host] += 1
            state["now"] += 1
            state["max_host"] = max(state["max_host"], state["in"][host])
            state["max_total"] = max(state["max_total"], state["now"])
        time.sleep(0.03)
        with lock:
            state["in"][host] -= 1
            state["now"] -= 1
        return httpx.Response(404, text="x") if request.url.path == "/robots.txt" else html(f"<p>{request.url}</p>" * 10)
    f = SafeFetcher(make_settings(), transport=httpx.MockTransport(handler))
    urls = [f"https://h{i % 10}.example/p{i}" for i in range(20)]
    results = f.fetch_many(urls)
    assert [r.url for r in results] == urls and all(isinstance(r, FetchResult) for r in results)
    assert state["max_host"] == 1                      # one request per host at a time
    assert 2 <= state["max_total"] <= 8                # different hosts overlap, but never more than 8 workers


def test_log_lines_from_worker_threads_still_carry_the_runs_request_id(logs):
    from research_assistant.logging_setup import new_request_id
    rid = new_request_id()
    f, _ = make({"/ok": lambda req: html()})
    f.fetch_many(["https://example.com/ok", "ftp://example.com/x"])
    ids = {e["request_id"] for e in logs.lines() if e["event"] in ("fetch_ok", "fetch_failed")}
    assert ids == {rid}


def test_fetch_many_turns_every_problem_into_a_value_in_the_right_slot():
    f, _ = make({"/ok": lambda req: html(), "/gone": lambda req: httpx.Response(404, text="x")})
    out = f.fetch_many(["https://example.com/ok", "ftp://example.com/x", "https://example.com/gone", "https://example.com/ok"])
    assert [type(r).__name__ for r in out] == ["FetchResult", "FetchFailure", "FetchFailure", "FetchResult"]
    assert [r.reason for r in out if isinstance(r, FetchFailure)] == ["bad_scheme", "http_error"]


def test_fetch_many_of_nothing_is_nothing():
    assert make({})[0].fetch_many([]) == []

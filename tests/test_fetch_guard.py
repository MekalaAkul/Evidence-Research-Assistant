"""The network guard: which addresses we may connect to, and proof that it is what actually stands between a fetched URL and the
network. Nothing here leaves the machine: names resolve through fake resolvers, connections go to fake sockets, and the one
real-socket test talks only to a throwaway server on 127.0.0.1."""
import http.server
import socket
import threading

import httpcore
import httpx
import pytest

from research_assistant.web.fetch import (BlockedAddressError, DnsError, FetchFailure, FetchResult, GuardedBackend, GuardedTransport,
                                         SafeFetcher, ip_allowed)
from helpers import make_settings

ALLOWED = ["93.184.216.34", "8.8.8.8", "1.1.1.1", "151.101.1.69", "2606:4700:4700::1111", "2001:4860:4860::8888"]
BLOCKED = [
    "127.0.0.1", "127.255.255.254", "10.0.0.1", "10.255.255.255", "172.16.0.1", "172.31.255.255", "192.168.1.1", "169.254.169.254",
    "100.64.0.1", "100.127.255.254", "0.0.0.0", "0.1.2.3", "224.0.0.1", "239.255.255.250", "255.255.255.255", "240.0.0.1",
    "192.0.2.1", "198.51.100.7", "203.0.113.9", "198.18.0.1",
    "::1", "::", "fe80::1", "fc00::1", "fd12:3456:789a::1", "ff02::1", "2001:db8::1",
    "::ffff:127.0.0.1", "::ffff:8.8.8.8", "::ffff:10.0.0.1",                       # IPv4 wearing an IPv6 coat, public or not
    "64:ff9b::7f00:1", "64:ff9b::808:808", "64:ff9b:1::1",                         # NAT64: can reach IPv4 hosts, including internal ones
    "2002:7f00:1::", "2002:808:808::",                                               # 6to4
    "2001::1", "2001:0:4136:e378:8000:63bf:3fff:fdd2",                               # Teredo
    "not an ip", "", "999.1.1.1", "1.2.3",
]


@pytest.mark.parametrize("ip", ALLOWED)
def test_ordinary_public_addresses_are_allowed(ip):
    assert ip_allowed(ip) is True


@pytest.mark.parametrize("ip", BLOCKED)
def test_everything_private_special_or_tunnelled_is_blocked(ip):
    assert ip_allowed(ip) is False


# ---- the backend: resolve once, check every answer, connect to the checked address ---------------------------------------------------
class Stream(httpcore.NetworkStream):
    """A fake socket. `respond(request_bytes) -> response_bytes` is called once the request headers are complete."""

    def __init__(self, respond=None):
        self.respond, self.written, self.out, self.closed = respond, b"", b"", False

    def read(self, max_bytes, timeout=None):
        chunk, self.out = self.out[:max_bytes], self.out[max_bytes:]
        return chunk

    def write(self, buffer, timeout=None):
        self.written += buffer
        if self.respond and b"\r\n\r\n" in self.written and not self.out:
            self.out = self.respond(self.written)

    def close(self):
        self.closed = True

    def start_tls(self, *a, **k):
        raise AssertionError("these tests only use plain http")

    def get_extra_info(self, info):
        return None


class Resolver:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def __call__(self, host, port):
        self.calls.append((host, port))
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, Exception):
            raise a
        return a


class Connector:
    def __init__(self, stream=None, fail_first=0):
        self.calls, self.stream, self.fail_first = [], stream, fail_first

    def __call__(self, ip, port, timeout=None, local_address=None, socket_options=None):
        self.calls.append((ip, port))
        if len(self.calls) <= self.fail_first:
            raise OSError(f"connection to {ip} refused")
        return self.stream or Stream()


def backend(resolver, connector=None):
    return GuardedBackend(resolver=resolver, connector=connector or Connector())


def test_a_public_name_is_resolved_once_and_connected_by_the_checked_address():
    res, con = Resolver(["93.184.216.34"]), Connector()
    s = backend(res, con).connect_tcp("example.com", 443, timeout=5)
    assert isinstance(s, httpcore.NetworkStream) and con.calls == [("93.184.216.34", 443)] and res.calls == [("example.com", 443)]


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.0.0.5", "169.254.169.254", "::1", "::ffff:127.0.0.1", "100.64.0.1", "224.0.0.1",
                                "64:ff9b::7f00:1", "2002:7f00:1::"])
def test_a_name_that_resolves_to_a_forbidden_address_is_never_connected(ip):
    con = Connector()
    with pytest.raises(BlockedAddressError) as e:
        backend(Resolver([ip]), con).connect_tcp("innocent.example", 80)
    assert con.calls == [] and ip in str(e.value)


def test_one_forbidden_address_among_public_ones_blocks_the_whole_name():
    """Otherwise an attacker's name could list a public address for our check and a private one for a later retry."""
    con = Connector()
    with pytest.raises(BlockedAddressError):
        backend(Resolver(["93.184.216.34", "10.0.0.5"]), con).connect_tcp("mixed.example", 443)
    assert con.calls == []


def test_a_name_that_does_not_resolve_is_a_dns_error_not_a_block():
    for answer in ([], socket.gaierror(-2, "Name or service not known"), OSError("resolver down")):
        with pytest.raises(DnsError):
            backend(Resolver(answer)).connect_tcp("nope.example", 443)
    assert not issubclass(DnsError, BlockedAddressError)


def test_a_changed_dns_answer_cannot_redirect_a_connection_we_already_checked():
    """DNS rebinding: first answer public, every later answer private. We resolve once per connection, so the second answer is
    never even asked for, and the connection goes to the address we checked."""
    res, con = Resolver(["93.184.216.34"], ["127.0.0.1"]), Connector()
    backend(res, con).connect_tcp("rebind.example", 443)
    assert res.calls == [("rebind.example", 443)] and con.calls == [("93.184.216.34", 443)]


def test_the_next_connection_is_resolved_and_checked_afresh():
    res, con = Resolver(["93.184.216.34"], ["127.0.0.1"]), Connector()
    b = backend(res, con)
    b.connect_tcp("rebind.example", 443)
    with pytest.raises(BlockedAddressError):
        b.connect_tcp("rebind.example", 443)
    assert con.calls == [("93.184.216.34", 443)]


def test_other_public_addresses_are_tried_when_the_first_does_not_answer():
    con = Connector(fail_first=1)
    backend(Resolver(["2606:4700:4700::1111", "93.184.216.34"]), con).connect_tcp("dual.example", 443)
    assert con.calls == [("2606:4700:4700::1111", 443), ("93.184.216.34", 443)]


def test_when_every_public_address_refuses_it_is_a_connect_error_not_a_block():
    with pytest.raises(httpcore.ConnectError) as e:
        backend(Resolver(["93.184.216.34", "8.8.8.8"]), Connector(fail_first=9)).connect_tcp("down.example", 443)
    assert not isinstance(e.value, BlockedAddressError) and "refused" in str(e.value)


# ---- the whole stack: real httpx + real httpcore + h11 over a fake socket ----------------------------------------------------------------
def response(body=b"<html><body>" + b"hello world. " * 40 + b"</body></html>", status="200 OK", ctype="text/html"):
    return (f"HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body


def respond_by_path(routes):
    def respond(request_bytes):
        path = request_bytes.split(b" ", 2)[1].decode()
        return routes.get(path, response(b"no", "404 Not Found", "text/plain"))
    return respond


def fetcher(resolver, routes, **kw):
    seen = []

    def connector(ip, port, timeout=None, local_address=None, socket_options=None):
        seen.append((ip, port))
        stream = Stream(respond_by_path(routes))
        seen.append(stream)
        return stream
    return SafeFetcher(make_settings(), resolver=resolver, connector=connector, **kw), seen


def test_a_page_is_fetched_over_the_real_stack_to_the_checked_address_with_the_right_host_header():
    f, seen = fetcher(Resolver(["93.184.216.34"]), {"/page": response()})
    r = f.fetch("http://example.com/page")
    assert isinstance(r, FetchResult) and r.kind == "html" and b"hello world" in r.content
    ips = [x for x in seen if isinstance(x, tuple)]
    assert ips == [("93.184.216.34", 80)] * 2                                   # robots.txt, then the page: both to the checked address
    page_request = [s for s in seen if isinstance(s, Stream)][1].written
    assert page_request.startswith(b"GET /page HTTP/1.1\r\n") and b"\r\nhost: example.com\r\n" in page_request.lower()
    assert b"research-assistant/0.2" in page_request and b"authorization" not in page_request.lower() and b"cookie" not in page_request.lower()


def test_rebinding_between_the_robots_lookup_and_the_page_is_caught_on_the_page():
    f, seen = fetcher(Resolver(["93.184.216.34"], ["127.0.0.1"]), {"/page": response()})
    r = f.fetch("http://rebind.example/page")
    assert isinstance(r, FetchFailure) and r.reason == "blocked_address"
    assert [x for x in seen if isinstance(x, tuple)] == [("93.184.216.34", 80)]      # nothing was ever connected to 127.0.0.1


def test_a_name_that_resolves_inside_our_network_is_refused_before_any_connection():
    f, seen = fetcher(Resolver(["10.0.0.5"]), {})
    r = f.fetch("https://intranet.example/admin")
    assert isinstance(r, FetchFailure) and r.reason == "blocked_address" and seen == []


def test_a_redirect_to_a_name_that_resolves_privately_is_refused_on_that_hop():
    f, seen = fetcher(Resolver(["93.184.216.34"], ["93.184.216.34"], ["192.168.0.10"]),
                      {"/start": b"HTTP/1.1 302 Found\r\nLocation: http://internal.example/secret\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"})
    r = f.fetch("http://example.com/start")
    assert isinstance(r, FetchFailure) and r.reason in ("blocked_address", "robots_unavailable")
    assert all(ip != "192.168.0.10" for ip, _ in [x for x in seen if isinstance(x, tuple)])


def test_a_blocked_failure_says_which_address_was_refused():
    f, _ = fetcher(Resolver(["10.0.0.5"]), {})
    r = f.fetch("https://intranet.example/admin")
    assert r.reason == "blocked_address" and "10.0.0.5" in r.detail and "intranet.example" in r.detail


def test_an_unresolvable_name_is_a_dns_failure():
    f, _ = fetcher(Resolver(socket.gaierror(-2, "Name or service not known")), {})
    r = f.fetch("https://does-not-exist.example/")
    assert isinstance(r, FetchFailure) and r.reason == "dns_failure"


def test_localhost_is_blocked_through_the_default_resolver():
    """No fake resolver here: the system's own answer for "localhost" is a loopback address, which must never be connected to."""
    r = SafeFetcher(make_settings()).fetch("http://localhost/")
    assert isinstance(r, FetchFailure) and r.reason == "blocked_address"


# ---- pin: the guard really is what the real transport uses (httpx is locked at 0.28.1) ----------------------------------------------------
class _Handler(http.server.BaseHTTPRequestHandler):
    hits = []

    def do_GET(self):
        type(self).hits.append(self.path)
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *a):
        pass


@pytest.fixture
def local_server():
    _Handler.hits = []
    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    yield server.server_address[1], _Handler.hits
    server.shutdown()
    server.server_close()


def test_the_default_guard_refuses_a_real_server_on_loopback(local_server):
    port, hits = local_server
    with httpx.Client(transport=GuardedTransport(GuardedBackend()), trust_env=False) as c:
        with pytest.raises(httpx.ConnectError) as e:
            c.get(f"http://127.0.0.1:{port}/secret")
    assert isinstance(e.value.__cause__, BlockedAddressError) and hits == []


def test_the_same_stack_does_connect_when_the_policy_allows_it_so_the_block_above_is_the_guards_doing(local_server):
    port, hits = local_server
    with httpx.Client(transport=GuardedTransport(GuardedBackend(allow=lambda ip: True)), trust_env=False) as c:
        r = c.get(f"http://127.0.0.1:{port}/hello")
    assert r.status_code == 200 and r.content == b"ok" and hits == ["/hello"]


def test_the_guarded_backend_is_the_one_installed_in_the_real_transports_pool():
    """Structural pin for the day httpx or httpcore renames an internal: the behavioural tests above would fail too, but this
    says exactly why."""
    b = GuardedBackend()
    t = GuardedTransport(b)
    pool = getattr(t, "_pool", None)
    assert isinstance(pool, httpcore.ConnectionPool), "httpx no longer keeps its pool in HTTPTransport._pool: update GuardedTransport"
    assert getattr(pool, "_network_backend", None) is b, "httpcore renamed ConnectionPool._network_backend: update the pin"
    t.close()


def test_connections_are_not_kept_alive_so_every_request_is_re_resolved_and_re_checked():
    t = GuardedTransport(GuardedBackend())
    assert t._pool._max_keepalive_connections == 0
    t.close()

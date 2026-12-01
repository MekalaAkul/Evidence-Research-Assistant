import pytest

from research_assistant.web.urls import canonical_url, dedupe_key, is_ip_literal_host, redact_url, registrable_domain


@pytest.mark.parametrize("raw,expected", [
    ("HTTP://Example.COM:80/a/b?utm_source=x&b=2&a=1#frag", "http://example.com/a/b?a=1&b=2"),
    ("https://example.com:443", "https://example.com/"),
    ("https://example.com", "https://example.com/"),
    ("https://example.com:8443/x", "https://example.com:8443/x"),               # a non-default port is part of the identity
    ("https://example.com/p?gclid=1&fbclid=2&UTM_Campaign=c&keep=1", "https://example.com/p?keep=1"),
    ("https://example.com/p?b=2&a=2&a=1", "https://example.com/p?a=1&a=2&b=2"),  # repeated params kept, sorted
    ("https://example.com/p?id=7&q=", "https://example.com/p?id=7&q="),            # blank values kept; other params are NOT dropped
    ("https://example.com/Path/With%20Space", "https://example.com/Path/With%20Space"),   # the path is never rewritten
    ("https://bücher.example/x", "https://xn--bcher-kva.example/x"),              # international names become punycode
    ("  https://example.com/x  ", "https://example.com/x"),
])
def test_canonical_url(raw, expected):
    assert canonical_url(raw) == expected


@pytest.mark.parametrize("bad", ["", "example.com/page", "ftp://example.com/x", "file:///etc/passwd", "javascript:alert(1)",
                                 "//example.com/x", "https://", "https://user@example.com/", "https://user:pw@example.com/",
                                 "https://example.com:notaport/", "not a url at all"])
def test_canonical_url_refuses_what_we_would_never_fetch(bad):
    with pytest.raises(ValueError):
        canonical_url(bad)


def test_tracking_parameters_do_not_make_two_urls_different():
    assert canonical_url("https://e.com/a?utm_medium=x&id=5") == canonical_url("https://e.com/a?id=5&fbclid=zzz")


@pytest.mark.parametrize("a,b", [
    ("https://arxiv.org/abs/2005.11401", "https://arxiv.org/pdf/2005.11401"),
    ("https://arxiv.org/abs/2005.11401", "https://arxiv.org/pdf/2005.11401.pdf"),
    ("https://arxiv.org/abs/2005.11401v4", "https://arxiv.org/abs/2005.11401"),
    ("https://www.example.com/a", "https://example.com/a"),
    ("http://example.com/a", "https://example.com/a"),
    ("https://example.com/a/", "https://example.com/a"),
    ("https://example.com/a?utm_source=x", "https://example.com/a"),
])
def test_dedupe_key_treats_these_pairs_as_one_document(a, b):
    assert dedupe_key(a) == dedupe_key(b)


@pytest.mark.parametrize("a,b", [
    ("https://example.com/a", "https://example.com/b"),
    ("https://example.com/a?id=1", "https://example.com/a?id=2"),
    ("https://arxiv.org/abs/2005.11401", "https://arxiv.org/abs/2005.11402"),
    ("https://example.com/a", "https://example.org/a"),
    ("https://a.example.com/x", "https://b.example.com/x"),              # different subdomains are different documents
])
def test_dedupe_key_keeps_genuinely_different_documents_apart(a, b):
    assert dedupe_key(a) != dedupe_key(b)


@pytest.mark.parametrize("host,expected", [
    ("etc.worldhistory.org", "worldhistory.org"), ("www.worldhistory.org", "worldhistory.org"),
    ("www.bbc.co.uk", "bbc.co.uk"), ("NATURE.com", "nature.com"), ("nature.com.", "nature.com"),
    ("evil-nature.com", "evil-nature.com"), ("nature.com.evil.net", "evil.net"),   # look-alikes never match the real site
    ("alice.github.io", "alice.github.io"), ("bob.github.io", "bob.github.io"),     # two users of a shared host are two sites
    ("localhost", "localhost"), ("93.184.216.34", "93.184.216.34"), ("intranet", "intranet"),
])
def test_registrable_domain(host, expected):
    assert registrable_domain(host) == expected


@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "::1", "[::1]", "fe80::1%eth0", "2130706433", "127.1",
                                  "0x7f.0.0.1", "0177.0.0.1", "0x7f000001", "123", "10.0.0.5", "2001:db8::1"])
def test_ip_literal_hosts_are_recognised_in_every_spelling(host):
    assert is_ip_literal_host(host)


@pytest.mark.parametrize("host", ["example.com", "a.b.example.org", "localhost", "1.2.3.4.5.example.com", "123abc.com",
                                  "0x.example.com", "x-1.example"])
def test_ordinary_names_are_not_ip_literals(host):
    assert not is_ip_literal_host(host)


def test_redact_url_drops_secrets_but_keeps_enough_to_recognise_the_page():
    assert redact_url("https://user:pw@example.com:8443/a/b?token=SECRET&x=1#frag") == "https://example.com:8443/a/b"
    assert redact_url("https://example.com") == "https://example.com/"
    assert redact_url("not a url") == "[unparseable url]"

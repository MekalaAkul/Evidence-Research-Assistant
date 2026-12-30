import pytest

from research_assistant.web.sources import SourceInfo, TierTable, classify, load_tiers


@pytest.mark.parametrize("domain,tier", [
    ("nasa.gov", "A"), ("ox.ac.uk", "A"), ("mit.edu", "A"), ("nature.com", "A"),
    ("wikipedia.org", "B"), ("worldhistory.org", "B"), ("arxiv.org", "B"),
    ("example-blog.net", "C"),
    ("facebook.com", "D"), ("someone.blogspot.com", "D"),
])
def test_default_table_classifies_known_publishers(domain, tier):
    assert classify(domain).tier == tier


@pytest.mark.parametrize("fake", ["evil-nature.com", "nature.com.evil.net", "notnature.com", "xnasa.gov.evil.org", "gov.evil.com"])
def test_look_alike_domains_do_not_inherit_a_tier(fake):
    assert classify(fake).tier == "C"


def test_authority_values_and_reason_text():
    a, c, d = classify("nature.com"), classify("nobody.example"), classify("facebook.com")
    assert (a.authority, c.authority, d.authority) == (1.0, 0.5, 0.25)
    assert "nature.com" in a.reason and "A" in a.reason
    assert "no rule" in c.reason.lower()


def test_a_preprint_server_is_tier_b_with_a_not_peer_reviewed_note():
    t = classify("arxiv.org")
    assert t.tier == "B" and "not peer reviewed" in t.note.lower()


def test_a_tenant_of_a_shared_host_is_matched_through_its_own_registrable_domain():
    table = TierTable.from_dict({"tiers": {"C": 0.5, "D": 0.25}, "rules": {"D": ["github.io"], "C": []}})
    assert table.classify("alice.github.io").tier == "D"
    assert table.classify("github.com").tier == "C"
    assert table.classify("xgithub.io").tier == "C"


def test_an_entry_names_a_site_so_a_subdomain_entry_never_matches():
    # matching is on the registrable domain: "docs.example.com" is part of the site example.com, which has no rule
    table = TierTable.from_dict({"tiers": {"C": 0.5, "D": 0.25}, "rules": {"D": ["docs.example.com"], "C": []}})
    assert table.classify("docs.example.com").tier == "C"


def test_most_specific_entry_wins():
    table = TierTable.from_dict({"tiers": {"A": 1.0, "B": 0.75, "C": 0.5, "D": 0.25},
                                 "rules": {"A": ["edu"], "D": ["pages.edu"], "B": [], "C": []}})
    assert table.classify("mit.edu").tier == "A"
    assert table.classify("alice.pages.edu").tier == "D"


def test_denylist_tier_has_zero_authority_and_is_flagged():
    table = TierTable.from_dict({"tiers": {"A": 1.0, "C": 0.5, "X": 0.0}, "rules": {"X": ["spam.example"], "A": [], "C": []}})
    t = table.classify("www.spam.example")
    assert t.tier == "X" and t.authority == 0.0 and t.excluded


def test_a_duplicate_entry_across_tiers_is_refused():
    with pytest.raises(ValueError, match="twice"):
        TierTable.from_dict({"tiers": {"A": 1.0, "B": 0.75, "C": 0.5}, "rules": {"A": ["x.org"], "B": ["x.org"], "C": []}})


@pytest.mark.parametrize("bad", ["*.org", ".org", "UPPER.org", "has space.org", "http://x.org", ""])
def test_malformed_entries_are_refused(bad):
    with pytest.raises(ValueError):
        TierTable.from_dict({"tiers": {"A": 1.0, "C": 0.5}, "rules": {"A": [bad], "C": []}})


def test_a_table_without_the_default_tier_c_is_refused():
    with pytest.raises(ValueError, match="C"):
        TierTable.from_dict({"tiers": {"A": 1.0}, "rules": {"A": []}})


def test_authority_must_be_between_zero_and_one():
    with pytest.raises(ValueError):
        TierTable.from_dict({"tiers": {"A": 1.5, "C": 0.5}, "rules": {"A": [], "C": []}})


def test_the_shipped_file_loads_and_has_every_tier():
    t = load_tiers()
    assert {"A", "B", "C", "D", "X"} <= set(t.authority)
    assert t.authority["A"] > t.authority["B"] > t.authority["C"] > t.authority["D"] > t.authority["X"] == 0.0


def test_load_tiers_reads_a_file(tmp_path):
    p = tmp_path / "t.toml"
    p.write_text('[tiers]\nA = 1.0\nC = 0.5\n[rules]\nA = ["good.example"]\nC = []\n')
    assert load_tiers(p).classify("good.example").tier == "A"


def test_source_info_is_plain_data():
    s = SourceInfo("S1", "nature.com", classify("nature.com"), 0.9, "2024-01-02", "provider")
    assert s.tier.tier == "A" and s.extraction_quality == 0.9

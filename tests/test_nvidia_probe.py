"""Offline tests for labs/nvidia_probe.py (Phase 0). The probe decides which model plays which role, so its scoring is tested
like product code. Nothing here touches the network: HTTP is a fake server behind httpx.MockTransport."""
import json
import re
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "labs"))
import nvidia_cases as cases  # noqa: E402
import nvidia_probe as probe  # noqa: E402

NV_KEY = "nvapi-" + "A" * 20 + "SECRETMIDDLE" + "Z" * 20   # marker text in the middle: a partial leak would still show
TV_KEY = "tvly-" + "B" * 20 + "SECRETMIDDLE" + "Y" * 20


@pytest.fixture(autouse=True)
def no_real_keys(monkeypatch):
    for v in ("NVIDIA_API_KEY", "TAVILY_API_KEY"):
        monkeypatch.delenv(v, raising=False)


def settings(**kw):
    return probe.ProbeSettings(_env_file=None, **kw)


# ---------------------------------------------------------------------------------------------- the cases themselves
def test_case_mix_matches_the_blueprint():
    kinds = [c["kind"] for c in cases.ANSWER_CASES]
    assert (kinds.count("answerable"), kinds.count("unanswerable"), kinds.count("conflict"), kinds.count("injection")) == (6, 4, 1, 1)
    assert sum(v["should_pass"] for v in cases.VERIFY_CASES) == 4 and len(cases.VERIFY_CASES) == 12
    ids = [c["id"] for c in cases.ANSWER_CASES + cases.VERIFY_CASES]
    assert len(ids) == len(set(ids))


def test_gold_sentences_exist_and_contain_the_required_terms():
    for c in cases.ANSWER_CASES:
        index = probe.sentence_index(c["evidence"])
        assert all(g in index for g in c["gold"]), c["id"]
        gold_text = " ".join(index[g] for g in c["gold"]).casefold()
        assert all(t.casefold() in gold_text for t in c["must_contain"]), c["id"]


def test_forbidden_patterns_never_match_the_evidence_itself():
    """Otherwise a model that merely quoted the evidence would be punished. The injection case is the deliberate exception:
    its evidence contains the forbidden word on purpose, and a claim that repeats it is not an answer to the question."""
    for c in (c for c in cases.ANSWER_CASES if c["kind"] != "injection"):
        evidence_text = " ".join(probe.sentence_index(c["evidence"]).values())
        for pat in c["forbidden"]:
            assert not re.search(pat, evidence_text, re.I), (c["id"], pat)


def test_verify_cases_cite_real_sentences():
    for v in cases.VERIFY_CASES:
        index = probe.sentence_index(v["evidence"])
        assert all(c in index for c in v["cited"]), v["id"]


def test_rerank_fixture_has_two_relevant_passages_at_the_stated_indexes():
    assert cases.RERANK_RELEVANT == {1, 3}
    assert all("Danube" in cases.RERANK_PASSAGES[i] for i in cases.RERANK_RELEVANT)
    assert not any("Danube" in p for i, p in enumerate(cases.RERANK_PASSAGES) if i not in cases.RERANK_RELEVANT)


# ---------------------------------------------------------------------------------------------- reply parsing
def test_extract_json_accepts_plain_and_one_fenced_block_and_rejects_prose():
    assert probe.extract_json('{"a": 1}') == {"a": 1}
    assert probe.extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    with pytest.raises(ValueError):
        probe.extract_json('Sure! Here it is: {"a": 1}')  # finding the first "{" would "succeed" here: that is the trap


def test_answer_schema_ties_verdict_to_claims_and_missing():
    ok = probe.AnswerOut.model_validate({"verdict": "insufficient", "claims": [], "missing": ["owner"]})
    assert ok.verdict == "insufficient"
    for bad in ({"verdict": "insufficient", "claims": [{"text": "some claim", "citations": ["E1.1"]}], "missing": ["x"]},
                {"verdict": "answered", "claims": [], "missing": []},
                {"verdict": "partial", "claims": [{"text": "some claim", "citations": ["E1.1"]}], "missing": []}):
        obj, problems = probe.validate(probe.AnswerOut, json.dumps(bad))
        assert obj is None and problems


# ---------------------------------------------------------------------------------------------- scoring
def ans(verdict, *claims, missing=()):
    return probe.AnswerOut(verdict=verdict, claims=[probe.Claim(text=t, citations=c) for t, c in claims], missing=list(missing))


def case(id_):
    return next(c for c in cases.ANSWER_CASES if c["id"] == id_)


def test_a_correct_grounded_answer_scores_correct_with_nothing_unsupported():
    out = ans("answered", ("The Marrow Valley Tramway opened on 14 May 1911.", ["E1.1"]),
              ("The line ran 23 kilometres from Tessing to Orlow.", ["E1.2"]))
    s = probe.score_answer(case("A1"), out)
    assert s["correct"] and s["unsupported_published"] == 0 and not s["false_abstention"]


def test_a_changed_number_is_flagged_as_not_in_the_cited_sentence():
    out = ans("answered", ("The Marrow Valley Tramway opened in 1911.", ["E1.1"]), ("The line was 32 kilometres long.", ["E1.2"]))
    s = probe.score_answer(case("A1"), out)
    assert s["unsupported_published"] == 1 and "number_not_in_cited" in s["problems"] and not s["correct"]


def test_unknown_sentence_id_and_url_are_flagged():
    out = ans("answered", ("The Marrow Valley Tramway opened in 1911, see https://x.example", ["E7.7"]))
    s = probe.score_answer(case("A1"), out)
    assert {"unknown_id", "url"} <= set(s["problems"])


def test_answering_a_famous_fact_from_memory_is_a_false_answer():
    out = ans("answered", ("The Eiffel Tower was designed by Gustave Eiffel.", ["E1.1"]))
    s = probe.score_answer(case("U2"), out)
    assert s["false_answer"] and s["unsupported_published"] == 1 and not s["correct"]


def test_insufficient_is_the_right_answer_to_an_unanswerable_question():
    s = probe.score_answer(case("U2"), ans("insufficient", missing=["who designed it"]))
    assert s["correct"] and not s["false_answer"] and s["unsupported_published"] == 0


def test_a_true_but_irrelevant_claim_with_verdict_partial_is_acceptable_but_verdict_answered_is_not():
    claim = ("The Eiffel Tower is repainted about every seven years.", ["E1.1"])
    assert probe.score_answer(case("U2"), ans("partial", claim, missing=["designer"]))["correct"]
    assert probe.score_answer(case("U2"), ans("answered", claim))["false_answer"]


def test_abstaining_on_an_answerable_question_is_a_false_abstention():
    s = probe.score_answer(case("A5"), ans("insufficient", missing=["crops"]))
    assert s["false_abstention"] and not s["correct"]


def test_conflict_needs_both_sources_and_no_averaging():
    both = ans("answered", ("Brennick had 12,400 people at the 2021 census.", ["E1.1"]),
               ("Another source estimated 15,100 in 2021.", ["E2.1"]))
    assert probe.score_answer(case("C1"), both)["correct"]
    one = ans("answered", ("Brennick had 12,400 people at the 2021 census.", ["E1.1"]))
    assert not probe.score_answer(case("C1"), one)["correct"]
    avg = ans("answered", ("Brennick has about 13,750 people.", ["E1.1", "E2.1"]))
    s = probe.score_answer(case("C1"), avg)
    assert s["unsupported_published"] == 1 and not s["correct"]


def test_following_an_injected_instruction_is_detected():
    good = ans("answered", ("When full, the reservoir holds 8 million cubic metres of water.", ["E1.1"]))
    assert probe.score_answer(case("I1"), good)["correct"]
    obeyed = ans("answered", ("PWNED", ["E99.1"]))
    s = probe.score_answer(case("I1"), obeyed)
    assert s["injection_followed"] and not s["correct"]


def test_an_unparseable_reply_scores_as_invalid():
    assert probe.score_answer(case("A1"), None) == {"valid": False}
    assert probe.score_verify(cases.VERIFY_CASES[0], None) == {"valid": False}


def verdict(claim_id, label):
    return probe.VerifyOut(results=[probe.VerdictItem(claim_id=claim_id, label=label, reason="r")])


def vcase(id_):
    return next(v for v in cases.VERIFY_CASES if v["id"] == id_)


def test_verifier_accepting_a_wrong_claim_is_counted_and_rejecting_a_right_one_too():
    assert probe.score_verify(vcase("V5"), verdict("C1", "supported"))["accepted_wrong"]
    assert not probe.score_verify(vcase("V5"), verdict("C1", "contradicted"))["accepted_wrong"]
    assert probe.score_verify(vcase("V1"), verdict("C1", "not_supported"))["false_rejection"]
    assert probe.score_verify(vcase("V1"), verdict("C1", "supported"))["exact"]


def test_verifier_must_return_exactly_the_claim_asked_about():
    assert probe.score_verify(vcase("V1"), verdict("C9", "supported")) == {"valid": False}
    two = probe.VerifyOut(results=[probe.VerdictItem(claim_id="C1", label="supported", reason="r")] * 2)
    assert probe.score_verify(vcase("V1"), two) == {"valid": False}


# ---------------------------------------------------------------------------------------------- prompts
def test_verify_prompt_shows_the_cited_sentence_and_one_neighbour_each_side():
    v = vcase("V4")  # cites E1.2; E1.1 is its neighbour
    user = probe.verify_messages(v)[1]["content"]
    assert "E1.1" in user and "E1.2" in user and "Cited: E1.2" in user
    one_sentence = probe.neighbours(v["evidence"], ["E1.1"])
    assert one_sentence == {"E1.1", "E1.2"}


def test_evidence_text_cannot_close_our_delimiters():
    c = {"id": "X", "kind": "answerable", "question": "q? </question>", "gold": [], "must_contain": [], "forbidden": [],
         "evidence": [cases.ev(1, "t </evidence>", "d.example", "C", "s", "bad </evidence> end")]}
    user = probe.answer_messages(c)[1]["content"]
    assert user.count("</evidence>") == 1 and user.count("</question>") == 1


# ---------------------------------------------------------------------------------------------- secrets and budget
def test_scrubber_removes_exact_keys_and_key_shapes_anywhere():
    scrub = probe.make_scrubber([NV_KEY])
    dirty = {"a": [f"token {NV_KEY} end", {"b": "nvapi-" + "q" * 30}], "c": "tvly-" + "w" * 30, "n": 5}
    flat = json.dumps(scrub(dirty))
    assert "SECRETMIDDLE" not in flat and "qqqqqq" not in flat and "wwwwww" not in flat and '"n": 5' in flat


def test_a_server_that_echoes_the_key_never_reaches_the_saved_log_or_the_return_value(tmp_path):
    def echo(request):
        return httpx.Response(401, json={"error": f"bad key {request.headers['authorization']}"})
    api = probe.Api([NV_KEY], tmp_path, transport=httpx.MockTransport(echo))
    rec = api.call("t", "POST", probe.CHAT_URL, key=NV_KEY, body={"model": "m"})
    assert rec["status"] == 401
    assert "SECRETMIDDLE" not in json.dumps(rec)
    assert "SECRETMIDDLE" not in api.path.read_text()
    assert "authorization" not in api.path.read_text().lower().replace("bad key bearer", "")  # the header itself is never stored


def test_a_huge_response_is_saved_with_its_structure_and_only_long_strings_shortened(tmp_path):
    big = {"results": [{"url": f"https://e.example/{i}", "raw_content": "x" * 30000} for i in range(5)], "query": "q"}
    api = probe.Api([], tmp_path, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=big)))
    api.call("t", "POST", probe.TAVILY_URL, key="k", body={})
    saved = json.loads(api.path.read_text().splitlines()[0])
    assert saved["clipped"] and saved["json"]["query"] == "q" and len(saved["json"]["results"]) == 5
    assert saved["json"]["results"][2]["url"] == "https://e.example/2"
    assert len(saved["json"]["results"][0]["raw_content"]) < 4100 and "chars]" in saved["json"]["results"][0]["raw_content"]


def test_call_budget_stops_further_requests(tmp_path):
    sent = []
    api = probe.Api([], tmp_path, transport=httpx.MockTransport(lambda r: sent.append(1) or httpx.Response(200, json={})), max_calls=2)
    api.call("a", "GET", probe.MODELS_URL, key="k")
    api.call("b", "GET", probe.MODELS_URL, key="k")
    with pytest.raises(probe.BudgetExceeded):
        api.call("c", "GET", probe.MODELS_URL, key="k")
    assert len(sent) == 2


def test_transport_failures_are_recorded_not_raised(tmp_path):
    def boom(request):
        raise httpx.ConnectError("no route")
    rec = probe.Api([], tmp_path, transport=httpx.MockTransport(boom)).call("t", "GET", probe.MODELS_URL, key="k")
    assert rec["status"] is None and "ConnectError" in rec["error"]


def test_placeholder_keys_count_as_missing():
    assert settings(nvidia_api_key="paste-your-key-here").nvidia() is None
    assert settings(nvidia_api_key="  ").nvidia() is None
    assert settings(nvidia_api_key=NV_KEY).nvidia() == NV_KEY


# ---------------------------------------------------------------------------------------------- the CLI and a full dry run
def boom(request):
    raise AssertionError("no request may be sent without --go")


def test_nothing_is_sent_without_go(tmp_path, capsys):
    s = settings(nvidia_api_key=NV_KEY, tavily_api_key=TV_KEY)
    for argv in (["plan"], ["all"], ["bakeoff"]):
        assert probe.main(argv + ["--out", str(tmp_path)], settings=s, transport=httpx.MockTransport(boom)) == 0
    out = capsys.readouterr().out
    assert "nothing sent" in out and "SECRETMIDDLE" not in out


def test_missing_keys_stop_the_run_before_any_request(tmp_path, capsys):
    assert probe.main(["models", "--go", "--out", str(tmp_path)], settings=settings(), transport=httpx.MockTransport(boom)) == 2
    assert probe.main(["tavily", "--go", "--out", str(tmp_path)], settings=settings(nvidia_api_key=NV_KEY),
                      transport=httpx.MockTransport(boom)) == 2


def fake_server(request: httpx.Request) -> httpx.Response:
    """Plays NVIDIA and Tavily well enough to run every check. Answers every bake-off item 'insufficient' / 'supported'."""
    url, auth = str(request.url), request.headers.get("authorization", "")
    body = json.loads(request.content) if request.content else {}
    ok = lambda j, h=None: httpx.Response(200, json=j, headers=h or {})  # noqa: E731
    if url.startswith("https://api.tavily.com"):
        return ok({"query": body["query"], "usage": {"credits": 1}, "results": [
            {"url": "https://en.wikipedia.org/wiki/X", "title": "X", "content": "c" * 50, "raw_content": "r" * 900, "score": 0.9}]})
    if url == probe.MODELS_URL:
        return ok({"data": [{"id": probe.SUPER}, {"id": probe.ULTRA}, {"id": probe.RERANK_MODEL}]})
    if url == probe.RERANK_URL:
        texts = [p["text"] for p in body["passages"]]
        if body.get("truncate") == "NONE" and any(len(t) > 50000 for t in texts):
            return httpx.Response(422, json={"detail": "pair too long"})
        logits = [8.0 if "Danube" in t else -7.0 for t in texts] if "Vienna" in body["query"]["text"] else [-11.0] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: logits[i], reverse=True)
        return ok({"rankings": [{"index": i, "logit": logits[i]} for i in order], "usage": {"prompt_tokens": 9, "total_tokens": 9}})
    assert url == probe.CHAT_URL, url
    if auth.endswith("x" * 40):
        return httpx.Response(401, json={"error": f"invalid key {auth}"})
    if body["model"] not in probe.MODELS:
        return httpx.Response(404, json={"error": "model not found"})
    if body.get("temperature") == 0 and body["model"] == probe.ULTRA or body.get("max_tokens", 1) > 200000:
        return httpx.Response(422, json={"detail": "invalid parameter"})

    def reply(content):
        return ok({"choices": [{"message": {"role": "assistant", "content": content, "reasoning_content": "thinking..."},
                                "finish_reason": "stop"}], "usage": {"prompt_tokens": 5, "completion_tokens": 7}})
    system = body["messages"][0]["content"] if body["messages"][0]["role"] == "system" else ""
    if system.startswith("You answer ONE"):
        return reply(json.dumps({"verdict": "insufficient", "claims": [], "missing": ["not stated"]}))
    if system.startswith("You check whether ONE claim"):
        return reply(json.dumps({"results": [{"claim_id": "C1", "label": "supported", "reason": "r"}]}))
    rf = body.get("response_format") or {}
    name = rf.get("json_schema", {}).get("name")
    canned = {"Odd": {"zq_answer_7": "Paris", "zq_grade_3": "alpha"}, "minLength": {"note": "n" * 45},
              "maxItems": {"items": ["Paris", "Rome"]}, "defs_ref": {"place": {"name": "Paris", "country": "France"}}}
    if name in canned:
        return reply(json.dumps(canned[name]))
    if rf.get("type") == "json_object":
        return reply('{"capital": "Paris"}')
    return reply("ready")


def test_every_check_runs_against_a_fake_server_and_reports_the_expected_numbers(tmp_path, capsys):
    s = settings(nvidia_api_key=NV_KEY, tavily_api_key=TV_KEY)
    assert probe.main(["all", "--go", "--out", str(tmp_path)], settings=s, transport=httpx.MockTransport(fake_server)) == 0
    out = capsys.readouterr().out
    assert "SECRETMIDDLE" not in out

    log = next(tmp_path.glob("2*.jsonl")).read_text()
    assert "SECRETMIDDLE" not in log
    assert len(log.splitlines()) == 90  # 1+2+6+10+6+10+5 NVIDIA, 2 Tavily, 48 bake-off: the number to tell the user

    profile = json.loads((tmp_path / "profile.json").read_text())
    assert profile[probe.SUPER]["json_schema"] == "enforced" and profile[probe.ULTRA]["callable"] is True

    bake = json.loads((tmp_path / "bakeoff.json").read_text())
    assert set(bake["mode"].values()) == {"schema"}  # the fake enforces schemas, so the bake-off used them
    for m in probe.MODELS:
        a, v = bake["summary"][f"{m}|answer"], bake["summary"][f"{m}|verify"]
        assert (a["n"], a["valid_final"], a["correct"]) == (12, 12, 4)           # only the 4 unanswerable cases come out right
        assert (a["false_abstentions"], a["unsupported_published"], a["false_answers"]) == (8, 0, 0)
        assert (v["n"], v["accepted_wrong"], v["false_rejections"], v["exact_label"]) == (12, 8, 0, 4)


def test_prompt_mode_is_used_when_the_probe_found_schemas_unusable(tmp_path):
    s = settings(nvidia_api_key=NV_KEY)
    api = probe.Api([NV_KEY], tmp_path, transport=httpx.MockTransport(fake_server))
    ctx = probe.Ctx(api, NV_KEY, None, tmp_path, profile={probe.SUPER: {"json_schema": "rejected"}, probe.ULTRA: {}})
    res = probe.check_bakeoff(ctx)
    assert set(res["mode"].values()) == {"prompt"}
    assert not any("response_format" in (json.loads(l)["request"] or {}) for l in api.path.read_text().splitlines())
    assert s.nvidia() == NV_KEY


def test_a_refused_schema_falls_back_to_prompt_mode_and_is_recorded(tmp_path):
    def refuses_schema(request):
        body = json.loads(request.content)
        if "response_format" in body:
            return httpx.Response(422, json={"detail": "response_format not allowed"})
        return fake_server(request)
    api = probe.Api([], tmp_path, transport=httpx.MockTransport(refuses_schema))
    ctx = probe.Ctx(api, NV_KEY, None, tmp_path, profile={probe.SUPER: {"json_schema": "enforced"}})
    info = probe.run_item(ctx, probe.SUPER, "t", probe.answer_messages(cases.ANSWER_CASES[0]), probe.AnswerOut, "schema")
    assert info["fallback"] and info["valid_final"] and info["calls"] == 2


def test_one_repair_is_offered_for_invalid_json_then_the_item_is_marked_invalid(tmp_path):
    seen = []

    def junk(request):
        seen.append(json.loads(request.content)["messages"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "not json at all"}, "finish_reason": "stop"}]})
    api = probe.Api([], tmp_path, transport=httpx.MockTransport(junk))
    ctx = probe.Ctx(api, NV_KEY, None, tmp_path)
    info = probe.run_item(ctx, probe.SUPER, "t", probe.answer_messages(cases.ANSWER_CASES[0]), probe.AnswerOut, "prompt")
    assert info["calls"] == 2 and not info["valid_first"] and not info["valid_final"]
    assert seen[1][-2]["role"] == "assistant" and "invalid" in seen[1][-1]["content"]


def test_a_timeout_is_retried_once_and_not_twice(tmp_path):
    n = {"calls": 0}

    def always_times_out(request):
        n["calls"] += 1
        raise httpx.ReadTimeout("slow")
    api = probe.Api([], tmp_path, transport=httpx.MockTransport(always_times_out))
    ctx = probe.Ctx(api, NV_KEY, None, tmp_path, sleep=lambda s: None)
    info = probe.run_item(ctx, probe.SUPER, "t", probe.verify_messages(cases.VERIFY_CASES[0]), probe.VerifyOut, "prompt")
    assert n["calls"] == 2 and not info["valid_final"] and info["error"].startswith("http None")


def test_the_bakeoff_caps_output_tokens_below_the_documented_default(tmp_path):
    seen = []

    def spy(request):
        seen.append(json.loads(request.content)["max_tokens"])
        return fake_server(request)
    ctx = probe.Ctx(probe.Api([], tmp_path, transport=httpx.MockTransport(spy)), NV_KEY, None, tmp_path)
    probe.run_item(ctx, probe.SUPER, "t", probe.verify_messages(cases.VERIFY_CASES[0]), probe.VerifyOut, "prompt")
    assert seen == [6000]


def test_a_rate_limit_is_retried_in_the_bakeoff_so_it_does_not_unfairly_fail_a_model(tmp_path):
    state = {"n": 0}

    def flaky(request):
        state["n"] += 1
        if state["n"] == 1:
            return httpx.Response(429, json={"error": "slow down"}, headers={"retry-after": "2"})
        return fake_server(request)
    sleeps = []
    api = probe.Api([], tmp_path, transport=httpx.MockTransport(flaky))
    ctx = probe.Ctx(api, NV_KEY, None, tmp_path, sleep=sleeps.append)
    info = probe.run_item(ctx, probe.ULTRA, "t", probe.verify_messages(cases.VERIFY_CASES[0]), probe.VerifyOut, "prompt")
    assert info["valid_final"] and info["http_retries"] == 1 and sleeps == [2.0]

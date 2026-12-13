"""Tests for the answer pipeline, using a fake search index and a fake LLM so they run in seconds."""

from chatbot.rag import answer, build_prompt, format_sources
from chatbot.store import SearchResult


class FakeStore:
    def __init__(self, results):
        self.results = results
        self.queries = []

    def search(self, query, k=4):
        self.queries.append(query)
        return self.results[:k]


ARC = SearchResult("Apply for ARC extension online before it expires.", "OGA campus life", "https://oga/arc", 0.71)
NHI = SearchResult("NHI starts six months after you receive your ARC.", "OGA campus life", "https://oga/arc", 0.40)
NOISE = SearchResult("The library opens at 8am.", "Library", "https://lib", 0.05)


def test_prompt_numbers_passages_and_includes_question():
    prompt = build_prompt("How do I renew my ARC?", [ARC, NHI])
    assert "[1] (from: OGA campus life)" in prompt
    assert "[2]" in prompt
    assert "How do I renew my ARC?" in prompt


def test_answer_passes_retrieved_passages_to_llm():
    seen = {}

    def fake_llm(system, user):
        seen["system"], seen["user"] = system, user
        return "Apply online before it expires. Sources: [1]"

    ans = answer("How do I renew my ARC?", FakeStore([ARC, NHI]), generate=fake_llm)
    assert ans.text.startswith("Apply online")
    assert ans.sources == [ARC, NHI]
    assert "ONLY from the numbered passages" in seen["system"]
    assert ARC.text in seen["user"]


def test_low_scoring_passages_are_dropped():
    ans = answer("How do I renew my ARC?", FakeStore([ARC, NOISE]), generate=lambda s, u: "ok")
    assert ans.sources == [ARC]


def test_no_relevant_passages_means_no_llm_call_and_a_fallback():
    def must_not_be_called(system, user):
        raise AssertionError("LLM should not be called")

    ans = answer("What's the weather on Mars?", FakeStore([NOISE]), generate=must_not_be_called)
    assert "couldn't find" in ans.text
    assert "dos@my.nthu.edu.tw" in ans.text
    assert ans.sources == []


def test_format_sources_lists_each_url_once():
    ans = answer("q", FakeStore([ARC, NHI]), generate=lambda s, u: "ok")
    assert format_sources(ans).count("https://oga/arc") == 1

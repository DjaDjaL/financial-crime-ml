"""RAG building blocks (fincrime.agent.rag) and the guidance tool, without downloading any model."""

import datetime as dt
import json

import pytest

from fincrime.agent.harness import start_case
from fincrime.agent.rag import BM25, Chunk, Retriever, evaluate_retrieval, load_chunks, rrf, slug
from fincrime.agent.tools import ToolBox


def test_chunks_have_stable_unique_ids(tmp_path):
    (tmp_path / "guide.md").write_text("# Guide\nIntro text.\n## Fan-out (basics)\nOne account pays many.\n"
                                       "## Tipping-off\nNever tell the customer.\n", encoding="utf-8")
    ids = [c.id for c in load_chunks(tmp_path)]
    assert ids == ["guide#intro", "guide#fan-out-basics", "guide#tipping-off"]
    assert slug("Rapid movement of funds (pass-through)") == "rapid-movement-of-funds-pass-through"


def test_real_knowledge_base_and_bm25_level():
    import yaml

    from fincrime.common.config import repo_path

    chunks = load_chunks(repo_path("knowledge/aml"))
    questions = yaml.safe_load(repo_path("knowledge/aml/eval_questions.yaml").read_text(encoding="utf-8"))
    summary, detail = evaluate_retrieval(Retriever(chunks), questions, ["bm25"])
    assert len(chunks) >= 30 and len(detail) == len(questions) == 30
    assert 0.5 < summary[0]["recall@5"] <= 1.0  # keyword search alone already finds most answers


def test_bm25_prefers_rare_matching_words_and_rrf_fuses():
    bm = BM25(["cash deposit at the branch", "tipping-off rule never tell the customer", "branch opening hours"])
    assert int(bm.scores("tell the customer").argmax()) == 1
    assert rrf([[0, 1, 2], [1, 0, 2]])[2] == 2  # an item ranked last twice stays last


def test_missing_gold_is_detected():
    r = Retriever([Chunk("a#x", "a", "x", "text")])
    with pytest.raises(ValueError):
        evaluate_retrieval(r, [{"q": "q", "gold": ["a#nope"]}], ["bm25"])


class FakeStore:
    def alert(self, alert_id):
        return {"alert_id": alert_id, "tx_id": 1, "timestamp": dt.datetime(2022, 9, 14), "from_key": "1|A",
                "to_key": "2|B", "from_entity_type": "Corporation", "to_entity_type": "Individual",
                "amount_usd": 10.0, "amount_paid": 10.0, "payment_currency": "US Dollar", "amount_received": 10.0,
                "receiving_currency": "US Dollar", "payment_format": "ACH", "score_final": 0.9, "probability": 0.9,
                "reasons": json.dumps([])}


class StubRetriever:
    def search(self, query, k, level):
        return [Chunk("procedure_l1#tipping-off", "procedure_l1", "Tipping-off", "Never contact the customer.")]


def test_guidance_tool_only_when_a_retriever_is_given():
    plain = start_case(ToolBox(FakeStore(), "T-1"), "agent")
    assert "search_guidance" not in [t["name"] for t in plain.tools]
    box = ToolBox(FakeStore(), "T-1", retriever=StubRetriever())
    with_rag = start_case(box, "agent")
    assert "search_guidance" in [t["name"] for t in with_rag.tools]
    text, err = box.call("search_guidance", {"query": "can I call the client?"})
    assert not err and json.loads(text)["passages"][0]["id"] == "procedure_l1#tipping-off"
    assert box.guidance_seen == ["procedure_l1#tipping-off"]
    assert box.call("search_guidance", {"query": " "})[1]  # empty query -> explained error

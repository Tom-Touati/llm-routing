from llm_router.facets import parse_decomposition, parse_grades


def test_parse_decomposition_normalises_types_and_ids():
    text = '<think>x</think>{"requirements": [{"id": "a", "text": "Compute the total", "type": "Arithmetic"},' \
           ' {"id": "b", "text": "End with Answer: <n>", "type": "weird"}]}'
    reqs = parse_decomposition(text)
    assert [r["id"] for r in reqs] == ["r1", "r2"]
    assert reqs[0]["type"] == "arithmetic" and reqs[1]["type"] == "other"


def test_parse_decomposition_rejects_garbage():
    assert parse_decomposition("no json here") is None
    assert parse_decomposition('{"requirements": []}') is None


def test_parse_grades_requires_every_requirement():
    text = '{"items": [{"id": "r1", "verdict": "addressed", "hallucinated": false, "vague": false},' \
           ' {"id": "r2", "verdict": "missed", "hallucinated": true, "vague": false}]}'
    items = parse_grades(text, ["r1", "r2"])
    assert items[1]["verdict"] == "missed" and items[1]["hallucinated"] is True
    assert parse_grades(text, ["r1", "r2", "r3"]) is None
    assert parse_grades('{"items": [{"id": "r1", "verdict": "great"}]}', ["r1"]) is None


def test_parse_card_and_card_text_dropout():
    from llm_router.facets import card_text, parse_card

    raw = '{"requirements": [{"id": "r1", "text": "Compute growth", "type": "arithmetic"}], "topics": ["finance"],' \
          ' "knowledge_fields": ["accounting"], "answer_type": "Number", "expected_answer": "about 25%",' \
          ' "useful_when": "budget review", "likely_pitfalls": "confusing percent and points", "difficulty": "3", "language": "en"}'
    card = parse_card(raw)
    assert card["answer_type"] == "number" and card["difficulty"] == 3 and card["topics"] == ["finance"]
    reqs = [{"id": "r1", "text": "Compute growth", "type": "arithmetic"}]
    full = card_text(card, reqs, question="How much did revenue grow?")
    dropped = card_text(card, reqs, question="How much did revenue grow?", missing={"expected_answer", "topics"})
    assert "about 25%" in full and "expected_answer: missing" in dropped and "topics: missing" in dropped
    assert parse_card("garbage")["topics"] is None

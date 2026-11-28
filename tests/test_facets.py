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

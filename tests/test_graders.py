import os

import pytest

from llm_router.data import graders as G


def test_strip_thinking():
    assert G.strip_thinking("<think>hmm</think>Answer: B") == "Answer: B"
    assert G.strip_thinking("ok <think>never closed") == "ok"


@pytest.mark.parametrize("out,letter", [
    ("Answer: C", "C"), ("The answer is (B).", "B"), ("**D)** because", "D"), ("A", "A"),
    ("I think B is wrong, the answer is C", "C"),
])
def test_mc_letter(out, letter):
    assert G.grade_mc_letter(out, {"letter": letter, "n_choices": 4}).score == 1.0


def test_mc_letter_wrong():
    assert G.grade_mc_letter("Answer: A", {"letter": "B"}).score == 0.0


def test_numeric():
    gold = {"value": 1234.5}
    assert G.grade_numeric("so the total is $1,234.50. Answer: 1234.5", gold).score == 1.0
    assert G.grade_numeric("#### 1234.5", gold).score == 1.0
    assert G.grade_numeric("Answer: 12", gold).score == 0.0
    assert G.grade_numeric("\\boxed{18}", {"value": 18}).score == 1.0
    assert G.grade_numeric("25%", {"value": 0.25, "allow_pct_scale": True}).score == 1.0


def test_exact_and_squad():
    assert G.grade_exact_match("It was Paris, France.", {"answers": ["Paris"]}).score == 1.0
    assert G.grade_exact_match("London", {"answers": ["Paris"]}).score == 0.0
    s = G.grade_squad_f1("Denver Broncos", {"answers": ["the Denver Broncos"]}).score
    assert s == 1.0
    assert G.grade_squad_f1("The passage does not mention it.", {"answers": []}).score == 1.0


def test_label_match():
    gold = {"label": "card_arrival", "label_names": ["card_arrival", "card", "lost_or_stolen_card"]}
    assert G.grade_label_match("card_arrival", gold).score == 1.0
    assert G.grade_label_match("Intent: card arrival.", gold).score == 1.0
    assert G.grade_label_match("lost or stolen card", gold).score == 0.0


def test_function_call():
    gold = {"calls": [{"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}]}
    out = '<tool_call>{"name": "get_weather", "arguments": {"city": "paris", "days": "3"}}</tool_call>'
    assert G.grade_function_call(out, gold).score == 1.0
    out2 = '```json\n[{"name": "get_weather", "arguments": {"city": "Rome", "days": 3}}]\n```'
    assert G.grade_function_call(out2, gold).score == 0.0


def test_bfcl_function_call():
    gold = {"bfcl": True, "calls": [{"name": "area", "arguments": {"base": [10], "height": [5], "unit": ["", "cm"]}}]}
    assert G.grade_function_call('[{"name": "area", "arguments": {"base": 10, "height": 5}}]', gold).score == 1.0
    assert G.grade_function_call('[{"name": "area", "arguments": {"base": 10, "height": 5, "unit": "cm"}}]', gold).score == 1.0
    assert G.grade_function_call('[{"name": "area", "arguments": {"base": 10}}]', gold).score == 0.0
    assert G.grade_function_call('[{"name": "area", "arguments": {"base": 10, "height": 5, "x": 1}}]', gold).score == 0.0


def test_sql_exec():
    ctx = "CREATE TABLE t (a INT, b TEXT); INSERT INTO t VALUES (1,'x'),(2,'y'),(3,'x');"
    gold = {"context": ctx, "sql": "SELECT COUNT(*) FROM t WHERE b='x'"}
    assert G.grade_sql_exec("```sql\nSELECT count(a) FROM t WHERE b = 'x';\n```", gold).score == 1.0
    assert G.grade_sql_exec("SELECT COUNT(*) FROM t", gold).score == 0.0
    assert G.grade_sql_exec("SELECT nonsense FROM nowhere", gold).score == 0.0


def test_exact_match_require_all_and_numeric_alias():
    gold = {"answers": ["Paris", "Rome"], "require_all": True}
    assert G.grade_exact_match("Paris, Rome", gold).score == 1.0
    assert G.grade_exact_match("Paris", gold).score == 0.0
    assert G.grade_exact_match("1200", {"answers": ["1,200"]}).score == 1.0


def test_json_match():
    gold = {"object": {"name": "Ann", "age": 31}}
    assert G.grade_json_match('{"name": "ann", "age": 31}', gold).score == 1.0
    assert G.grade_json_match('{"name": "Bob", "age": 31}', gold).score == 0.5


@pytest.mark.skipif(os.name != "posix", reason="code execution grading runs on the Linux research box only")
def test_code_exec():
    gold = {"tests": "assert add(2, 3) == 5", "entry_point": "add"}
    assert G.grade_code_exec("```python\ndef add(a, b):\n    return a + b\n```", gold).score == 1.0
    assert G.grade_code_exec("```python\ndef add(a, b):\n    return a - b\n```", gold).score == 0.0

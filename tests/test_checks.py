from llm_router.serve.checks import check_answer

SAMPLE_INTENT = ('Classify the intent of this customer message as one of: card_lost, refund_request, billing_question, '
                 'account_access. Message: "I was charged twice for the same subscription this month, can you help?"')


def test_options_accepts_listed_label_with_spaces():
    assert check_answer(SAMPLE_INTENT, "billing question") is None
    assert check_answer(SAMPLE_INTENT, "refund_request") is None


def test_options_flags_invented_label():
    assert "listed options" in check_answer(SAMPLE_INTENT, "duplicate_charge")


def test_empty_and_cut_off():
    assert check_answer("What is 2+2?", "  ") == "empty answer"
    assert "cut off" in check_answer("Explain TCP.", "TCP is a protocol that", cut_off=True)


def test_json_invalid_and_invented_value():
    q = 'Extract the vendor and the city as JSON from this text: "Invoice from Northwind Ltd, shipped to Leeds."'
    assert check_answer(q, '{"vendor": "Northwind Ltd", "city": "Leeds"}') is None
    assert check_answer(q, "vendor Northwind, city Leeds") == "invalid JSON"
    assert "not in the text" in check_answer(q, '{"vendor": "Contoso", "city": "Leeds"}')


def test_function_schema():
    q = ('You can call: [{"name": "get_weather", "description": "weather", "parameters": {"type": "object", '
         '"properties": {"city": {"type": "string"}}}}] What is the weather in Paris?')
    assert check_answer(q, '[{"name": "get_weather", "arguments": {"city": "Paris"}}]') is None
    assert "not offered" in check_answer(q, '[{"name": "get_forecast", "arguments": {"city": "Paris"}}]')
    assert "argument" in check_answer(q, '[{"name": "get_weather", "arguments": {"town": "Paris"}}]')


def test_sql_against_schema():
    q = "CREATE TABLE orders (id INT, customer TEXT, total REAL); Which customer has the largest order?"
    ok = "```sql\nSELECT customer FROM orders ORDER BY total DESC LIMIT 1;\n```"
    bad = "```sql\nSELECT name FROM customers ORDER BY total DESC LIMIT 1;\n```"
    assert check_answer(q, ok) is None
    assert "does not exist" in check_answer(q, bad)


def test_python_syntax():
    assert check_answer("Write a function.", "```python\ndef f(x):\n    return x +\n```") == "Python syntax error"
    assert check_answer("Write a function.", "```python\ndef f(x):\n    return x + 1\n```") is None


def test_grounded_short_answer():
    passage = "Passage: " + "The Treaty of Westphalia was signed in 1648 in Osnabrueck and Muenster. " * 10
    q = passage + "\nQuestion: Where was the treaty signed?"
    assert check_answer(q, "Osnabrueck and Muenster") is None
    assert "not found in the provided text" in check_answer(q, "Vienna Austria")
    assert check_answer(q, "The passage does not mention it.") is None


def test_unfenced_sql_is_checked_too():
    q = ("Given the tables CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT); CREATE TABLE "
         "orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL); write a SQL query for the top country.")
    bad = "SELECT country, SUM(amount) FROM orders GROUP BY country\n\nExplanation: sums the amounts."
    good = ("SELECT c.country, SUM(o.amount) FROM orders o JOIN customers c ON c.id = o.customer_id "
            "GROUP BY c.country ORDER BY 2 DESC LIMIT 1;\n\nExplanation: joins the tables.")
    assert "does not exist" in check_answer(q, bad)
    assert check_answer(q, good) is None


def test_function_call_shapes():
    q = ('You have these functions: [{"name": "book_room", "description": "Book a room", "parameters": {"type": "object", '
         '"properties": {"room": {"type": "string"}, "hours": {"type": "number"}}}}]. Reply with the function call as JSON.')
    for ok in ('{"name": "book_room", "arguments": {"room": "Orion", "hours": 2}}',
               '{"function": "book_room", "parameters": {"room": "Orion", "hours": 2}}',
               '{"function": {"name": "book_room", "arguments": "{\\"room\\": \\"Orion\\"}"}}'):
        assert check_answer(q, ok) is None, ok
    assert "not offered" in check_answer(q, '{"function": "cancel_room", "parameters": {"room": "Orion"}}')

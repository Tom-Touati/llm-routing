"""Route the demo messages in balanced and in the demo-only scaled mode, side by side (T4 demo checkout)."""
from llm_router.serve.engine import RouterEngine

PROBES = ["yo", "i love toast", "how much is 2+2", "what's the capital of Canada?",
          "write a SQL query for the 5 most recent orders", "prove that sqrt 2 is irrational",
          "explain how transformers use attention", "how to python code a list", "taverna", "toaster oven",
          "summarise this: the meeting moved to Friday because the client asked for more time"]
e = RouterEngine("artifacts/router")
print("| message | balanced (shipped) | scaled X=50% | scaled reason |")
print("|---|---|---|---|")
for t in PROBES:
    b, s = e.route(t, "balanced"), e.route(t, "scaled")
    print(f"| {t[:48]} | {b.arm} | {s.arm} | {s.explanation.reason[:110]} |")

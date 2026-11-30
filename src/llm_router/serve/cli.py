"""Command-line demo.

  llm-router run samples/sample_inputs.txt [--mode balanced] [--compare-modes] [--vs-basic] [--route-only]
  llm-router ask "How do I reverse a linked list in Python?" --compare-modes
  llm-router chat                       interactive; ':mode deep' switches mode, ':compare' toggles, ':q' quits
  llm-router bench                      measure this machine's speed per model and calibrate the timing
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .checks import check_answer
from .timing import LOCAL_PROFILE, TIMINGS, MachineCalibration

ROOT = Path(__file__).resolve().parents[3]
MODES = ["fast", "economy", "balanced", "accurate", "deep"]


def read_questions(path: str) -> list[str]:
    """.txt (blocks separated by blank lines, or one per line), .jsonl / .json / .csv with a question field."""
    p = Path(path)
    raw = p.read_text(encoding="utf-8-sig")
    pick = lambda o: o if isinstance(o, str) else next((o[k] for k in ("question", "prompt", "text", "input") if o.get(k)), None)
    if p.suffix == ".jsonl":
        items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    elif p.suffix == ".json":
        o = json.loads(raw)
        items = o if isinstance(o, list) else o.get("questions", [])
    elif p.suffix == ".csv":
        items = [{k.lower(): v for k, v in r.items()} for r in csv.DictReader(raw.splitlines())]
    else:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
        if len(blocks) <= 1:
            blocks = [line.strip() for line in raw.splitlines() if line.strip()]
        items = [re.sub(r"^\s*(?:Q?\d+[\.\):]|[-*•])\s+", "", b) for b in blocks]
    return [q for q in map(pick, items) if q and q.strip()]


class Terminal:
    """Reads interactive questions without stray terminal bytes. Some terminals (seen over Windows OpenSSH) send an ESC
    after Enter: the terminal echoed it as '^[' in the middle of the output, it became the first character of the next
    question, and the terminal then took ESC + the first letter as an escape sequence ('how much' shown as 'ow much').
    While a question is being handled, echo is off; pending bytes are discarded before the prompt; escape sequences
    and control characters are removed from what was read."""

    CONTROL = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b|[\x00-\x08\x0b-\x1f\x7f]")

    def __init__(self, stream=None):
        self.fd, self.tio = None, None
        stream = stream or sys.stdin
        try:
            import termios
            if stream.isatty():
                self.fd, self.tio = stream.fileno(), termios
        except (ImportError, AttributeError, ValueError, OSError):
            pass

    @classmethod
    def clean(cls, text: str) -> str:
        return cls.CONTROL.sub("", text).strip()

    def echo(self, on: bool) -> None:
        if self.fd is None:
            return
        try:
            attrs = self.tio.tcgetattr(self.fd)
            attrs[3] = (attrs[3] | self.tio.ECHO) if on else (attrs[3] & ~self.tio.ECHO)
            self.tio.tcsetattr(self.fd, self.tio.TCSANOW, attrs)
        except self.tio.error:
            pass

    def read(self, console: Console, prompt: str) -> str:
        if self.fd is not None:
            try:
                self.tio.tcflush(self.fd, self.tio.TCIFLUSH)
            except self.tio.error:
                pass
        self.echo(True)
        try:
            return self.clean(console.input(prompt))
        finally:
            self.echo(False)


class View:
    """Everything the demo prints. Notes and metadata are short '-' lines so the answer stands out."""

    def __init__(self, console: Console | None = None):
        self.c = console or Console()

    def note(self, text: str) -> None:
        style = "yellow" if text.startswith("[warn]") else "dim"
        self.c.print(Text(" - " + text.removeprefix("[warn]"), style=style))

    def question(self, text: str, idx: int | None = None) -> None:
        self.c.print(Panel(Text(text[:1200]), title=f"Q{idx}" if idx else "question", title_align="left", border_style="cyan"))

    def decision(self, rq, engine) -> None:
        e = rq.explanation
        risk = e.extras.get("halluc_risk")
        t = Table(box=None, header_style="bold", pad_edge=False)
        for col, just in (("model", "left"), ("quality", "right"), ("time", "right")) + ((("halluc. risk", "right"),) if risk else ()):
            t.add_column(col, justify=just)
        for a in engine.arm_ids:
            chosen = a == rq.arm
            row = [Text(("→ " if chosen else "  ") + a, style="bold green" if chosen else ""), f"{e.q[a]:.2f}", f"{e.latency_s[a]:.1f}s"]
            t.add_row(*row + ([f"{risk[a]:.0%}"] if risk else []))
        self.c.print(t)
        self.note(f"{rq.requested} → {rq.arm}: {e.reason}")
        for n in rq.notes:
            self.note(n)
        if rq.basic_arm:
            self.note(f"topic routing would pick {rq.basic_arm} ({'same' if rq.basic_arm == rq.arm else 'differs'})")
        self.note(f"routed in {rq.route_ms:.0f} ms")

    def modes(self, routed: list) -> None:
        t = Table(box=None, header_style="bold")
        for col in ("mode", "model", "quality", "time", "why"):
            t.add_column(col)
        for rq in routed:
            e = rq.explanation
            mode = rq.requested if rq.mode == rq.requested else f"{rq.requested} (as {rq.mode})"
            t.add_row(mode, f"[green]{rq.arm}[/green]", f"{e.q[rq.arm]:.2f}", f"{e.latency_s[rq.arm]:.1f}s", e.reason)
        self.c.print(t)

    def answer_start(self, arm: str, thinking: bool) -> None:
        self.c.print(f"[bold green]{arm}[/bold green]{' (thinking, deep mode)' if thinking else ''} ›")

    def stream(self, piece: str) -> None:
        self.c.print(piece, end="", markup=False, highlight=False, soft_wrap=True)

    def answer_end(self, total: float, predicted: float, first: float, check: str | None, checked: bool) -> None:
        self.c.print()
        status = "" if not checked else (" · answer checks ok" if not check else f" · check failed: {check}")
        self.note(f"{total:.1f}s (predicted {predicted:.1f}s), first token {first:.1f}s{status}")
        self.c.print()


class Demo:
    """Routes each question, prints the decision, answers with the chosen model, checks the answer and retries once
    with the next-ranked model if a check fails."""

    def __init__(self, engine, view: View, args):
        self.engine, self.view, self.args = engine, view, args

    def handle(self, text: str, idx: int | None = None) -> list[dict]:
        a = self.args
        self.view.question(text, idx)
        if a.compare_modes:
            routed = [self.engine.route(text, m, with_basic=a.vs_basic) for m in self.engine.mode_names]
            self.view.modes(routed)
            targets = routed if a.answer_all_modes else [r for r in routed if r.requested == a.mode]
        else:
            targets = [self.engine.route(text, a.mode, with_basic=a.vs_basic)]
            self.view.decision(targets[0], self.engine)
        records = []
        for rq in targets:
            rec = self.record(rq)
            if not a.route_only:
                rec.update(self.answer(rq))
            records.append(rec)
        return records

    @staticmethod
    def record(rq) -> dict:
        e = rq.explanation
        return {"question": rq.text, "mode": rq.requested, "decided_as": rq.mode, "arm": rq.arm, "reason": e.reason, "notes": rq.notes,
                "pred_quality": e.q, "pred_latency_s": e.latency_s, "basic_arm": rq.basic_arm,
                "halluc_risk": e.extras.get("halluc_risk"), "halluc_warning": "halluc_warning" in e.extras,
                "remote": bool(e.extras.get("remote")), "similarity_to_labelled": e.extras.get("similarity_to_labelled")}

    def answer(self, rq) -> dict:
        checked = not self.args.no_check
        out = self.generate(rq, rq.arm, checked)
        if not checked or not out["check"]:
            return out
        nxt = next((a for a in rq.ranking if a != rq.arm), None)
        if nxt is None:
            return out
        self.view.note(f"[warn]retrying once with {nxt}")
        retry = self.generate(rq, nxt, checked)
        return {**retry, "first_answer": out["answer"], "first_arm": rq.arm, "first_check": out["check"],
                "retried_with": nxt, "latency_s": out["latency_s"] + retry["latency_s"]}

    def generate(self, rq, arm: str, checked: bool) -> dict:
        runner = self.engine.runner
        used = runner.answering_arm(arm, rq.mode)
        if not runner.is_loaded(used):
            t = time.time()
            runner.backend(used)
            self.view.note(f"loaded {used} in {time.time() - t:.1f}s (--preload loads every model up front)")
        self.view.answer_start(used, used != arm)
        t0, first, parts = time.time(), None, []
        for piece in runner.stream(arm, rq.text, rq.mode):
            first = first if first is not None else time.time() - t0
            parts.append(piece)
            self.view.stream(piece)
        total, text = time.time() - t0, "".join(parts)
        check = check_answer(rq.text, text, runner.cut_off(arm, rq.mode)) if checked else None
        predicted = rq.explanation.latency_s[arm]
        self.view.answer_end(total, predicted, first or 0.0, check, checked)
        return {"answer": text, "latency_s": total, "predicted_latency_s": predicted, "check": check}

    def chat(self) -> list[dict]:
        names = "|".join(self.engine.mode_names)
        self.view.c.print(f"[bold]interactive[/bold]: type a question; ':mode <{names}>', ':compare', ':q'")
        records, term = [], Terminal()
        try:
            while True:
                try:
                    q = term.read(self.view.c, f"[bold cyan]{self.args.mode}>[/bold cyan] ")
                except (EOFError, KeyboardInterrupt):
                    break
                if q in (":q", ":quit", "exit"):
                    break
                if q.startswith(":mode"):
                    m = q.split()[-1]
                    if m in self.engine.mode_names:
                        self.args.mode = m
                elif q == ":compare":
                    self.args.compare_modes = not self.args.compare_modes
                    self.view.note(f"compare modes: {self.args.compare_modes}")
                elif q:
                    records += self.handle(q)
        finally:
            term.echo(True)                      # never leave the user's shell without echo
        return records


def bench(args, view: View) -> int:
    cmd = [sys.executable, str(ROOT / "scripts" / "bench_cpu.py"), "--out", str(LOCAL_PROFILE)]
    cmd += ["--threads", str(args.threads)] if args.threads else []
    cmd += ["--server-bin", args.server_bin] if args.server_bin else []
    rc = subprocess.call(cmd)
    if rc != 0:
        return rc
    art = Path(args.artifact_dir) if args.artifact_dir else ROOT / "artifacts" / "router"
    r = MachineCalibration(art).fit()
    f, promise = r["speed_factor"], r["fast_promise_s"]
    speed = f"{f:.1f}x slower" if f >= 1 else f"{1 / f:.1f}x faster"
    usage = lambda u: ", ".join(f"{a} {s:.0%}" for a, s in sorted(u.items(), key=lambda kv: -kv[1]) if s >= 0.005)
    bal = r["usage"]["balanced"]
    view.c.print(f"[bold]calibrated on {r['n_calibration']} labelled questions[/bold]")
    view.note(f"this machine is {speed} than the reference machine the router was evaluated on")
    view.note(f"relative timing (default): the same choices as the evaluation (balanced: {usage(bal['evaluation'])}); "
              f"times shown in this machine's seconds; fast mode keeps {r['fast_share_relative']:.0%} of answers within "
              f"{promise:.1f}s on the reference, {promise * f:.1f}s here")
    view.note(f"absolute timing (--timing absolute): choices follow this machine's speeds (balanced: {usage(bal['absolute'])}); "
              f"fast mode: {r['fast_share_absolute']:.0%} within {promise:.1f}s here")
    return 0


def build_engine(args, view: View):
    from .engine import RouterEngine

    urls = json.loads(Path(args.server_urls).read_text()) if args.server_urls else None
    with view.c.status("loading router…"):
        eng = RouterEngine(args.artifact_dir, backend=args.backend, server_urls=urls, n_threads=args.threads,
                           max_resident=args.max_resident, n_ctx=args.ctx, timing=args.timing)
    view.note(f"router {eng.meta.get('router_name')}, trained on {eng.meta.get('n_train', '?')} labelled questions; "
              f"models: {', '.join(eng.arm_ids)}")
    view.note(eng.timing.describe())
    if args.preload and not args.route_only:
        with view.c.status("loading models…"):
            eng.runner.warm_up(eng.arm_ids)
    return eng


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="llm-router")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "ask", "chat"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("file")
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--mode", default="balanced", choices=MODES)
        p.add_argument("--compare-modes", action="store_true", help="show the decision under every mode")
        p.add_argument("--answer-all-modes", action="store_true", help="with --compare-modes, also answer in every mode")
        p.add_argument("--vs-basic", action="store_true", help="also show topic routing's pick")
        p.add_argument("--route-only", action="store_true", help="show routing decisions without generating")
        p.add_argument("--no-check", action="store_true", help="skip the answer checks (and their one retry)")
        p.add_argument("--timing", default="relative", choices=TIMINGS,
                       help="relative: same choices as the evaluation on any machine (default); absolute: follow this machine's speeds")
        p.add_argument("--out", help="write a JSONL transcript")
        p.add_argument("--artifact-dir")
        p.add_argument("--backend", default="auto", choices=["auto", "llama_cpp", "server"])
        p.add_argument("--server-urls", help="JSON file {model_id: url} when using llama-server")
        p.add_argument("--threads", type=int)
        p.add_argument("--preload", action="store_true", help="load all models before the first question")
        p.add_argument("--max-resident", type=int, default=0, help="keep at most N models in RAM (0 = all); 2 on 16 GB laptops")
        p.add_argument("--ctx", type=int, default=4096, help="context window per loaded model")
    b = sub.add_parser("bench")
    b.add_argument("--threads", type=int)
    b.add_argument("--server-bin")
    b.add_argument("--artifact-dir")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    view = View()
    if args.cmd == "bench":
        sys.exit(bench(args, view))
    engine = build_engine(args, view)
    if args.mode not in engine.mode_names:
        sys.exit(f"mode {args.mode!r} is not in this router artifact; choose from {', '.join(engine.mode_names)}")
    demo = Demo(engine, view, args)
    if args.cmd == "run":
        qs = read_questions(args.file)
        view.c.print(f"[bold]{len(qs)} questions from {args.file}[/bold]\n")
        records = [r for i, q in enumerate(qs, 1) for r in demo.handle(q, i)]
    elif args.cmd == "ask":
        records = demo.handle(args.question)
    else:
        records = demo.chat()
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


if __name__ == "__main__":
    main()

"""Command-line demo.

  llm-router run samples/sample_inputs.txt [--mode balanced] [--compare-modes] [--vs-basic] [--route-only]
  llm-router ask "How do I reverse a linked list in Python?" --compare-modes
  llm-router chat                       interactive; type ':mode deep' to switch modes, ':q' to quit
  llm-router bench                      measure this machine's CPU speed per model (latency model)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()
MODES = ["fast", "balanced", "accurate", "deep"]          # classic modes (cluster router)
ALL_MODES = MODES + ["economic", "performance", "best3"]  # density-aware router; the engine says which it has


def read_questions(path: str) -> list[str]:
    p = Path(path)
    raw = p.read_text(encoding="utf-8-sig")
    if p.suffix == ".jsonl":
        out = []
        for line in raw.splitlines():
            if line.strip():
                o = json.loads(line)
                out.append(o.get("question") or o.get("prompt") or o.get("text") or o.get("input"))
        return [q for q in out if q]
    if p.suffix == ".json":
        o = json.loads(raw)
        items = o if isinstance(o, list) else o.get("questions", [])
        return [i if isinstance(i, str) else (i.get("question") or i.get("prompt")) for i in items]
    if p.suffix == ".csv":
        rows = list(csv.DictReader(raw.splitlines()))
        key = next((k for k in (rows[0].keys() if rows else []) if k.lower() in ("question", "prompt", "text", "input")), None)
        return [r[key] for r in rows if key and r[key].strip()]
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    if len(blocks) <= 1:
        blocks = [l.strip() for l in raw.splitlines() if l.strip()]
    return [re.sub(r"^\s*(?:Q?\d+[\.\):]|[-*•])\s+", "", b) for b in blocks]


def decision_table(rq, engine) -> Table:
    e = rq.explanation
    t = Table(show_header=True, header_style="bold", box=None, pad_edge=False)
    t.add_column("arm")
    t.add_column("pred. quality", justify="right")
    if e.depth is not None and rq.mode == "deep":
        t.add_column("pred. depth", justify="right")
    t.add_column("pred. latency", justify="right")
    risk = (e.extras or {}).get("halluc_risk")
    if risk:
        t.add_column("halluc. risk", justify="right")
    for a in engine.arm_ids:
        mark = "→ " if a == rq.arm else "  "
        style = "bold green" if a == rq.arm else ""
        row = [Text(mark + a, style=style), f"{e.q[a]:.2f}"]
        if e.depth is not None and rq.mode == "deep":
            row.append(f"{e.depth[a]:.2f}")
        row.append(f"{e.latency_s[a]:.1f}s")
        if risk:
            row.append(f"{risk[a]:.0%}")
        t.add_row(*row)
    return t


def show_route(rq, engine, idx: int | None = None):
    head = f"[bold]Q{idx}[/bold] " if idx is not None else ""
    console.print(Panel(Text(rq.text[:1200]), title=f"{head}question", title_align="left", border_style="cyan"))
    console.print(decision_table(rq, engine))
    line = f"[bold]mode[/bold]={rq.mode}  [bold]selected[/bold]=[green]{rq.arm}[/green]  ({rq.explanation.reason})  routing {rq.route_ms:.0f} ms"
    ex = rq.explanation.extras or {}
    if "density" in ex:
        sparse_note = " (sparse: stronger models only)" if ex.get("sparse") else ""
        line += f"\n[dim]neighbourhood density {ex['density']:.2f}{sparse_note}[/dim]"
    if rq.shots:
        sims = ", ".join(f"{s['sim']:.2f}" for s in rq.shots)
        line += f"\n[dim]adding {len(rq.shots)} similar solved example(s) to the prompt (similarity {sims})[/dim]"
    if ex.get("remote"):
        line += "\n[magenta]unfamiliar kind of question: logged for labelling[/magenta]"
    if "halluc_warning" in ex:
        line += (f"\n[yellow]high hallucination risk for this question ({ex['halluc_warning']:.0%}): "
                 f"verify the answer against a source[/yellow]")
    if rq.basic_arm:
        same = "same" if rq.basic_arm == rq.arm else "differs"
        line += f"\n[dim]basic router ({engine.meta.get('basic_name', 'basic')}) would pick {rq.basic_arm} ({same})[/dim]"
    console.print(line)


def answer_best3(engine, rq) -> dict:
    t0 = time.time()
    outs = []
    for a in rq.top3:
        engine._backend_for(a)
        t1 = time.time()
        txt = engine.generate(a, rq.text, rq.mode, rq.shots)
        outs.append(txt)
        console.print(f"[dim]{a}: {time.time() - t1:.1f}s, {len(txt)} chars[/dim]")
    t1 = time.time()
    k = engine.judge_best3(rq.text, outs)
    console.print(f"[dim]judge ({engine.judge_arm}) {time.time() - t1:.1f}s → answer {k + 1}[/dim]")
    console.print(f"[bold green]{rq.top3[k]}[/bold green] (picked by the judge):")
    console.print(outs[k], markup=False, highlight=False, soft_wrap=True)
    total = time.time() - t0
    console.print(f"[dim]total {total:.1f}s for three answers and the judge[/dim]\n")
    return {"answer": outs[k], "latency_s": total, "best3": {"arms": rq.top3, "picked": rq.top3[k]}}


def answer(engine, rq, check: bool = True) -> dict:
    if rq.mode == "best3" and rq.top3:
        return answer_best3(engine, rq)
    out = _answer_with(engine, rq, rq.arm)
    if not check:
        return out
    from .checks import check_answer

    problem = check_answer(rq.text, out["answer"], engine.last_cut_off(rq.arm, rq.mode))
    out["check"] = problem
    nxt = next((a for a in (rq.ranking or []) if a != rq.arm), None)
    if problem and nxt:
        console.print(f"[yellow]check failed: {problem} → retrying once with {nxt}[/yellow]")
        retry = _answer_with(engine, rq, nxt)
        retry["check"] = check_answer(rq.text, retry["answer"], engine.last_cut_off(nxt, rq.mode))
        if retry["check"]:
            console.print(f"[yellow]the retry also fails a check ({retry['check']}); showing it with that warning[/yellow]")
        return {**retry, "first_answer": out["answer"], "first_arm": rq.arm, "first_check": problem, "retried_with": nxt,
                "latency_s": out["latency_s"] + retry["latency_s"]}
    if problem:
        console.print(f"[yellow]check failed: {problem} (no other model to retry with)[/yellow]")
    return out


def _answer_with(engine, rq, arm: str) -> dict:
    used = engine.answer_arm(arm, rq.mode)
    note = " (thinking enabled for deep mode)" if used != rq.arm else ""
    t_load = time.time()
    engine._backend_for(used)  # load the model now if it is not resident, so load time isn't counted as answer time
    load_s = time.time() - t_load
    if load_s > 0.5:
        console.print(f"[dim]loaded {used} in {load_s:.1f}s (not resident yet; use --preload to load all models up front)[/dim]")
    console.print(f"[bold green]{used}[/bold green] answering{note}…")
    t0 = time.time()
    first = None
    parts = []
    for piece in engine.stream_answer(arm, rq.text, rq.mode, rq.shots):
        if first is None:
            first = time.time() - t0
        parts.append(piece)
        console.print(piece, end="", markup=False, highlight=False, soft_wrap=True)
    total = time.time() - t0
    console.print()
    pred = rq.explanation.latency_s[arm]
    console.print(f"[dim]latency {total:.1f}s (predicted {pred:.1f}s), first token {first or 0:.1f}s[/dim]\n")
    return {"answer": "".join(parts), "latency_s": total, "predicted_latency_s": pred}


def handle(engine, text: str, args, idx=None) -> list[dict]:
    records = []
    modes = [m for m in engine.mode_names if m != "best3"] if args.compare_modes else [args.mode]
    if args.compare_modes:
        console.print(Panel(Text(text[:1200]), title=f"Q{idx} question" if idx else "question", title_align="left", border_style="cyan"))
        t = Table(box=None, header_style="bold")
        for c in ("mode", "selected arm", "pred. quality", "pred. latency", "why"):
            t.add_column(c)
        routed = []
        for m in modes:
            rq = engine.route(text, m, with_basic=args.vs_basic)
            routed.append(rq)
            t.add_row(m, f"[green]{rq.arm}[/green]", f"{rq.explanation.q[rq.arm]:.2f}", f"{rq.explanation.latency_s[rq.arm]:.1f}s",
                      rq.explanation.reason)
        console.print(t)
        targets = routed if args.answer_all_modes else [r for r in routed if r.mode == args.mode]
    else:
        rq = engine.route(text, args.mode, with_basic=args.vs_basic)
        show_route(rq, engine, idx)
        targets = [rq]
    for rq in targets:
        rec = {"question": text, "mode": rq.mode, "arm": rq.arm, "reason": rq.explanation.reason,
               "pred_quality": rq.explanation.q, "pred_latency_s": rq.explanation.latency_s, "basic_arm": rq.basic_arm,
               "halluc_risk": (rq.explanation.extras or {}).get("halluc_risk"),
               "halluc_warning": "halluc_warning" in (rq.explanation.extras or {}),
               "remote": bool((rq.explanation.extras or {}).get("remote")),
               "similarity_to_labelled": (rq.explanation.extras or {}).get("similarity_to_labelled")}
        if not args.route_only:
            if args.compare_modes:
                console.print(f"[bold]{rq.mode}[/bold] →", end=" ")
            rec.update(answer(engine, rq, check=not args.no_check))
        records.append(rec)
    return records


def build_engine(args):
    from .engine import RouterEngine

    urls = json.loads(Path(args.server_urls).read_text()) if args.server_urls else None
    with console.status("loading router…"):
        eng = RouterEngine(args.artifact_dir, backend=args.backend, server_urls=urls, n_threads=args.threads,
                           max_resident=args.max_resident, n_ctx=args.ctx)
    console.print(f"[dim]router: {eng.meta.get('router_name')} | arms: {', '.join(eng.arm_ids)} | "
                  f"trained on {eng.meta.get('n_train', '?')} labelled prompts[/dim]")
    if args.preload and not args.route_only:
        with console.status("loading models…"):
            eng.warm_up()
    return eng


def main(argv=None):
    ap = argparse.ArgumentParser(prog="llm-router")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "ask", "chat"):
        p = sub.add_parser(name)
        if name == "run":
            p.add_argument("file")
        if name == "ask":
            p.add_argument("question")
        p.add_argument("--mode", default="balanced", choices=ALL_MODES)
        p.add_argument("--compare-modes", action="store_true", help="show the decision under every mode")
        p.add_argument("--answer-all-modes", action="store_true", help="with --compare-modes, also generate in every mode")
        p.add_argument("--vs-basic", action="store_true", help="also show the strongest basic router's pick")
        p.add_argument("--route-only", action="store_true", help="show routing decisions without generating")
        p.add_argument("--no-check", action="store_true", help="skip the answer checks (and their one retry)")
        p.add_argument("--out", help="write a JSONL transcript")
        p.add_argument("--artifact-dir")
        p.add_argument("--backend", default="auto", choices=["auto", "llama_cpp", "server"])
        p.add_argument("--server-urls", help="JSON file {model_id: url} when using llama-server")
        p.add_argument("--threads", type=int)
        p.add_argument("--preload", action="store_true", help="load all models before the first question")
        p.add_argument("--max-resident", type=int, default=0, help="keep at most N models in RAM (0 = all); use 2-3 on 8 GB laptops")
        p.add_argument("--ctx", type=int, default=4096, help="context window per loaded model")
    b = sub.add_parser("bench")
    b.add_argument("--threads", type=int, default=None)
    b.add_argument("--server-bin")
    b.add_argument("--artifact-dir")
    b.add_argument("--no-recalibrate", action="store_true", help="measure speeds only; keep the shipped mode settings")
    args = ap.parse_args(argv)

    if args.cmd == "bench":
        import subprocess

        root = Path(__file__).resolve().parents[3]
        cmd = [sys.executable, str(root / "scripts" / "bench_cpu.py")]
        if args.threads:
            cmd += ["--threads", str(args.threads)]
        if args.server_bin:
            cmd += ["--server-bin", args.server_bin]
        rc = subprocess.call(cmd)
        if rc == 0 and not args.no_recalibrate:
            from .recalibrate import recalibrate

            art = Path(args.artifact_dir) if args.artifact_dir else root / "artifacts" / "router"
            r = recalibrate(art)
            if "skipped" in r:
                console.print(f"[dim]modes not recalibrated: {r['skipped']}[/dim]")
            else:
                b, a = r["before"], r["after"]
                console.print(f"modes recalibrated for this machine ({r['n_calibration']} calibration questions): "
                              f"balanced {b['balanced_lam']:.4f} -> {a['balanced_lam']:.4f} quality per second; "
                              f"fast plans for {b['fast_budget_s']:.1f} -> {a['fast_budget_s']:.1f} s "
                              f"({r['fast_within_budget']:.0%} within the 11.8 s promise)")
        sys.exit(rc)

    engine = build_engine(args)
    if args.mode not in engine.mode_names:
        sys.exit(f"mode {args.mode!r} is not available with this router; choose from {engine.mode_names}")
    records = []
    if args.cmd == "run":
        qs = read_questions(args.file)
        console.print(f"[bold]{len(qs)} questions from {args.file}[/bold]\n")
        for i, q in enumerate(qs, 1):
            records += handle(engine, q, args, i)
    elif args.cmd == "ask":
        records += handle(engine, args.question, args)
    else:
        console.print(f"[bold]interactive mode[/bold]: type a question; ':mode <{'|'.join(engine.mode_names)}>', ':compare', ':q'")
        while True:
            try:
                q = console.input(f"[bold cyan]{args.mode}>[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not q:
                continue
            if q in (":q", ":quit", "exit"):
                break
            if q.startswith(":mode"):
                m = q.split()[-1]
                if m in engine.mode_names:
                    args.mode = m
                continue
            if q == ":compare":
                args.compare_modes = not args.compare_modes
                console.print(f"compare modes: {args.compare_modes}")
                continue
            records += handle(engine, q, args)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

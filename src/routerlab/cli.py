"""Command-line entry point: ``routerlab {score,embed,evaluate,demo}``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .metrics import pareto_front
from .routers import cascade, oracle, single, sweep_cascade

MODEL_IDS = {
    "0.5b": "Qwen/Qwen2.5-0.5B-Instruct",
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "3b": "Qwen/Qwen2.5-3B-Instruct",
}


def _fmt(x: float | None, pct: bool = True) -> str:
    if x is None:
        return "n/a"
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def report_markdown(summary: dict) -> str:
    ladder = summary.get("ladder", ["0.5b", "1.5b", "3b"])
    top = ladder[-1].upper()
    lines = [
        f"| policy | operating point | test accuracy | Δ vs {top} (95% CI) | cost "
        f"| saving (95% CI) | share {' / '.join(s.upper() for s in ladder)} |",
        "|---|---|---|---|---|---|---|",
    ]
    for s, v in summary["singles"].items():
        lines.append(
            f"| always {s.upper()} | - | {_fmt(v['accuracy'])} | - | {v['mean_cost']:.3f} | - | - |"
        )
    for name, entry in summary["policies"].items():
        for label in ("match_99", "match_97"):
            e = entry.get(label)
            if not e:
                lines.append(f"| {name} | {label} | not reachable | | | | |")
                continue
            sh = e["share_by_model"]
            lines.append(
                f"| {name} | {label} (thr {', '.join(f'{t:.2f}' for t in e['thresholds'])}) "
                f"| {_fmt(e['accuracy'])} "
                f"| {100 * e['delta_vs_top']:+.1f} [{100 * e['delta_ci95'][0]:+.1f}, "
                f"{100 * e['delta_ci95'][1]:+.1f}] "
                f"| {e['mean_cost']:.3f} "
                f"| {_fmt(e['cost_saving'])} % [{_fmt(e['cost_saving_ci95'][0])}, "
                f"{_fmt(e['cost_saving_ci95'][1])}] "
                "| " + " / ".join(f"{100 * sh[s]:.0f}" for s in ladder) + " % |"
            )
    o = summary["oracle"]
    lines.append(
        f"| oracle (upper bound) | - | {_fmt(o['accuracy'])} | - | {o['mean_cost']:.3f} | - | - |"
    )
    return "\n".join(lines)


def demo() -> str:
    """Synthetic three-model ladder: shows the cascade logic without any download."""
    rng = np.random.default_rng(7)
    n = 4000
    y = rng.integers(0, 4, n)
    difficulty = rng.uniform(0, 1, n)
    probs = []
    for skill in (0.35, 0.55, 0.75):
        logits = rng.normal(0, 1, (n, 4))
        logits[np.arange(n), y] += 4 * (skill - difficulty) + 1.0
        e = np.exp(logits - logits.max(1, keepdims=True))
        probs.append(e / e.sum(1, keepdims=True))
    costs = [0.16, 0.5, 1.0]
    scores = [p.max(1) for p in probs[:-1]]
    cands = sweep_cascade(probs, costs, scores, np.linspace(0, 1, 21))
    c = np.array([r.mean_cost() for _, r in cands])
    a = np.array([r.accuracy(y) for _, r in cands])
    front = pareto_front(c, a)
    big = single(probs, costs, 2)
    lines = ["### routerlab demo (synthetic data, no model download)", ""]
    lines.append(f"- always largest model: accuracy {100 * big.accuracy(y):.1f} %, cost 1.000")
    orc = oracle(probs, costs, y)
    lines.append(
        f"- oracle router: accuracy {100 * orc.accuracy(y):.1f} %, cost {orc.mean_cost():.3f}"
    )
    best = max(
        (i for i in front if a[i] >= 0.99 * big.accuracy(y)), key=lambda i: -c[i], default=None
    )
    if best is not None:
        lines.append(
            f"- cheapest max-probability cascade within 1 % of the largest model: "
            f"accuracy {100 * a[best]:.1f} %, cost {c[best]:.3f}, thresholds {cands[best][0]}"
        )
    r = cascade(probs, costs, scores, [0.9, 0.8])
    lines.append(
        f"- example cascade (0.90, 0.80): accuracy {100 * r.accuracy(y):.1f} %, "
        f"cost {r.mean_cost():.3f}"
    )
    return "\n".join(lines)


def _utf8_stdout() -> bool:
    import sys

    return (getattr(sys.stdout, "encoding", "") or "").lower().startswith("utf")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="routerlab", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score an MMLU split with one model (GPU)")
    s.add_argument("--size", choices=sorted(MODEL_IDS), required=True)
    s.add_argument("--split", default="test")
    s.add_argument("--batch-size", type=int, default=8)
    s.add_argument("--root", default=".")
    e = sub.add_parser("evaluate", help="fit routers on validation, report on test")
    e.add_argument("--root", default=".")
    e.add_argument("--n-boot", type=int, default=2000)
    sub.add_parser("demo", help="synthetic example, no download")
    args = ap.parse_args(argv)

    if args.cmd == "demo":
        print(demo())
    elif args.cmd == "score":
        import pandas as pd

        from .scoring import score_frame

        root = Path(args.root)
        df = pd.read_parquet(root / "data" / f"mmlu_{args.split}.parquet")
        r = score_frame(df, MODEL_IDS[args.size], batch_size=args.batch_size)
        frame = pd.DataFrame(r.probs, columns=["pA", "pB", "pC", "pD"])
        frame["letter_mass"] = r.letter_mass
        frame["prompt_tokens"] = r.prompt_tokens
        frame.to_parquet(root / "results" / f"scores_{args.split}_{args.size}.parquet")
        acc = float((r.probs.argmax(1) == df["answer"].to_numpy()).mean())
        print(f"accuracy {acc:.4f} in {r.seconds:.1f} s")
    elif args.cmd == "evaluate":
        from .evaluate import run

        root = Path(args.root)
        summary = run(root, n_boot=args.n_boot)
        (root / "results" / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        md = report_markdown(summary)
        (root / "results" / "report.md").write_text(md + "\n", encoding="utf-8")
        print(md.encode("ascii", "replace").decode() if not _utf8_stdout() else md)


if __name__ == "__main__":
    main()

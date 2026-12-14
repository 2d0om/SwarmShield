import argparse
import logging
import os
from pathlib import Path


def _load_env(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main() -> None:
    _load_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(prog="swarmshield")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="simulate an environment and run all agents")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--days", type=int, default=7)
    r.add_argument("--campaigns", type=int, default=8)
    r.add_argument("--fpr", type=float, default=0.002, help="target false-positive rate for alerts")
    r.add_argument("--llm", action="store_true", help="write summaries with Gemini (needs GEMINI_API_KEY)")
    r.add_argument("--retrain", action="store_true", help="refit the attack-path model")

    e = sub.add_parser("eval", help="multi-seed evaluation on held-out environments")
    e.add_argument("--seeds", type=int, default=5)
    e.add_argument("--first-seed", type=int, default=100)

    sub.add_parser("mcp", help="serve results to MCP clients over stdio")
    args = ap.parse_args()

    if args.cmd == "run":
        from . import pipeline

        cfg = pipeline.Config(seed=args.seed, days=args.days, campaigns=args.campaigns, target_fpr=args.fpr, llm=args.llm)
        res = pipeline.run(cfg, model=pipeline.load_or_train(cfg, retrain=args.retrain))
        m = res["meta"]
        print(f"{m['n_events']:,} events, {m['n_alerts']} alerts, {m['n_incidents']} incidents in {m['runtime_s']}s")
        for inc in res["incidents"][:10]:
            print(f"  {inc.id}  {inc.priority:<8} {inc.risk:5.1f}  {inc.principal:<18} {inc.campaign_type}")
        print("results written to output/run/")
    elif args.cmd == "eval":
        from . import evaluate

        evaluate.run(list(range(args.first_seed, args.first_seed + args.seeds)))
        print(Path("output/eval.md").read_text())
    elif args.cmd == "mcp":
        from .mcp_server import serve

        serve()


if __name__ == "__main__":
    main()

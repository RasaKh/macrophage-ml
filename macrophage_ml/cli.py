"""Commands for the public-data audit, evaluation, and release check."""

import argparse
import json

from .verify import ROOT, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("download", "audit", "prepare", "evaluate", "verify-release"):
        sub.add_parser(name)
    sub.choices["evaluate"].add_argument("--smoke", action="store_true")
    sub.choices["evaluate"].add_argument("--seed", type=int, default=42)
    sub.choices["verify-release"].add_argument("--run-id", required=True)
    args = parser.parse_args()
    if args.command == "download":
        from .data import download
        print(json.dumps(download(), indent=2))
    elif args.command == "audit":
        from .data import download, parse_metadata, task_cohort
        download()
        samples, _ = parse_metadata()
        cohort, eligible, donors = task_cohort(samples)
        print(json.dumps({"series_samples": len(samples), "macrophages": int(samples.description.eq("Macrophage").sum()),
                          "eligible_before_matching": len(eligible), "matched_donors": donors,
                          "included_samples": len(cohort)}, indent=2))
    elif args.command == "prepare":
        from .data import prepare
        task, audit = prepare()
        print(json.dumps(audit, indent=2))
    elif args.command == "evaluate":
        from .data import PROCESSED, prepare
        from .evaluate import run
        if not (PROCESSED / "task_definition.json").exists():
            prepare()
        path, metrics = run(seed=args.seed, quick=args.smoke)
        print(path)
        print(json.dumps({name: values["balanced_accuracy"] for name, values in metrics.items()}, indent=2))
    else:
        path = ROOT / "artifacts" / args.run_id
        print(json.dumps(verify(path), indent=2))


if __name__ == "__main__":
    main()

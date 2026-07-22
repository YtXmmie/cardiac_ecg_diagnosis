"""Compare strategy 1 and strategy 2 evaluation reports and produce a summary."""

import json
import os
import sys


def load_report(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./outputs")
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    strategies = ["contrastive", "mae"]
    reports = {}
    for strategy in strategies:
        path = os.path.join(args.output_dir, f"eval_report_{args.split}_{strategy}.json")
        reports[strategy] = load_report(path)

    if any(r is None for r in reports.values()):
        missing = [s for s, r in reports.items() if r is None]
        print(f"Missing evaluation reports for strategies: {missing}")
        print(f"Run first:")
        print(f"  python evaluate.py --checkpoint checkpoints/final_ecg_model_contrastive.pt --split {args.split} --report")
        print(f"  python evaluate.py --checkpoint checkpoints/final_ecg_model_mae.pt --split {args.split} --report")
        sys.exit(1)

    summary = {
        "split": args.split,
        "strategies": {},
        "winner": None,
        "both_pass": True,
    }

    best_strategy = None
    best_auroc = -float("inf")
    for strategy, report in reports.items():
        macro = report["metrics"]["macro"]
        pass_result = report["pass_result"]
        overall_pass = pass_result.get("overall_pass", False)
        summary["strategies"][strategy] = {
            "macro_auroc": macro["AUROC"],
            "macro_auprc": macro["AUPRC"],
            "macro_f1": macro["F1"],
            "overall_pass": overall_pass,
            "report_path": os.path.abspath(os.path.join(args.output_dir, f"eval_report_{args.split}_{strategy}.json")),
        }
        summary["both_pass"] = summary["both_pass"] and overall_pass
        if macro["AUROC"] > best_auroc:
            best_auroc = macro["AUROC"]
            best_strategy = strategy

    summary["winner"] = best_strategy

    output_path = os.path.join(args.output_dir, f"comparison_report_{args.split}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Human-readable summary.
    text_path = os.path.join(args.output_dir, f"comparison_summary_{args.split}.txt")
    with open(text_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write("Strategy Comparison Summary\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Split: {args.split}\n")
        for strategy, info in summary["strategies"].items():
            f.write(f"\n{strategy.upper()}:\n")
            f.write(f"  Macro AUROC: {info['macro_auroc']:.4f}\n")
            f.write(f"  Macro AUPRC: {info['macro_auprc']:.4f}\n")
            f.write(f"  Macro F1:    {info['macro_f1']:.4f}\n")
            f.write(f"  Pass:        {'YES' if info['overall_pass'] else 'NO'}\n")
        f.write(f"\nWinner by macro AUROC: {summary['winner'].upper()}\n")
        f.write(f"Both strategies pass criteria: {'YES' if summary['both_pass'] else 'NO'}\n")

    print(json.dumps(summary, indent=2))
    print(f"\nComparison report saved to {output_path}")
    print(f"Human-readable summary saved to {text_path}")


if __name__ == "__main__":
    main()

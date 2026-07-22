"""Error analysis for saved 3-class predictions.

Reads a CSV produced by `save_predictions.py` and computes per-class false
positive / false negative counts and probability distributions. Also compares
any available metadata columns (e.g. age, sex) between correct and incorrect
samples if such columns are present.
"""

import argparse
import os

import numpy as np
import pandas as pd


def analyze(csv_path: str, class_names: list, output_txt: str = None):
    df = pd.read_csv(csv_path)
    records = []

    for name in class_names:
        true_col = f"true_{name}"
        prob_col = f"prob_{name}"
        pred_col = f"pred_{name}"

        fp_mask = (df[true_col] == 0) & (df[pred_col] == 1)
        fn_mask = (df[true_col] == 1) & (df[pred_col] == 0)
        tp_mask = (df[true_col] == 1) & (df[pred_col] == 1)
        tn_mask = (df[true_col] == 0) & (df[pred_col] == 0)

        n_fp = int(fp_mask.sum())
        n_fn = int(fn_mask.sum())
        n_tp = int(tp_mask.sum())
        n_tn = int(tn_mask.sum())

        fp_probs = df.loc[fp_mask, prob_col]
        fn_probs = df.loc[fn_mask, prob_col]

        rec = {
            "class": name,
            "TP": n_tp,
            "TN": n_tn,
            "FP": n_fp,
            "FN": n_fn,
            "FP_mean_prob": float(fp_probs.mean()) if n_fp else np.nan,
            "FP_median_prob": float(fp_probs.median()) if n_fp else np.nan,
            "FN_mean_prob": float(fn_probs.mean()) if n_fn else np.nan,
            "FN_median_prob": float(fn_probs.median()) if n_fn else np.nan,
        }
        records.append(rec)

    summary = pd.DataFrame(records)
    print("\n=== Per-class error analysis ===")
    print(summary.to_string(index=False))

    # Metadata comparison for any non-prediction columns.
    meta_cols = [c for c in df.columns if c not in ["sample_idx"] and not c.startswith(("true_", "prob_", "pred_"))]
    if meta_cols:
        print("\n=== Metadata columns available ===")
        print(meta_cols)
        for name in class_names:
            pred_col = f"pred_{name}"
            true_col = f"true_{name}"
            correct_mask = df[pred_col] == df[true_col]
            error_mask = df[pred_col] != df[true_col]
            print(f"\n--- {name}: correct={correct_mask.sum()}, errors={error_mask.sum()} ---")
            for col in meta_cols:
                try:
                    correct_vals = pd.to_numeric(df.loc[correct_mask, col], errors="coerce")
                    error_vals = pd.to_numeric(df.loc[error_mask, col], errors="coerce")
                    print(
                        f"  {col}: correct mean={correct_vals.mean():.3f} (n={correct_vals.notna().sum()}), "
                        f"error mean={error_vals.mean():.3f} (n={error_vals.notna().sum()})"
                    )
                except Exception as e:
                    print(f"  {col}: could not summarize ({e})")
    else:
        print("\nNo metadata columns available for comparison.")

    if output_txt:
        os.makedirs(os.path.dirname(os.path.abspath(output_txt)) or ".", exist_ok=True)
        with open(output_txt, "w", encoding="utf-8") as f:
            f.write("Per-class error analysis\n")
            f.write(summary.to_string(index=False))
            f.write("\n")
        print(f"\nSaved summary to {output_txt}")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="outputs/error_analysis/test_predictions_3class.csv", help="Predictions CSV")
    parser.add_argument(
        "--class_names",
        type=str,
        nargs="+",
        default=["Cardiomegaly", "Effusion", "Atelectasis"],
    )
    parser.add_argument("--output", default="outputs/error_analysis/error_summary.txt", help="Text summary output")
    args = parser.parse_args()

    analyze(args.csv, args.class_names, args.output)


if __name__ == "__main__":
    main()

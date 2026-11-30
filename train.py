"""
Train the customer segmentation model.

Usage:
    python train.py                      # auto-select K, use data/Mall_Customers.csv
    python train.py --k 5                # force 5 clusters
    python train.py --data my_file.csv   # use another CSV with the same columns
    python train.py --no-plots           # skip saving chart images

Outputs (in models/):
    kmeans_model.joblib, scaler.joblib, model_metadata.joblib,
    clustered_customers.csv and chart images in models/plots/
"""

import argparse
import sys
from pathlib import Path

from src import config, visualization as viz
from src.data_loader import DataValidationError, load_dataset
from src.model_io import save_artifacts
from src.pipeline import run_training


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train K-Means customer segmentation.")
    parser.add_argument("--data", type=Path, default=config.DEFAULT_DATA_PATH,
                        help="Path to the Mall Customers CSV file.")
    parser.add_argument("--k", type=int, default=None,
                        help="Number of clusters (default: chosen by Silhouette Score).")
    parser.add_argument("--models-dir", type=Path, default=config.MODELS_DIR,
                        help="Folder where the model files are saved.")
    parser.add_argument("--no-plots", action="store_true", help="Do not save chart images.")
    return parser.parse_args(argv)


def save_plots(result, out_dir: Path) -> None:
    """Save the main charts as PNG files (useful for the README)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sel = result.selection
    centres = result.profiles.set_index("Cluster").rename(columns={
        "Avg_Age": config.AGE_COL, "Avg_Income": config.INCOME_COL,
        "Avg_Spending": config.SPENDING_COL})
    figures = {
        "elbow.png": viz.elbow_chart(sel.scores, sel.elbow_k, sel.chosen_k),
        "silhouette.png": viz.silhouette_chart(sel.scores, sel.chosen_k),
        "clusters_income_spending.png": viz.cluster_scatter(
            result.data, config.INCOME_COL, config.SPENDING_COL, result.segments, centres),
        "clusters_age_spending.png": viz.cluster_scatter(
            result.data, config.AGE_COL, config.SPENDING_COL, result.segments, centres),
    }
    for name, fig in figures.items():
        fig.savefig(out_dir / name, bbox_inches="tight")
        viz.close(fig)


def main(argv=None) -> int:
    args = parse_args(argv)

    try:
        print(f"Loading data from {args.data} ...")
        raw = load_dataset(args.data)
        result = run_training(raw, k=args.k)
    except (FileNotFoundError, DataValidationError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    rep = result.cleaning
    print(f"Rows loaded: {rep.rows_before} | after cleaning: {rep.rows_after} "
          f"(missing values: {sum(rep.missing_values.values())}, duplicate rows: "
          f"{rep.duplicate_rows}, duplicate IDs: {rep.duplicate_ids}, out of range: {rep.invalid_rows})")
    print(f"Features used: {', '.join(config.FEATURE_COLUMNS)}")

    print("\n k   inertia   silhouette")
    for _, row in result.selection.scores.iterrows():
        print(f"{int(row['k']):2d} {row['inertia']:9.2f} {row['silhouette']:11.4f}")
    sel = result.selection
    print(f"\nElbow Method suggests k = {sel.elbow_k}; best Silhouette Score at k = "
          f"{sel.best_silhouette_k}. Final model uses k = {sel.chosen_k}.")
    print(f"Final Silhouette Score: {result.silhouette:.4f}\n")

    print("Customer segments:")
    for seg, (_, prof) in zip(result.segments, result.profiles.iterrows()):
        print(f"  [{seg['cluster']}] {seg['name']:<28} n={int(prof['Customers']):3d}  "
              f"age={prof['Avg_Age']:5.1f}  income={prof['Avg_Income']:5.1f}k  "
              f"spending={prof['Avg_Spending']:5.1f}")

    paths = save_artifacts(result.model, result.scaler, result.metadata(), args.models_dir)
    csv_path = Path(args.models_dir) / "clustered_customers.csv"
    result.data.to_csv(csv_path, index=False)
    print("\nSaved:")
    for p in list(paths.values()) + [csv_path]:
        print(f"  {p}")

    if not args.no_plots:
        save_plots(result, Path(args.models_dir) / "plots")
        print(f"  charts -> {Path(args.models_dir) / 'plots'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

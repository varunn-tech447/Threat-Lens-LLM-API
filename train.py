"""Train the ThreatLens classifier and print evaluation metrics.

Usage:
    python train.py
"""

from threatlens.ml import train_model


def main() -> None:
    metadata = train_model()
    print("Training complete.")
    print(f"  Model:            {metadata['model_type']}")
    print(f"  Dataset rows:     {metadata['dataset_rows']}  {metadata['class_counts']}")
    print(f"  Held-out accuracy: {metadata['held_out_accuracy']:.2%}")
    for label, scores in metadata["held_out_report"].items():
        print(
            f"  {label:>9}: precision={scores['precision']:.2f} "
            f"recall={scores['recall']:.2f} f1={scores['f1']:.2f}"
        )
    print("  Saved model to models/threatlens_model.joblib")


if __name__ == "__main__":
    main()

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute accuracy, classification report, and text confusion matrix."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"Sample mismatch: y_true ({len(y_true)}) vs y_pred ({len(y_pred)}).")

    accuracy = accuracy_score(y_true, y_pred)
    report_str = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])

    # Plain text reporting
    print("\n" + "=" * 60)
    print(" EVALUATION RESULTS")
    print("=" * 60)
    print(f"\nOverall Accuracy: {accuracy * 100:.2f}%\n")
    print("Classification Report:")
    print("-" * 60)
    print(report_str)
    
    print("Confusion Matrix:")
    print("-" * 60)
    print("Rows = True label | Columns = Predicted label\n")
    
    col_headers = "".join(f"  [{i}]" for i in range(len(CLASS_NAMES)))
    print(f"{'':>18}{col_headers}")    

    for idx, row in enumerate(cm):
        label = CLASS_NAMES[idx]
        values = "".join(f"{v:5d} " for v in row)
        print(f"True [{idx}] {label:<12}|  {values}")
    print("=" * 60 + "\n")

    return {
        "accuracy": accuracy,
        "classification_report": report_str,
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str = "Confusion Matrix",
    output_dir: str = "results",
    filename: str = "confusion_matrix.png"
) -> None:
    """Plot the confusion matrix heatmap and save it to disk."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    save_path = Path(output_dir) / filename
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        linecolor="gray",
        ax=ax
    )
    
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Visual confusion matrix saved to: {save_path}")
    
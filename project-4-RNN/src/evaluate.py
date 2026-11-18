from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    activity_labels: Dict[int, str],
    device: torch.device,
) -> Dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)
            loss = criterion(logits, yb)

            batch_size = yb.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            preds = logits.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_targets.extend(yb.cpu().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    avg_loss = total_loss / total_samples
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )

    ordered_ids = sorted(activity_labels.keys())
    target_names = [activity_labels[i] for i in ordered_ids]

    cm = confusion_matrix(y_true, y_pred, labels=ordered_ids)
    report_str = classification_report(
        y_true, y_pred, labels=ordered_ids, target_names=target_names, digits=4, zero_division=0
    )

    return {
        "loss": float(avg_loss),
        "accuracy": acc,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_str,
    }
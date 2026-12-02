"""Avaliação no conjunto de teste e gravação das previsões."""
import csv

import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, loader, device):
    """Avalia o modelo e devolve perda, acurácia e as previsões de cada imagem."""
    model.eval()
    all_logits, all_targets = [], []
    for x, y in loader:
        all_logits.append(model(x.to(device)).cpu())
        all_targets.append(y)

    logits = torch.cat(all_logits)
    y_true = torch.cat(all_targets)
    probs = logits.softmax(dim=1)
    y_pred = probs.argmax(dim=1)

    return {
        "loss": F.cross_entropy(logits, y_true).item(),
        "acc": (y_pred == y_true).float().mean().item(),
        "y_true": y_true,
        "y_pred": y_pred,
        "probs": probs,
    }


def save_predictions(path, y_true, y_pred, probs):
    """Grava um CSV com uma linha por imagem: idx, y_true, y_pred, prob_0 ... prob_9."""
    num_classes = probs.shape[1]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["idx", "y_true", "y_pred"] + [f"prob_{c}" for c in range(num_classes)])
        for i, (t, p, row) in enumerate(zip(y_true.tolist(), y_pred.tolist(), probs.tolist())):
            writer.writerow([i, t, p] + [f"{v:.6f}" for v in row])

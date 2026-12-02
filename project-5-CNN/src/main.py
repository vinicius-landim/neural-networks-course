"""Treina e avalia todos os modelos e grava os resultados em CSV.

Uso:
    python main.py                 # roda todos os modelos
    python main.py model1 model5   # roda só os modelos indicados

Saídas (em results/):
    results.csv              uma linha por modelo (melhor checkpoint)
    history.csv              uma linha por modelo e época
    predictions/<modelo>.csv previsões no teste, uma linha por imagem
    checkpoints/<modelo>.pt  pesos do melhor modelo (state_dict)

Rodar um modelo de novo substitui as linhas dele nos CSVs.
"""
import csv
import os
import random
import sys

import numpy as np
import torch

from data import load_cifar10, make_loaders
from evaluate import evaluate, save_predictions
from models import count_parameters, mlp, model1, model2, model3, model4, model5, model6
from train import train_model

# ---------------------------------------------------------------------------
# Protocolo fixo (igual para todos os modelos)
# ---------------------------------------------------------------------------
SEED = 42
EPOCHS = 50
BATCH_SIZE = 128
LR = 1e-3
VAL_SIZE = 5000

DATA_DIR = "data"
RESULTS_DIR = "results"

# ---------------------------------------------------------------------------
# Modelos
# ---------------------------------------------------------------------------
MODELS = {
    "model1": model1,
    "model2": model2,
    "model3": model3,
    "model4": model4,
    "model5": model5,
    "model6": model6,
    "MLP": mlp,
}

RESULT_FIELDS = ["experiment", "params", "best_epoch", "val_loss", "val_acc",
                 "test_loss", "test_acc", "train_time_s", "device"]
HISTORY_FIELDS = ["experiment", "epoch", "train_loss", "train_acc", "val_loss", "val_acc"]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def set_seed(seed):
    """Fixa todas as fontes de aleatoriedade para o experimento ser reproduzível."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def upsert_csv(path, new_rows, fieldnames):
    """Grava new_rows no CSV, substituindo as linhas antigas dos mesmos modelos."""
    replaced = {row["experiment"] for row in new_rows}
    rows = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["experiment"] not in replaced]
    rows += new_rows
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Execução
# ---------------------------------------------------------------------------
def run_experiment(name, build, datasets, device):
    print(f"\n{'=' * 70}\nModelo {name}\n{'=' * 70}")

    # Mesma semente no início de cada modelo: o resultado de um modelo
    # não depende de quais modelos rodaram antes dele.
    set_seed(SEED)
    model = build().to(device)
    params = count_parameters(model)
    print(f"Parâmetros treináveis: {params:,}")

    train_loader, val_loader, test_loader = make_loaders(*datasets, BATCH_SIZE, SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    ckpt_path = os.path.join(RESULTS_DIR, "checkpoints", f"{name}.pt")
    history, best_epoch, train_time = train_model(
        model, train_loader, val_loader, optimizer, EPOCHS, device, ckpt_path, name)

    # Avalia no teste com o melhor checkpoint (não com o modelo da última época)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    test = evaluate(model, test_loader, device)
    save_predictions(os.path.join(RESULTS_DIR, "predictions", f"{name}.csv"),
                     test["y_true"], test["y_pred"], test["probs"])

    best = history[best_epoch - 1]
    result = {
        "experiment": name,
        "params": params,
        "best_epoch": best_epoch,
        "val_loss": round(best["val_loss"], 6),
        "val_acc": round(best["val_acc"], 6),
        "test_loss": round(test["loss"], 6),
        "test_acc": round(test["acc"], 6),
        "train_time_s": round(train_time, 1),
        "device": device.type,
    }
    history_rows = [{"experiment": name, **{k: (round(v, 6) if isinstance(v, float) else v)
                                            for k, v in h.items()}}
                    for h in history]

    upsert_csv(os.path.join(RESULTS_DIR, "results.csv"), [result], RESULT_FIELDS)
    upsert_csv(os.path.join(RESULTS_DIR, "history.csv"), history_rows, HISTORY_FIELDS)

    print(f"-> {name}: melhor época {best_epoch} | val acc {best['val_acc']:.4f} | "
          f"teste acc {test['acc']:.4f} | {train_time:.0f}s")


def main():
    requested = sys.argv[1:]
    unknown = [n for n in requested if n not in MODELS]
    if unknown:
        sys.exit(f"Modelos desconhecidos: {unknown}. Disponíveis: {list(MODELS)}")
    selected = requested or list(MODELS)

    for sub in ("checkpoints", "predictions"):
        os.makedirs(os.path.join(RESULTS_DIR, sub), exist_ok=True)

    device = get_device()
    print(f"Dispositivo: {device}")
    print(f"Modelos: {selected}")

    datasets = load_cifar10(DATA_DIR, VAL_SIZE, SEED)
    print(f"Treino: {len(datasets[0])} | Validação: {len(datasets[1])} | Teste: {len(datasets[2])}")

    for name in selected:
        run_experiment(name, MODELS[name], datasets, device)

    print(f"\nConcluído. Resultados em {os.path.abspath(RESULTS_DIR)}")


if __name__ == "__main__":
    main()
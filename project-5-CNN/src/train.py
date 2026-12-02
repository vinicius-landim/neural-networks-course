"""Loop de treino com checkpoint pelo melhor resultado na validação (sem early stopping)."""
import time

import torch
import torch.nn as nn


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Executa uma época. Com optimizer, treina; sem optimizer, só avalia.

    Retorna (perda média, acurácia).
    """
    training = optimizer is not None
    model.train(training)  # liga/desliga o Dropout

    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * y.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += y.size(0)

    return total_loss / n, correct / n


def train_model(model, train_loader, val_loader, optimizer, epochs, device, ckpt_path, name=""):
    """Treina por um número fixo de épocas.

    A cada época o modelo é avaliado na validação; se a acurácia de validação for
    a melhor até então, os pesos são salvos em ckpt_path. O treino não para antes
    do fim, e o histórico de todas as épocas é devolvido.

    Retorna (history, best_epoch, train_time_s).
    """
    criterion = nn.CrossEntropyLoss()
    history = []
    best_val_acc, best_epoch = -1.0, 0

    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })

        mark = ""
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), ckpt_path)
            mark = "  * melhor"

        print(f"[{name}] época {epoch:3d}/{epochs} | "
              f"treino: perda {train_loss:.4f} acc {train_acc:.4f} | "
              f"val: perda {val_loss:.4f} acc {val_acc:.4f}{mark}")

    train_time = time.perf_counter() - start
    return history, best_epoch, train_time

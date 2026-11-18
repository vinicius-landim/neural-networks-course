import json
from pathlib import Path
from scripts.dataset import get_dataloaders
from src.models import LSTMClassifier, GRUClassifier, count_parameters
from src.train import set_seed, get_device, train_model
from src.evaluate import evaluate_model
from src.plots import plot_learning_curves, plot_models_comparison, plot_confusion_matrix


def main() -> None:
    SEED = 42
    DATA_DIR = "data/UCI_HAR_Dataset"
    BATCH_SIZE = 64
    EPOCHS = 100
    LR = 1e-3

    set_seed(SEED)
    device = get_device()
    print(f"Dispositivo em uso: {device}")

    train_loader, val_loader, test_loader, activity_labels = get_dataloaders(
        data_dir=DATA_DIR,
        batch_size=BATCH_SIZE,
        val_size=0.2,
        seed=SEED,
    )

    # 3 Arquiteturas (Compacta, Baseline, Profunda) x 2 Células (LSTM, GRU)
    experiments = [
        # 1. Arquitetura Compacta (32 unidades, 1 camada)
        {
            "name": "LSTM_32_1L",
            "rnn_type": "LSTM",
            "hidden_size": 32,
            "num_layers": 1,
            "model_fn": lambda: LSTMClassifier(input_size=9, hidden_size=32, num_layers=1, num_classes=6),
        },
        {
            "name": "GRU_32_1L",
            "rnn_type": "GRU",
            "hidden_size": 32,
            "num_layers": 1,
            "model_fn": lambda: GRUClassifier(input_size=9, hidden_size=32, num_layers=1, num_classes=6),
        },
        # 2. Arquitetura Intermediária / Baseline (64 unidades, 1 camada)
        {
            "name": "LSTM_64_1L",
            "rnn_type": "LSTM",
            "hidden_size": 64,
            "num_layers": 1,
            "model_fn": lambda: LSTMClassifier(input_size=9, hidden_size=64, num_layers=1, num_classes=6),
        },
        {
            "name": "GRU_64_1L",
            "rnn_type": "GRU",
            "hidden_size": 64,
            "num_layers": 1,
            "model_fn": lambda: GRUClassifier(input_size=9, hidden_size=64, num_layers=1, num_classes=6),
        },
        # 3. Arquitetura Profunda (128 unidades, 2 camadas)
        {
            "name": "LSTM_64_2L",
            "rnn_type": "LSTM",
            "hidden_size": 64,
            "num_layers": 2,
            "model_fn": lambda: LSTMClassifier(input_size=9, hidden_size=64, num_layers=2, num_classes=6),
        },
        {
            "name": "GRU_64_2L",
            "rnn_type": "GRU",
            "hidden_size": 64,
            "num_layers": 2,
            "model_fn": lambda: GRUClassifier(input_size=9, hidden_size=64, num_layers=2, num_classes=6),
        },
    ]

    all_results = {}
    all_histories = {}
    lstm_histories = {}
    gru_histories = {}

    for exp in experiments:
        name = exp["name"]
        print(f"\n{'=' * 65}")
        print(f"Executando experimento: {name} (hidden={exp['hidden_size']}, layers={exp['num_layers']})")
        print(f"{'=' * 65}")

        set_seed(SEED)
        model = exp["model_fn"]()
        n_params = count_parameters(model)
        print(f"Parâmetros treináveis: {n_params:,}")

        history = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=EPOCHS,
            lr=LR,
            save_dir=f"outputs/checkpoints/{name}",
            device=device,
            verbose=True,
        )

        val_metrics = evaluate_model(model, val_loader, activity_labels, device)
        test_metrics = evaluate_model(model, test_loader, activity_labels, device)

        print(f"\n[{name}] Validação -> Loss: {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.4f} | F1: {val_metrics['f1_macro']:.4f}")
        print(f"[{name}] Teste     -> Loss: {test_metrics['loss']:.4f} | Acc: {test_metrics['accuracy']:.4f} | F1: {test_metrics['f1_macro']:.4f}")
        print("\nRelatório por classe (Teste):")
        print(test_metrics["classification_report"])

        plot_learning_curves(
            history=history,
            title=name,
            save_path=f"outputs/figures/{name}_curves.png",
        )
        plot_confusion_matrix(
            cm=test_metrics["confusion_matrix"],
            activity_labels=activity_labels,
            title=f"{name} — Matriz de Confusão (Teste)",
            save_path=f"outputs/figures/{name}_cm.png",
        )

        all_histories[name] = history
        if exp["rnn_type"] == "LSTM":
            lstm_histories[name] = history
        else:
            gru_histories[name] = history

        all_results[name] = {
            "rnn_type": exp["rnn_type"],
            "hidden_size": exp["hidden_size"],
            "num_layers": exp["num_layers"],
            "params": n_params,
            "lr": LR,
            "epochs": EPOCHS,
            "avg_epoch_time_s": sum(history["epoch_time"]) / len(history["epoch_time"]),
            "history": history,
            "val_metrics": {k: v for k, v in val_metrics.items() if k != "classification_report"},
            "test_metrics": {k: v for k, v in test_metrics.items() if k != "classification_report"},
        }

    # Gráficos comparativos de validação (Todos, apenas LSTM e apenas GRU)
    plot_models_comparison(
        histories=all_histories,
        save_path="outputs/figures/all_topologies_val_comparison.png",
    )
    plot_models_comparison(
        histories=lstm_histories,
        save_path="outputs/figures/lstm_topologies_val_comparison.png",
    )
    plot_models_comparison(
        histories=gru_histories,
        save_path="outputs/figures/gru_topologies_val_comparison.png",
    )

    # Salva os resultados em JSON
    results_path = Path("outputs/results/topology_results.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Imprime tabela consolidada no terminal
    print(f"\n{'=' * 85}")
    print("RESUMO DO AJUSTE DE TOPOLOGIA")
    print(f"{'=' * 85}")
    print(f"{'Modelo':<14} | {'Params':>9} | {'Tempo/Ep':>8} | {'Val Loss':>8} | {'Val Acc':>8} | {'Test Acc':>8} | {'Test F1':>8}")
    print("-" * 85)
    for name, res in all_results.items():
        print(
            f"{name:<14} | "
            f"{res['params']:>9,} | "
            f"{res['avg_epoch_time_s']:>7.2f}s | "
            f"{res['val_metrics']['loss']:>8.4f} | "
            f"{res['val_metrics']['accuracy']:>8.4f} | "
            f"{res['test_metrics']['accuracy']:>8.4f} | "
            f"{res['test_metrics']['f1_macro']:>8.4f}"
        )
    print(f"{'=' * 85}")
    print(f"Resultados salvos em: {results_path}")


if __name__ == "__main__":
    main()
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupShuffleSplit

SIGNALS: List[str] = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
]


def load_activity_labels(dataset_dir: Path) -> Dict[int, str]:
    """Lê activity_labels.txt e retorna mapeamento {0: 'WALKING', ...}."""
    labels_path = dataset_dir / "activity_labels.txt"
    labels: Dict[int, str] = {}
    with open(labels_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                idx_str, name = line.split()
                labels[int(idx_str) - 1] = name
    return labels


def _load_split(dataset_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carrega os 9 canais inerciais (N, 128, 9), os rótulos [0..5] e os IDs dos sujeitos."""
    signals_dir = dataset_dir / split / "Inertial Signals"
    channels = []

    for signal in SIGNALS:
        file_path = signals_dir / f"{signal}_{split}.txt"
        if not file_path.exists():
            raise FileNotFoundError(f"Arquivo de sinal não encontrado: {file_path}")
        channels.append(np.loadtxt(file_path, dtype=np.float32))

    # Empilha de 9 matrizes (N, 128) para tensor (N, 128, 9)
    X = np.stack(channels, axis=-1)

    # Mapeia rótulos originais [1..6] para [0..5]
    y_path = dataset_dir / split / f"y_{split}.txt"
    y = np.loadtxt(y_path, dtype=np.int64) - 1

    # IDs dos voluntários para split agrupado
    subj_path = dataset_dir / split / f"subject_{split}.txt"
    subjects = np.loadtxt(subj_path, dtype=np.int64)

    return X, y, subjects


def load_har_arrays(
    data_dir: str = "../data/UCI_HAR_Dataset",
    val_size: float = 0.2,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Carrega os arrays NumPy já separados em treino, validação (por sujeito) e teste."""
    dataset_path = Path(data_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Diretório do dataset não encontrado: {dataset_path.resolve()}")

    X_full_train, y_full_train, subjects_train = _load_split(dataset_path, "train")
    X_test, y_test, subjects_test = _load_split(dataset_path, "test")

    # Separação por voluntário para evitar vazamento devido à sobreposição de 50% das janelas
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    train_idx, val_idx = next(splitter.split(X_full_train, y_full_train, groups=subjects_train))

    return {
        "X_train": X_full_train[train_idx],
        "y_train": y_full_train[train_idx],
        "subjects_train": subjects_train[train_idx],
        "X_val": X_full_train[val_idx],
        "y_val": y_full_train[val_idx],
        "subjects_val": subjects_train[val_idx],
        "X_test": X_test,
        "y_test": y_test,
        "subjects_test": subjects_test,
    }


def get_dataloaders(
    data_dir: str = "../data/UCI_HAR_Dataset",
    batch_size: int = 64,
    val_size: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[int, str]]:
    """Cria os DataLoaders de treino, validação e teste para PyTorch."""
    dataset_path = Path(data_dir)
    activity_labels = load_activity_labels(dataset_path)
    arrays = load_har_arrays(data_dir=data_dir, val_size=val_size, seed=seed)

    train_ds = TensorDataset(
        torch.from_numpy(arrays["X_train"]),
        torch.from_numpy(arrays["y_train"]),
    )
    val_ds = TensorDataset(
        torch.from_numpy(arrays["X_val"]),
        torch.from_numpy(arrays["y_val"]),
    )
    test_ds = TensorDataset(
        torch.from_numpy(arrays["X_test"]),
        torch.from_numpy(arrays["y_test"]),
    )

    # Generator fixo garante reprodutibilidade no embaralhamento dos batches de treino
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader, activity_labels


if __name__ == "__main__":
    DATA_DIR = "../data/UCI_HAR_Dataset"
    arrays = load_har_arrays(data_dir=DATA_DIR, val_size=0.2, seed=42)
    labels = load_activity_labels(Path(DATA_DIR))

    print("=== Resumo do Pré-processamento UCI HAR ===")
    for split_name in ["train", "val", "test"]:
        X = arrays[f"X_{split_name}"]
        y = arrays[f"y_{split_name}"]
        subjs = np.unique(arrays[f"subjects_{split_name}"])
        counts = np.bincount(y, minlength=len(labels))
        dist_str = ", ".join(f"{labels[i]}: {counts[i]}" for i in range(len(labels)))

        print(f"\n[{split_name.upper()}]")
        print(f"  Shape X: {X.shape} ({X.dtype}) | min={X.min():.3f}, max={X.max():.3f}")
        print(f"  Shape y: {y.shape} ({y.dtype})")
        print(f"  Sujeitos ({len(subjs)}): {subjs.tolist()}")
        print(f"  Classes: {dist_str}")

    train_loader, val_loader, test_loader, _ = get_dataloaders(data_dir=DATA_DIR, batch_size=64, seed=42)
    xb, yb = next(iter(train_loader))
    print(f"\nBatch de treino -> X: {tuple(xb.shape)}, y: {tuple(yb.shape)}")
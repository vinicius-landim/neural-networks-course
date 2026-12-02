import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10

CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck")

#média e desvio padrão por canal (R, G, B) do conjunto de treino do CIFAR-10
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

EVAL_BATCH_SIZE = 1000


def _to_tensors(dataset):
    """Converte o dataset do torchvision em tensores normalizados.

    dataset.data tem formato (N, 32, 32, 3) com valores 0-255.
    Saída: x com formato (N, 3, 32, 32) normalizado por canal, y com os rótulos.
    """
    x = torch.from_numpy(dataset.data).permute(0, 3, 1, 2).float().div(255)
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    y = torch.tensor(dataset.targets, dtype=torch.long)
    return x, y


def load_cifar10(data_dir, val_size, seed):
    """Baixa (se necessário) o CIFAR-10 e devolve os conjuntos de treino, validação e teste.

    As 50k imagens de treino são divididas em treino (50k - val_size) e validação
    (val_size) com uma permutação fixa pela semente. O teste mantém a ordem
    original, então o índice de cada linha em predictions/<exp>.csv corresponde
    ao índice da imagem no conjunto de teste do CIFAR-10.
    """
    train_full = CIFAR10(data_dir, train=True, download=True)
    test = CIFAR10(data_dir, train=False, download=True)

    x_train, y_train = _to_tensors(train_full)
    x_test, y_test = _to_tensors(test)

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x_train), generator=generator)
    val_idx, train_idx = perm[:val_size], perm[val_size:]

    train_set = TensorDataset(x_train[train_idx], y_train[train_idx])
    val_set = TensorDataset(x_train[val_idx], y_train[val_idx])
    test_set = TensorDataset(x_test, y_test)
    return train_set, val_set, test_set


def make_loaders(train_set, val_set, test_set, batch_size, seed):
    """Cria os DataLoaders. Só o de treino é embaralhado (com semente fixa)."""
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=EVAL_BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=EVAL_BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader

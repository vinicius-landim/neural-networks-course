import torch.nn as nn

def model1():
    """T1: Conv(32) -> Pool -> Dense(128) -> 10  (rede rasa)."""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),   # (32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                              # (32, 16, 16)

        nn.Flatten(),                                 # 8192
        nn.Linear(32 * 16 * 16, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def model2():
    """T2: Conv(32) -> Pool -> Conv(64) -> Pool -> Dense(128) -> 10  (+ profundidade)."""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),   # (32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                              # (32, 16, 16)

        nn.Conv2d(32, 64, kernel_size=3, padding=1),  # (64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                              # (64, 8, 8)

        nn.Flatten(),                                 # 4096
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def model3():
    """T3: T2 com kernels 5x5  (campo receptivo maior)."""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=5, padding=2),   # (32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                              # (32, 16, 16)

        nn.Conv2d(32, 64, kernel_size=5, padding=2),  # (64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                              # (64, 8, 8)

        nn.Flatten(),                                 # 4096
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def model4():
    """T4: [Conv(32)x2 -> Pool] -> [Conv(64)x2 -> Pool] -> [Conv(128)x2 -> Pool] -> Dense(128) -> 10."""
    return nn.Sequential(
        # Bloco 1
        nn.Conv2d(3, 32, kernel_size=3, padding=1),     # (32, 32, 32)
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),    # (32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (32, 16, 16)

        # Bloco 2
        nn.Conv2d(32, 64, kernel_size=3, padding=1),    # (64, 16, 16)
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),    # (64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (64, 8, 8)

        # Bloco 3
        nn.Conv2d(64, 128, kernel_size=3, padding=1),   # (128, 8, 8)
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),  # (128, 8, 8)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (128, 4, 4)

        # Classificador
        nn.Flatten(),                                   # 2048
        nn.Linear(128 * 4 * 4, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def model5(p_conv=0.25, p_fc=0.5):
    """T5: T4 + Dropout (p_conv após cada pool, p_fc antes da camada de saída)."""
    return nn.Sequential(
        # Bloco 1
        nn.Conv2d(3, 32, kernel_size=3, padding=1),     # (32, 32, 32)
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),    # (32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (32, 16, 16)
        nn.Dropout(p_conv),

        # Bloco 2
        nn.Conv2d(32, 64, kernel_size=3, padding=1),    # (64, 16, 16)
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),    # (64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (64, 8, 8)
        nn.Dropout(p_conv),

        # Bloco 3
        nn.Conv2d(64, 128, kernel_size=3, padding=1),   # (128, 8, 8)
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),  # (128, 8, 8)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (128, 4, 4)
        nn.Dropout(p_conv),

        # Classificador
        nn.Flatten(),                                   # 2048
        nn.Linear(128 * 4 * 4, 128),
        nn.ReLU(),
        nn.Dropout(p_fc),
        nn.Linear(128, 10),
    )


def model6(p_conv=0.25):
    """T6: T5 com Global Average Pooling no lugar de Flatten + Dense(128).

    O Dropout antes da saída da T5 pertencia à camada densa removida, então
    aqui ficam só os Dropouts dos blocos convolucionais.
    """
    return nn.Sequential(
        # Bloco 1
        nn.Conv2d(3, 32, kernel_size=3, padding=1),     # (32, 32, 32)
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),    # (32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (32, 16, 16)
        nn.Dropout(p_conv),

        # Bloco 2
        nn.Conv2d(32, 64, kernel_size=3, padding=1),    # (64, 16, 16)
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),    # (64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (64, 8, 8)
        nn.Dropout(p_conv),

        # Bloco 3
        nn.Conv2d(64, 128, kernel_size=3, padding=1),   # (128, 8, 8)
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),  # (128, 8, 8)
        nn.ReLU(),
        nn.MaxPool2d(2),                                # (128, 4, 4)
        nn.Dropout(p_conv),

        # Classificador
        nn.AdaptiveAvgPool2d(1),                        # (128, 1, 1): média de cada mapa
        nn.Flatten(),                                   # 128
        nn.Linear(128, 10),
    )


def mlp():
    """MLP: 3072 -> 512 -> 256 -> 10 (a imagem é achatada em um vetor)."""
    return nn.Sequential(
        nn.Flatten(),                                   # 3 * 32 * 32 = 3072
        nn.Linear(3 * 32 * 32, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 10),
    )


def count_parameters(model):
    """Número de parâmetros treináveis."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

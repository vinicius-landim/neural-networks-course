import torch.nn as nn

def model1():
    """Conv(32) -> Pool -> Dense(128) -> 10"""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1), #(32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                            #(32, 16, 16)

        nn.Flatten(),                               #8192
        nn.Linear(32 * 16 * 16, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def model2():
    """Conv(32) -> Pool -> Conv(64) -> Pool -> Dense(128) -> 10"""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),   #(32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                              #(32, 16, 16)

        nn.Conv2d(32, 64, kernel_size=3, padding=1),  #(64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                              #(64, 8, 8)

        nn.Flatten(),                                 #4096
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def model3():
    """Conv(32) -> Pool -> Conv(64) -> Pool -> Dense(128) -> 10 (kernel = 5)"""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=5, padding=2),   #(32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                              #(32, 16, 16)

        nn.Conv2d(32, 64, kernel_size=5, padding=2),  #(64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                              #(64, 8, 8)

        nn.Flatten(),                                 #4096
        nn.Linear(64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def model4():
    """[Conv(32)x2 -> Pool] -> [Conv(64)x2 -> Pool] -> [Conv(128)x2 -> Pool] -> Dense(128) -> 10"""
    return nn.Sequential(

        nn.Conv2d(3, 32, kernel_size=3, padding=1),     #(32, 32, 32)
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),    #(32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(32, 16, 16)

        nn.Conv2d(32, 64, kernel_size=3, padding=1),    #(64, 16, 16)
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),    #(64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(64, 8, 8)
        
        nn.Conv2d(64, 128, kernel_size=3, padding=1),   #(128, 8, 8)
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),  #(128, 8, 8)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(128, 4, 4)

        nn.Flatten(),                                   #2048
        nn.Linear(128 * 4 * 4, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )


def model5(p_conv=0.25, p_fc=0.5):
    """[Conv(32)x2 -> Pool-> Dropout] -> [Conv(64)x2 -> Pool -> Dropout] -> [Conv(128)x2 -> Pool -> Dropout] -> Dense(128) -> Dropout -> 10"""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),     #(32, 32, 32)
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),    #(32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(32, 16, 16)
        nn.Dropout(p_conv),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),    #(64, 16, 16)
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),    #(64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(64, 8, 8)
        nn.Dropout(p_conv),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),   #(128, 8, 8)
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),  #(128, 8, 8)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(128, 4, 4)
        nn.Dropout(p_conv),

        nn.Flatten(),                                   #2048
        nn.Linear(128 * 4 * 4, 128),
        nn.ReLU(),
        nn.Dropout(p_fc),
        nn.Linear(128, 10),
    )


def model6(p_conv=0.25):
    """[Conv(32)x2 -> Pool -> Dropout] -> [Conv(64)x2 -> Pool -> Dropout] -> [Conv(128)x2 -> Pool -> Dropout] -> GAP -> 10"""
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),     #(32, 32, 32)
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),    #(32, 32, 32)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(32, 16, 16)
        nn.Dropout(p_conv),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),    #(64, 16, 16)
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),    #(64, 16, 16)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(64, 8, 8)
        nn.Dropout(p_conv),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),   #(128, 8, 8)
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),  #(128, 8, 8)
        nn.ReLU(),
        nn.MaxPool2d(2),                                #(128, 4, 4)
        nn.Dropout(p_conv),

        nn.AdaptiveAvgPool2d(1),                        #(128, 1, 1) -> média de cada mapa
        nn.Flatten(),                                   #128
        nn.Linear(128, 10),
    )


def mlp():
    """MLP: 3072 -> 512 -> 256 -> 10"""
    return nn.Sequential(
        nn.Flatten(),                                   #3 * 32 * 32 = 3072
        nn.Linear(3 * 32 * 32, 512),
        nn.ReLU(),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Linear(256, 10),
    )


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

import torch
import torch.nn as nn
import torch.optim as optim

def build_optimizer(network, optimizer, learning_rate):
    
    if optimizer == "sgd":
        optimizer = optim.SGD(network.parameters(),
                              lr=learning_rate, momentum=0.9, weight_decay=0.005)
    elif optimizer == "Adam":
        optimizer = optim.Adam(network.parameters(),
                               lr=learning_rate, weight_decay=0.005)
    elif optimizer == "AdamW":
        optimizer = optim.AdamW(network.parameters(),
                               lr=learning_rate, weight_decay=0.005)
    elif optimizer == "RMSprop":
        optimizer = optim.RMSprop(network.parameters(),
                                  lr=learning_rate, weight_decay=0.005)

    return optimizer


def build_criterion(loss):
    
    if loss == "MSELoss":
        criterion = nn.MSELoss()
        
    elif loss == "HuberLoss":
        criterion = nn.HuberLoss()

    return criterion
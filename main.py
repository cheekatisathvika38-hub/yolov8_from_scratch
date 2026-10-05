
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import YOLOv8
from training import fit


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=5e-4,
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=200,
)

fit(
    model,
    decoder,
    criterion,
    optimizer,
    scheduler,
    train_loader,
    val_loader,
    device,
    epochs=200,
)
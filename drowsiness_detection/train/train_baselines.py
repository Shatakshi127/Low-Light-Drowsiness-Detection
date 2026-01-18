import torch
from torch.cuda.amp import autocast, GradScaler


def train_epoch(model, loader, optimizer, device):
    model.train()
    criterion = torch.nn.CrossEntropyLoss()
    scaler = GradScaler()
    total_loss = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()

        with autocast():
            preds = model(x)
            loss = criterion(preds, y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)

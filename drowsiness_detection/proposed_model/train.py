import torch
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler
from .losses import CombinedLoss


def train_model(
    model,
    train_loader,
    val_loader,
    class_weights,
    device
):
    optimizer = AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=1e-4
    )

    criterion = CombinedLoss(class_weights)
    scaler = GradScaler()

    best_val = 0
    patience = 7
    trigger = 0

    for epoch in range(35):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            with autocast():
                out = model(x)
                loss = criterion(out, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        val_acc = evaluate(model, val_loader, device)

        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), "best_proposed.pth")
            trigger = 0
        else:
            trigger += 1

        if trigger >= patience:
            break

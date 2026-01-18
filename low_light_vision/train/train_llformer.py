import torch
from torch.cuda.amp import autocast, GradScaler

from fine_tuned_llformer.losses.combined_loss import CombinedLoss


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    epoch,
    use_amp=True
):
    model.train()
    loss_fn = CombinedLoss()
    scaler = GradScaler(enabled=use_amp)

    running_loss = 0.0

    for step, (low_light, gt) in enumerate(dataloader):
        low_light = low_light.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            output = model(low_light)
            loss = loss_fn(output, gt)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

        if step % 20 == 0:
            print(
                f"[Epoch {epoch}] "
                f"Step {step}/{len(dataloader)} "
                f"Loss: {loss.item():.4f}"
            )

    epoch_loss = running_loss / len(dataloader)
    return epoch_loss


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    scheduler,
    device,
    num_epochs,
    save_path
):
    best_val_loss = float("inf")

    for epoch in range(1, num_epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            device=device,
            epoch=epoch
        )

        val_loss = validate(
            model=model,
            dataloader=val_loader,
            device=device
        )

        if scheduler is not None:
            if hasattr(scheduler, "step") and "ReduceLROnPlateau" in str(type(scheduler)):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss
                },
                save_path
            )
            print(f"✔ Best model saved at epoch {epoch}")

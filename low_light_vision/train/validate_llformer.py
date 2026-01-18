import torch
import torch.nn.functional as F
from fine_tuned_llformer.losses.ssim_loss import ssim


@torch.no_grad()
def compute_psnr(pred, target):
    mse = F.mse_loss(pred, target)
    if mse == 0:
        return 100
    return 20 * torch.log10(1.0 / torch.sqrt(mse))


@torch.no_grad()
def validate(
    model,
    dataloader,
    device
):
    model.eval()

    total_loss = 0.0
    total_ssim = 0.0
    total_psnr = 0.0
    count = 0

    loss_fn = torch.nn.MSELoss()

    for low_light, gt in dataloader:
        low_light = low_light.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)

        output = model(low_light)

        loss = loss_fn(output, gt)
        total_loss += loss.item()

        total_ssim += ssim(output, gt).item()
        total_psnr += compute_psnr(output, gt).item()
        count += 1

    avg_loss = total_loss / count
    avg_ssim = total_ssim / count
    avg_psnr = total_psnr / count

    print(
        f"Validation → "
        f"Loss: {avg_loss:.4f}, "
        f"SSIM: {avg_ssim:.4f}, "
        f"PSNR: {avg_psnr:.2f} dB"
    )

    return avg_loss

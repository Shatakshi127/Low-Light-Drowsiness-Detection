import torch


@torch.no_grad()
def enhance_image(model, image):
    model.eval()
    image = image.unsqueeze(0)
    return model(image).squeeze(0)

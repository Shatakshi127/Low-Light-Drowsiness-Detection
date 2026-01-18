import torch


def infer(model, image):
    model.eval()
    with torch.no_grad():
        logits = model(image)
        return torch.softmax(logits, dim=1)

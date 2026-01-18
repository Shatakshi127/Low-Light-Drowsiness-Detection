import torch


def insertion_metric(model, image, saliency, steps=50):
    flat = saliency.flatten()
    indices = torch.argsort(flat, descending=True)

    baseline = torch.zeros_like(image)
    scores = []

    for i in range(steps):
        k = int((i + 1) / steps * len(indices))
        temp = baseline.clone().flatten()
        temp[indices[:k]] = image.flatten()[indices[:k]]
        temp = temp.view_as(image)

        score = model(temp).max().item()
        scores.append(score)

    return sum(scores) / steps

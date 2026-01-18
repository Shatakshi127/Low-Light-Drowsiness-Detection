import torch


def deletion_metric(model, image, saliency, steps=50):
    flat = saliency.flatten()
    indices = torch.argsort(flat, descending=True)

    temp = image.clone().flatten()
    scores = []

    for i in range(steps):
        k = int((i + 1) / steps * len(indices))
        temp[indices[:k]] = 0
        score = model(temp.view_as(image)).max().item()
        scores.append(score)

    return sum(scores) / steps

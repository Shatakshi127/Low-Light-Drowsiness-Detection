import torch


class LRP:
    def __init__(self, model, epsilon=1e-6):
        self.model = model.eval()
        self.epsilon = epsilon

    def generate(self, image, class_idx=None):
        image.requires_grad = True
        output = self.model(image)

        if class_idx is None:
            class_idx = output.argmax(dim=1)

        relevance = torch.zeros_like(output)
        relevance[:, class_idx] = output[:, class_idx]

        output.backward(gradient=relevance)
        return image.grad.abs().sum(dim=1)

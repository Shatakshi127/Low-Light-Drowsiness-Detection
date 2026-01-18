import torch


class IntegratedGradients:
    def __init__(self, model, steps=50):
        self.model = model.eval()
        self.steps = steps

    def generate(self, image, baseline=None, class_idx=None):
        if baseline is None:
            baseline = torch.zeros_like(image)

        scaled_inputs = [
            baseline + (float(i) / self.steps) * (image - baseline)
            for i in range(self.steps + 1)
        ]

        grads = []
        for inp in scaled_inputs:
            inp.requires_grad = True
            output = self.model(inp)

            if class_idx is None:
                class_idx = output.argmax(dim=1)

            self.model.zero_grad()
            output[:, class_idx].backward()
            grads.append(inp.grad.detach())

        avg_grads = torch.mean(torch.stack(grads), dim=0)
        integrated_gradients = (image - baseline) * avg_grads

        return integrated_gradients.abs().sum(dim=1)

import cv2
import numpy as np
import matplotlib.pyplot as plt


def show_image(img, title=None):
    plt.figure(figsize=(5, 5))
    plt.imshow(img)
    if title:
        plt.title(title)
    plt.axis("off")
    plt.show()


def plot_training_curve(train_values, val_values, metric_name="Loss"):
    plt.figure()
    plt.plot(train_values, label=f"Train {metric_name}")
    plt.plot(val_values, label=f"Val {metric_name}")
    plt.xlabel("Epoch")
    plt.ylabel(metric_name)
    plt.legend()
    plt.grid(True)
    plt.show()


def overlay_heatmap(image, heatmap, alpha=0.4):
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    return overlay

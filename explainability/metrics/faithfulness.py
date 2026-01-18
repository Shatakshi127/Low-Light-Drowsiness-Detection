from .insertion import insertion_metric
from .deletion import deletion_metric


def faithfulness_score(model, image, saliency):
    insertion = insertion_metric(model, image, saliency)
    deletion = deletion_metric(model, image, saliency)

    return {
        "insertion": insertion,
        "deletion": deletion,
        "faithfulness_gap": insertion - deletion
    }

import timm


class ViTBaseline:
    def __new__(cls, num_classes=3):
        return timm.create_model(
            "vit_base_patch16_224",
            pretrained=True,
            num_classes=num_classes
        )

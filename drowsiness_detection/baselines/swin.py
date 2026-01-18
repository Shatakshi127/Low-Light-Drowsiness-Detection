import timm


class SwinBaseline(timm.models.swin_transformer.SwinTransformer):
    def __init__(self, num_classes=3):
        super().__init__(
            img_size=224,
            patch_size=4,
            in_chans=3,
            num_classes=num_classes,
            embed_dim=96,
            depths=(2, 2, 6, 2),
            num_heads=(3, 6, 12, 24),
            window_size=7
        )

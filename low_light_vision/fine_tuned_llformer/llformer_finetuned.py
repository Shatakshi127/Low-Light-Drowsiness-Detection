import torch.nn as nn
from .blocks.prelim_conv import PreliminaryConv
from .blocks.axis_attention import AxisAttention
from .blocks.cafb_dynamic import DynamicCAFB
from .blocks.refinement_decoder import RefinementDecoder


class LLFormerFineTuned(nn.Module):
    def __init__(self, base_llformer):
        super().__init__()

        self.pre_conv = PreliminaryConv()
        self.encoder = base_llformer.encoder
        self.decoder = base_llformer.decoder

        self.axis_attn = AxisAttention(dim=base_llformer.dim, heads=12)
        self.cafb = DynamicCAFB(base_llformer.dim)
        self.refinement = RefinementDecoder(base_llformer.dim)

    def forward(self, x):
        x = self.pre_conv(x)
        enc = self.encoder(x)
        enc = self.axis_attn(enc)
        dec = self.decoder(enc)
        fused = self.cafb(dec, x)
        return self.refinement(fused)

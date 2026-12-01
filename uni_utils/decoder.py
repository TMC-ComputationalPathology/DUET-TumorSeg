import torch
import torch.nn as nn

from resnet_utils.model import DecoderBlock


# =============================================================================
# Same decoder as the ResNet arm (resnet_utils/model.py, _ResNetUNetBase):
# identical DecoderBlock stack, decoder_channels and 1x1 head. Only the skip
# widths differ, because they come from the encoder.
#
# Input pyramid from UNIAdapterEncoder (original ViT-Adapter scales):
#   f1 1/4, f2 1/8, f3 1/16, f4 1/32 (all embed_dim channels) + raw image 1/1.
# There is no 1/2 feature, so that block has skip_channels=0 (as in the Swin arm).
# =============================================================================


class ResNetStyleDecoder(nn.Module):

    def __init__(self, num_classes, embed_dim=1024, decoder_channels=(256, 128, 64, 32, 16),
                 use_batchnorm=True, dropout_p=0.0, in_channels=3):
        super().__init__()
        skip_ch = [embed_dim, embed_dim, embed_dim, 0, in_channels]   # 1/16, 1/8, 1/4, 1/2, 1/1
        in_ch = [embed_dim, *decoder_channels[:-1]]

        self.decoder = nn.ModuleList([
            DecoderBlock(i, s, o, use_batchnorm, dropout_p=dropout_p)
            for i, s, o in zip(in_ch, skip_ch, decoder_channels)
        ])
        self.head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

    def forward(self, x, features):
        f1, f2, f3, f4 = features
        y = f4                                               # 1/32
        for block, skip in zip(self.decoder, [f3, f2, f1, None, x]):
            y = block(y, skip)                               # 1/16, 1/8, 1/4, 1/2, 1/1
        return self.head(y)


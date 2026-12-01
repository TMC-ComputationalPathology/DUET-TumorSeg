import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


def conv_norm_relu(in_ch, out_ch, use_batchnorm=True):
    """Conv -> [BN] -> ReLU. Bias is redundant when BN follows, so drop it."""
    layers = [nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1,
                        bias=not use_batchnorm)]
    if use_batchnorm:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    return layers


def init_weights(module):
    """He init for conv layers, standard init for BN."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)



class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_batchnorm=True, 
                 dropout_p=0.0):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels,
                                           kernel_size=2, stride=2)
        self.conv_block = nn.Sequential(
            *conv_norm_relu(out_channels + skip_channels, out_channels, use_batchnorm),
            *conv_norm_relu(out_channels, out_channels, use_batchnorm),
        )
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x, skip=None):
        x = self.upsample(x)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:      # safety net, shouldn't fire
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
        return self.dropout(self.conv_block(x))


class DropoutWrapper(nn.Module):
    def __init__(self, module, dropout_p=0.0):
        super().__init__()
        self.module = module
        self.dropout = nn.Dropout2d(p=dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x):
        return self.dropout(self.module(x))


class _ResNetUNetBase(nn.Module):
    """
    Shared UNet logic. Subclasses only supply a backbone + its channel widths.

    Skips (fine -> coarse), 5 of them:
        s0 = input           stride 1
        s1 = conv1+bn1+relu  stride 2
        s2 = maxpool+layer1  stride 4
        s3 = layer2          stride 8
        s4 = layer3          stride 16
        b  = layer4          stride 32   (bottleneck)
    """

    def __init__(self, backbone, encoder_channels, num_classes,
                 in_channels=3, decoder_channels=(256, 128, 64, 32, 16),
                 use_batchnorm=True, pretrained="imagenet", dropout_p=0, 
                 dropout_placement="none"):
        super().__init__()
        self.num_classes = num_classes
        self.dropout_placement = dropout_placement

        enc_p = dropout_p if dropout_placement in ("encoder", "full") else 0.0
        dec_p = dropout_p if dropout_placement in ("decoder", "full") else 0.0

        # --- Encoder: note maxpool goes WITH layer1, not with conv1 ---
        self.stem   = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)
        self.stage1 = DropoutWrapper(nn.Sequential(backbone.maxpool, backbone.layer1), enc_p)
        self.stage2 = DropoutWrapper(backbone.layer2, enc_p)
        self.stage3 = DropoutWrapper(backbone.layer3, enc_p)
        self.stage4 = DropoutWrapper(backbone.layer4, enc_p)

        # encoder_channels = (s1, s2, s3, s4, bottleneck), fine -> coarse
        skip_ch = [in_channels, *encoder_channels[:-1]]   # s0..s4
        skip_ch = skip_ch[::-1]                           # coarse -> fine
        in_ch   = [encoder_channels[-1], *decoder_channels[:-1]]

        self.decoder = nn.ModuleList([
            DecoderBlock(i, s, o, use_batchnorm, dropout_p=dec_p)
            for i, s, o in zip(in_ch, skip_ch, decoder_channels)
        ])

        self.head = nn.Conv2d(decoder_channels[-1], num_classes, kernel_size=1)

        if pretrained == "none":
            for m in (self.stem, self.stage1, self.stage2,
                      self.stage3, self.stage4):
                init_weights(m)
            # zero-init the last BN in each residual block -> each block
            # starts as identity, which stabilises early training
            for m in self.modules():
                if isinstance(m, tvm.resnet.BasicBlock):
                    nn.init.zeros_(m.bn2.weight)
                elif isinstance(m, tvm.resnet.Bottleneck):
                    nn.init.zeros_(m.bn3.weight)

            init_weights(self.decoder)
            init_weights(self.head)
            nn.init.zeros_(self.head.bias)


    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            raise ValueError(f"Input H,W must be divisible by 32, got {h}x{w}")

        s0 = x
        s1 = self.stem(s0)
        s2 = self.stage1(s1)
        s3 = self.stage2(s2)
        s4 = self.stage3(s3)
        y  = self.stage4(s4)

        for block, skip in zip(self.decoder, [s4, s3, s2, s1, s0]):
            y = block(y, skip)

        y = self.head(y)
        return y

    def encode(self, x):
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            raise ValueError(f"Input H,W must be divisible by 32, got {h}x{w}")

        s0 = x
        s1 = self.stem(s0)
        s2 = self.stage1(s1)
        s3 = self.stage2(s2)
        s4 = self.stage3(s3)
        y  = self.stage4(s4)
        return [s0, s1, s2, s3, s4, y]

    def decode(self, feats):
        s0, s1, s2, s3, s4, y = feats
        for block, skip in zip(self.decoder, [s4, s3, s2, s1, s0]):
            y = block(y, skip)

        y = self.head(y)
        return y

    # --- helpers for fine-tuning ---
    def encoder_parameters(self):
        for m in (self.stem, self.stage1, self.stage2, self.stage3, self.stage4):
            yield from m.parameters()

    def decoder_parameters(self):
        yield from self.decoder.parameters()
        yield from self.head.parameters()

    def eval_mc(self):
        """Eval mode for MC dropout inference: BatchNorm uses running stats
        (as in normal eval), but Dropout2d layers stay in train mode so they
        keep sampling instead of becoming identity."""
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout2d):
                m.train()
        return self

    # def set_encoder_trainable(self, flag: bool):
    #     for p in self.encoder_parameters():
    #         p.requires_grad = flag


class ResNet34UNet(_ResNetUNetBase):
    def __init__(self, num_classes, pretrained="imagenet", use_batchnorm=True, dropout_p=0, 
                 dropout_placement="none"):
        if pretrained == "imagenet":
            print("Adding imagenet weights")
            weights = tvm.ResNet34_Weights.IMAGENET1K_V1
        elif pretrained == "none":
            print("Adding he weights")
            weights = None
        super().__init__(
            backbone=tvm.resnet34(weights=weights),
            encoder_channels=(64, 64, 128, 256, 512),
            num_classes=num_classes,
            use_batchnorm=use_batchnorm,
            pretrained=pretrained,
            dropout_p = dropout_p,
            dropout_placement = dropout_placement,
        )


class ResNet50UNet(_ResNetUNetBase):
    def __init__(self, num_classes, pretrained="imagenet", use_batchnorm=True, dropout_p=0, 
                 dropout_placement="none"):
        if pretrained == "imagenet":
            print("Adding imagenet weights")
            weights = tvm.ResNet50_Weights.IMAGENET1K_V2
        elif pretrained == "none":
            print("Adding he weights")
            weights = None
        # V2 = 80.858% top-1, clearly better than V1's 76.130%
        super().__init__(
            backbone=tvm.resnet50(weights=weights),
            encoder_channels=(64, 256, 512, 1024, 2048),
            num_classes=num_classes,
            use_batchnorm=use_batchnorm,
            pretrained=pretrained,
            dropout_p = dropout_p,
            dropout_placement = dropout_placement,
        )
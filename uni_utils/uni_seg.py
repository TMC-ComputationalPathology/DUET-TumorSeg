"""UNIAdapterEncoder + a segmentation decoder, as one module.

forward(x) -> (N, num_classes, H, W) logits, same signature as ResNet34UNet,
so the training loop and predict_slide work unchanged across every arm.
"""

import torch
import torch.nn as nn
from timm.layers import SwiGLUPacked

from uni_utils.uni_adapter import UNIAdapterEncoder
from uni_utils.decoder import ResNetStyleDecoder


# UNI is a ViT-L/16. init_values must be non-None or the ls1/ls2 LayerScale
# weights in the checkpoint have nowhere to load. dynamic_img_size must be
# True or forward() cannot unpack patch_embed's output as NHWC.
UNI_VIT_L = dict(
    patch_size=16,
    embed_dim=1024,
    depth=24,
    num_heads=16,
    mlp_ratio=4.0,
    qkv_bias=True,
    init_values=1e-5,
    dynamic_img_size=True,
)

# UNI2-h (MahmoodLab model card). Patch 14: the encoder resizes the ViT's input
# so its grid stays at 1/16. no_embed_class: pos_embed has 256 patch slots only.
UNI2_H = dict(
    patch_size=14,
    embed_dim=1536,
    depth=24,
    num_heads=24,
    mlp_ratio=2.66667 * 2,
    init_values=1e-5,
    mlp_layer=SwiGLUPacked,
    act_layer=nn.SiLU,
    reg_tokens=8,
    no_embed_class=True,
    dynamic_img_size=True,
)
# DINOv2 ViT-L/14 (timm vit_large_patch14_dinov2.lvd142m). Same ViT-L block as
# UNI (1024-d, 24 blocks, LayerScale) but patch 14: the encoder resizes its input
# so the grid stays 16x16, as for UNI2-h. The checkpoint stores pos_embed at the
# 518 grid (37x37); img_size=518 makes the parameter that shape so it loads, and
# resample_abs_pos_embed interpolates it to the working grid on every forward.
DINOV2_VIT_L = dict(
    patch_size=14,
    embed_dim=1024,
    depth=24,
    num_heads=16,
    mlp_ratio=4.0,
    qkv_bias=True,
    init_values=1e-5,
    dynamic_img_size=True,
    img_size=518,
)

VIT_CONFIGS = {"uni": UNI_VIT_L, "uni2": UNI2_H, "dinov2": DINOV2_VIT_L}

# Encoder parameter names belonging to the adapter, not to pretrained UNI.

ADAPTER_PREFIXES = ("spm", "interactions", "level_embed", "up",
                    "norm1", "norm2", "norm3", "norm4")


class UNIAdapterSegmentation(nn.Module):

    def __init__(
        self,
        num_classes,
        backbone="uni",
        decoder="resnet",
        img_size=224,
        interaction_indexes=None,
        conv_inplane=64,
        n_points=4,
        deform_num_heads=16,
        deform_ratio=1.0,
        with_cffn=True,
        cffn_ratio=0.25,
        add_vit_feature=True,
        use_extra_extractor=True,
        with_cp=False,
        drop_path_rate=0.0,
        adapter_drop_path_rate=0.4,
        decoder_drop_rate=0.0,
        decoder_channels=(256, 128, 64, 32, 16),
    ):
        super().__init__()
        if interaction_indexes is None:
            interaction_indexes = [[0, 5], [6, 11], [12, 17], [18, 23]]

        if backbone not in VIT_CONFIGS:
            raise ValueError(f"backbone must be one of {list(VIT_CONFIGS)}, got {backbone!r}")
        vit_cfg = VIT_CONFIGS[backbone]
        self.embed_dim = vit_cfg["embed_dim"]

        self.encoder = UNIAdapterEncoder(
            img_size=vit_cfg.get("img_size", img_size),
            num_classes=0,                    # head -> nn.Identity
            extract_layers=[i[-1] for i in interaction_indexes],
            interaction_indexes=interaction_indexes,
            conv_inplane=conv_inplane,
            n_points=n_points,
            deform_num_heads=deform_num_heads,
            deform_ratio=deform_ratio,
            with_cffn=with_cffn,
            cffn_ratio=cffn_ratio,
            add_vit_feature=add_vit_feature,
            use_extra_extractor=use_extra_extractor,
            with_cp=with_cp,
            drop_path_rate=drop_path_rate,
            adapter_drop_path_rate=adapter_drop_path_rate,
            **{k: v for k, v in vit_cfg.items() if k != "img_size"},
        )

        if decoder == "resnet":
            self.decoder = ResNetStyleDecoder(num_classes, self.embed_dim,
                                              decoder_channels=decoder_channels,
                                              dropout_p=decoder_drop_rate)
        else:
            raise ValueError(f"decoder must be 'resnet', got {decoder!r}")

    def forward(self, x):
        _cls, features = self.encoder(x)
        return self.decoder(x, features)

    def encode(self, x):
        _cls, features = self.encoder(x)
        return x, features

    def decode(self, feats):
        x, features = feats
        return self.decoder(x, features)

    def load_uni_weights(self, path, strict_check=True):
        """Load UNI into the ViT half. Missing keys should be adapter/head only."""
        sd = torch.load(path, map_location="cpu")
        if "state_dict" in sd:
            sd = sd["state_dict"]
        msg = self.encoder.load_state_dict(sd, strict=False)

        bad = [k for k in msg.missing_keys
               if not k.startswith(ADAPTER_PREFIXES) and not k.startswith("head")]

        print(f"[UNI] missing: {len(msg.missing_keys)}  unexpected: {len(msg.unexpected_keys)}")
        if bad:
            print(f"[UNI] ViT keys that did NOT load ({len(bad)}): {bad[:20]}")
            if strict_check:
                raise RuntimeError(
                    "UNI weights did not match the ViT. The encoder would be "
                    "running on random weights. Pass strict_check=False to override.")
        else:
            print("[UNI] OK, every missing key is adapter or head.")
        if msg.unexpected_keys:
            print(f"[UNI] unexpected: {msg.unexpected_keys[:20]}")
        return msg

    def freeze_encoder(self):
        """Freeze pretrained UNI. Adapter and decoder stay trainable."""
        for name, p in self.encoder.named_parameters():
            p.requires_grad = name.startswith(ADAPTER_PREFIXES)

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True

    def vit_parameters(self):
        for name, p in self.encoder.named_parameters():
            if not name.startswith(ADAPTER_PREFIXES):
                yield p

    def adapter_parameters(self):
        for name, p in self.encoder.named_parameters():
            if name.startswith(ADAPTER_PREFIXES):
                yield p

    def decoder_parameters(self):
        yield from self.decoder.parameters()

    def eval_mc(self):
        """Eval mode for MC dropout inference: BatchNorm uses running stats
        (as in normal eval), but Dropout2d layers stay in train mode so they
        keep sampling instead of becoming identity. Same as _ResNetUNetBase."""
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout2d):
                m.train()
        return self

    def trainable_state_dict(self):
        """state_dict without the frozen UNI weights.

        Keeps buffers (the adapter's and decoder's BatchNorm running stats
        are not parameters, so filtering on requires_grad alone would drop
        them and the model would evaluate wrongly on reload).
        """
        out = {}
        for k, v in self.state_dict().items():
            if k.startswith("encoder."):
                rest = k[len("encoder."):]
                if not rest.startswith(ADAPTER_PREFIXES):
                    continue          # frozen UNI, reloaded from the .bin
            out[k] = v
        return out

    def load_trainable_state_dict(self, path, map_location="cpu", verbose=True):
        """Load a checkpoint saved by trainable_state_dict().

        Call load_uni_weights() FIRST, or the ViT half stays random.
        """
        sd = torch.load(path, map_location=map_location)
        msg = self.load_state_dict(sd, strict=False)
        bad = [k for k in msg.missing_keys
               if not (k.startswith("encoder.") and
                       not k[len("encoder."):].startswith(ADAPTER_PREFIXES))]
        if verbose:
            print(f"[ckpt] missing: {len(msg.missing_keys)} (frozen UNI keys expected)")
            if bad:
                print(f"[ckpt] UNEXPECTED missing: {bad[:20]}")
            if msg.unexpected_keys:
                print(f"[ckpt] unexpected: {msg.unexpected_keys[:20]}")
        return msg

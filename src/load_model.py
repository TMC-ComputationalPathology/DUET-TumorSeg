import torch

from resnet_utils.model import ResNet34UNet, ResNet50UNet


def load_model(config, weight_path, device):
    """Build one model from its experiment config and load its weights.
    Same construction and loading as the original eval script."""
    num_classes = config["num_classes"]
    model_name = config["model_name"]

    if model_name == "resnet34_unet":
        model = ResNet34UNet(num_classes=num_classes, pretrained="none", dropout_p=config.get("dropout_p", 0),
                             dropout_placement=config.get("dropout", "none"))
    elif model_name == "resnet50_unet":
        model = ResNet50UNet(num_classes=num_classes, pretrained="none",  dropout_p=config.get("dropout_p", 0),
                             dropout_placement=config.get("dropout", "none"))
    elif model_name == "uni_adapter":
        try:
            from uni_utils.uni_seg import UNIAdapterSegmentation
        except ImportError as e:
            raise SystemExit(
                "uni2h-seg / vitl-seg are not available in this build (deformable-attention op missing). "
                "Rebuild with --build-arg BUILD_UNI2=1. Original error: " + str(e))
        model = UNIAdapterSegmentation(
            num_classes=num_classes,
            backbone=config.get("backbone", "uni"),
            decoder=config["decoder"],
            img_size=config.get("img_size", 224),
            interaction_indexes=config.get("interaction_indexes", None),
            conv_inplane=config.get("conv_inplane", 64),
            n_points=config.get("n_points", 4),
            deform_num_heads=config.get("deform_num_heads", 16),
            deform_ratio=config.get("deform_ratio", 1.0),
            with_cffn=config.get("with_cffn", True),
            cffn_ratio=config.get("cffn_ratio", 0.25),
            add_vit_feature=config.get("add_vit_feature", True),
            use_extra_extractor=config.get("use_extra_extractor", True),
            with_cp=config.get("with_cp", False),
            drop_path_rate=config.get("drop_path_rate", 0.0),
            adapter_drop_path_rate=config.get("adapter_drop_path_rate", 0.4),
            decoder_drop_rate=config.get("decoder_drop_rate", 0.0),
            decoder_channels=tuple(config.get("decoder_channels", (256, 128, 64, 32, 16))),
        )
        model.load_uni_weights(config["uni_weights"],
                               strict_check=config.get("strict_weight_check", True))
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    if model_name == "uni_adapter":
        model.load_trainable_state_dict(weight_path, map_location=device)
    else:
        sd = torch.load(weight_path, map_location=device)
        remapped = {}
        for k, v in sd.items():
            parts = k.split(".")
            if parts[0] in ("stage1", "stage2", "stage3", "stage4") and parts[1] != "module":
                parts.insert(1, "module")
            remapped[".".join(parts)] = v
        model.load_state_dict(remapped)

    return model

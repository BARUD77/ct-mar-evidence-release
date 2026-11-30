"""Build + load the Swin-UNet v2 family for evaluation, exactly as trainer_wandb_unclipped.build_model does.

Covers the MA+LI baseline ("swinunet_v2"), the capacity control ("swin_wide", same class, wide config) and the
dual-encoder variants ("swin_dual_add" / "swin_dual_gate" / "swin_dual_xattn"). All take the 2-channel [MA, LI]
input. Checkpoints written by the trainer store "model_name" and "model_kwargs" (the parsed --model_kwargs);
those are used and cross-checked against what the caller expects, so a fuse_stages mismatch fails loudly.
"""
import torch
import yaml

SWIN_V2_NAMES = ("swinunet_v2", "swin_unet_v2", "swinunet-v2", "swin_wide")
SWIN_DUAL_NAMES = ("swin_dual_add", "swin_dual_gate", "swin_dual_xattn")


def _cfg_kwargs(cfg_path):
    with open(cfg_path) as f:
        y = yaml.safe_load(f)
    sw = y["MODEL"]["SWIN"]
    return dict(img_size=int(y["DATA"]["IMG_SIZE"]), patch_size=int(sw["PATCH_SIZE"]), num_classes=1,
                embed_dim=int(sw["EMBED_DIM"]), depths=list(sw["DEPTHS"]),
                depths_decoder=list(sw["DECODER_DEPTHS"]), num_heads=list(sw["NUM_HEADS"]),
                window_size=int(sw["WINDOW_SIZE"]), drop_path_rate=float(y["MODEL"]["DROP_PATH_RATE"]),
                final_upsample=str(sw["FINAL_UPSAMPLE"]))


def build_swin(model_name, cfg_path, model_kwargs=None, attn_bf16=True):
    kw = dict(model_kwargs or {})
    kw.pop("num_classes", None)
    if model_name in SWIN_DUAL_NAMES:
        from models.swin_unet_dual import SwinUnetDual
        kw.setdefault("attn_bf16", attn_bf16)
        return SwinUnetDual(fusion=model_name.rsplit("_", 1)[1], **_cfg_kwargs(cfg_path), **kw)
    if model_name in SWIN_V2_NAMES:
        from models.swin_unet_v2.swin_unet_v2 import SwinTransformerSys
        return SwinTransformerSys(in_chans=2, **_cfg_kwargs(cfg_path), **kw)
    raise ValueError(f"unsupported model {model_name!r}")


def _state(ckpt):
    state = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    for prefix in ("module.", "_orig_mod."):
        if any(k.startswith(prefix) for k in state):
            state = {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in state.items()}
    return state


def load_swin(model_name, cfg_path, ckpt_path, model_kwargs=None, attn_bf16=True, device="cpu"):
    """Returns (model in eval mode on device, info dict). model_kwargs = what the run was launched with."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    meta = ckpt if isinstance(ckpt, dict) and "model_state" in ckpt else {}
    saved_name = meta.get("model_name")
    if saved_name is not None and saved_name != model_name:
        raise ValueError(f"{ckpt_path}: checkpoint was trained as {saved_name!r}, expected {model_name!r}")
    expected = dict(model_kwargs or {})
    saved_kw = meta.get("model_kwargs")
    if saved_kw is not None and dict(saved_kw) != expected:
        raise ValueError(f"{ckpt_path}: checkpoint model_kwargs {saved_kw} != expected {expected}")
    model = build_swin(model_name, cfg_path, expected, attn_bf16=attn_bf16)
    model.load_state_dict(_state(ckpt), strict=True)
    model = model.to(device).eval()
    info = {"model_name": model_name, "model_kwargs": expected,
            "epoch": meta.get("epoch"), "monitor_metric": meta.get("monitor_metric"),
            "monitor_value": meta.get("monitor_value"),
            "n_params": sum(p.numel() for p in model.parameters())}
    if hasattr(model, "fusion_alphas"):
        info["fusion_alphas"] = model.fusion_alphas()
    return model, info

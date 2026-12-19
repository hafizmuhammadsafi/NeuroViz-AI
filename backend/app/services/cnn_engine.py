"""Real ResNet18 inference, activation capture (forward hooks), feature maps and Grad-CAM."""
from __future__ import annotations

import base64
import io
import os
import threading

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import models
from torchvision.transforms import functional as TF

from .cnn_docs import LAYER_DOCS

WEIGHTS = models.ResNet18_Weights.IMAGENET1K_V1
CATEGORIES = WEIGHTS.meta["categories"]
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
STAGES = ["conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"]
PREV = {"conv1": "preprocess", "bn1": "conv1", "relu": "bn1", "maxpool": "relu", "layer1": "maxpool",
        "layer2": "layer1", "layer3": "layer2", "layer4": "layer3", "avgpool": "layer4", "fc": "avgpool", "softmax": "fc"}

_load_lock, _run_lock = threading.Lock(), threading.Lock()
_model = _arch = None


# ---------------------------------------------------------------- models
def get_model():
    """Load the pretrained model once. NEUROVIZ_WEIGHTS=random skips the download (tests only)."""
    global _model
    with _load_lock:
        if _model is None:
            w = None if os.getenv("NEUROVIZ_WEIGHTS") == "random" else WEIGHTS
            _model = models.resnet18(weights=w).eval()
    return _model


def arch_model():
    """Structure-only model (no download) used to describe the architecture."""
    global _arch
    with _load_lock:
        if _arch is None:
            _arch = models.resnet18(weights=None).eval()
    return _arch


def _k(v):
    """Return the first element of a (h, w) tuple, or the value itself (kernel/stride/padding are square)."""
    return v[0] if isinstance(v, (tuple, list)) else v


def _n(mod):
    """Number of parameters in a module."""
    return sum(p.numel() for p in mod.parameters())


def layer_meta(m):
    """Describe the 13 stages shown in the UI (input .. softmax) from the real model's layers."""
    c, p, fc = m.conv1, m.maxpool, m.fc
    L = [
        dict(id="input", name="Input Image", type="Image", op="RGB pixels, H x W x 3", params={}),
        dict(id="preprocess", name="Preprocessing", type="Transform", op="resize 256, center-crop 224, to tensor, normalize",
             params={"resize (shorter side)": 256, "center crop": 224, "mean": MEAN, "std": STD}),
        dict(id="conv1", name="Initial Convolution", type="Conv2d",
             op=f"Conv2d {c.in_channels}->{c.out_channels}, {_k(c.kernel_size)}x{_k(c.kernel_size)}, stride {_k(c.stride)}, padding {_k(c.padding)}",
             params={"in_channels": c.in_channels, "out_channels": c.out_channels, "kernel_size": f"{_k(c.kernel_size)}x{_k(c.kernel_size)}",
                     "stride": _k(c.stride), "padding": _k(c.padding), "bias": c.bias is not None,
                     "weight_shape": list(c.weight.shape), "parameters": _n(c)}),
        dict(id="bn1", name="Batch Normalization", type="BatchNorm2d", op=f"BatchNorm2d({m.bn1.num_features})",
             params={"num_features": m.bn1.num_features, "eps": m.bn1.eps, "momentum": m.bn1.momentum,
                     "learned gamma+beta": 2 * m.bn1.num_features, "parameters": _n(m.bn1)}),
        dict(id="relu", name="ReLU", type="ReLU", op="max(0, x)", params={}),
        dict(id="maxpool", name="Max Pooling", type="MaxPool2d",
             op=f"MaxPool2d {_k(p.kernel_size)}x{_k(p.kernel_size)}, stride {_k(p.stride)}, padding {_k(p.padding)}",
             params={"kernel_size": f"{_k(p.kernel_size)}x{_k(p.kernel_size)}", "stride": _k(p.stride), "padding": _k(p.padding)}),
    ]
    for i in range(1, 5):
        layer = getattr(m, f"layer{i}")
        blocks = [{"block": j + 1, "in_channels": b.conv1.in_channels, "out_channels": b.conv2.out_channels,
                   "stride": _k(b.conv1.stride),
                   "shortcut": "1x1 conv + BN (projection)" if b.downsample is not None else "identity"}
                  for j, b in enumerate(layer)]
        L.append(dict(id=f"layer{i}", name=f"Residual Layer {i}", type="Residual stage",
                      op=f"{len(layer)} BasicBlocks, {blocks[-1]['out_channels']} channels",
                      params={"blocks": blocks, "parameters": _n(layer)}))
    L += [
        dict(id="avgpool", name="Adaptive Average Pooling", type="AdaptiveAvgPool2d", op="average each map to 1x1", params={"output_size": "1x1"}),
        dict(id="fc", name="Fully Connected", type="Linear", op=f"Linear {fc.in_features}->{fc.out_features}",
             params={"in_features": fc.in_features, "out_features": fc.out_features, "weight_shape": list(fc.weight.shape),
                     "bias": True, "parameters": _n(fc)}),
        dict(id="softmax", name="Softmax / Prediction", type="Softmax", op="exp(z) / sum(exp(z))", params={"classes": fc.out_features}),
    ]
    return L


def model_info():
    """Static model description plus beginner-friendly docs for every stage (no image needed)."""
    m = arch_model()
    layers = layer_meta(m)
    for l in layers:
        l["docs"] = LAYER_DOCS[l["id"]]
    return {"name": "ResNet18 (torchvision)", "weights": "ImageNet-1k (IMAGENET1K_V1)",
            "total_parameters": _n(m), "num_classes": len(CATEGORIES), "input": "[1, 3, 224, 224]",
            "random_weights": os.getenv("NEUROVIZ_WEIGHTS") == "random",
            "note": "This model only knows its 1000 ImageNet classes. It cannot recognise every object; "
                    "for anything else it still has to choose the closest-looking class.",
            "layers": layers}


# ---------------------------------------------------------------- helpers
def _png(img: Image.Image) -> bytes:
    """Encode a PIL image as PNG bytes."""
    b = io.BytesIO()
    img.save(b, format="PNG")
    return b.getvalue()


def _b64(img: Image.Image, max_side=256) -> str:
    """PNG data-URI of a (downscaled copy of an) image, ready for an <img src>."""
    img = img.copy()
    img.thumbnail((max_side, max_side))
    return "data:image/png;base64," + base64.b64encode(_png(img)).decode()


def _lut(anchors):
    """Build a 256-entry RGB colour lookup table by interpolating between anchor colours."""
    a = np.array(anchors, dtype=np.float32)
    xs = np.linspace(0, 255, len(a))
    return np.stack([np.interp(np.arange(256), xs, a[:, i]) for i in range(3)], axis=1).astype(np.uint8)


VIRIDIS = _lut([(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)])
JET = _lut([(0, 0, 128), (0, 0, 255), (0, 255, 255), (255, 255, 0), (255, 0, 0), (128, 0, 0)])


def stats(a):
    """min / max / mean / std of an array, rounded for display."""
    a = np.asarray(a)
    return {"min": round(float(a.min()), 4), "max": round(float(a.max()), 4),
            "mean": round(float(a.mean()), 4), "std": round(float(a.std()), 4)}


# ---------------------------------------------------------------- preprocessing
def preprocess(img: Image.Image):
    """Apply the exact ResNet18 preprocessing and return (crop, input tensor, step-by-step visuals)."""
    rgb = img.convert("RGB")
    resized = TF.resize(rgb, 256)
    crop = TF.center_crop(resized, 224)
    t = TF.to_tensor(crop)
    n = TF.normalize(t, MEAN, STD).unsqueeze(0)
    arr = n[0].numpy()
    vis = ((arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255).astype(np.uint8).transpose(1, 2, 0)
    steps = [
        {"name": "Original image", "detail": f"{img.size[0]} x {img.size[1]} px, mode {img.mode}", "image": _b64(img)},
        {"name": "RGB conversion", "detail": "3 channels: red, green, blue", "image": _b64(rgb)},
        {"name": "Resize", "detail": f"shorter side scaled to 256 px, now {resized.size[0]} x {resized.size[1]}", "image": _b64(resized)},
        {"name": "Center crop", "detail": "central 224 x 224 region (the size ResNet18 expects)", "image": _b64(crop)},
        {"name": "To tensor", "detail": "pixels 0-255 become 0.0-1.0, layout [3, 224, 224] (channels first)", "image": None},
        {"name": "Normalize", "detail": f"(x - mean) / std with mean={MEAN}, std={STD}; values now span {arr.min():.2f} to {arr.max():.2f} (rescaled for display)",
         "image": _b64(Image.fromarray(vis))},
        {"name": "Batch dimension", "detail": "input tensor shape [1, 3, 224, 224]", "image": None},
    ]
    return crop, n, steps


# ---------------------------------------------------------------- trace
def run_trace(img: Image.Image):
    """One real forward pass; every major stage output is captured with forward hooks."""
    model = get_model()
    crop, x, steps = preprocess(img)
    outs, shapes, hooks, blk = {}, {}, [], {}

    def mk(name):
        def h(mod, inp, out):  # returns None, so the output is never replaced
            shapes[name] = {"in": list(inp[0].shape), "out": list(out.shape)}
            outs[name] = out.detach().clone()  # clone: ReLU / residual add work in place
        return h

    for name in STAGES:
        hooks.append(getattr(model, name).register_forward_hook(mk(name)))
    for ln in ("layer1", "layer2", "layer3", "layer4"):
        for b in getattr(model, ln):
            rec = {}
            blk.setdefault(ln, []).append(rec)
            hooks.append(b.register_forward_pre_hook(lambda m, a, r=rec: r.__setitem__("x", a[0].detach().clone())))
            hooks.append(b.bn2.register_forward_hook(lambda m, i, o, r=rec: r.__setitem__("main", o.detach().clone())))
            if b.downsample is not None:
                hooks.append(b.downsample.register_forward_hook(lambda m, i, o, r=rec: r.__setitem__("short", o.detach().clone())))
    try:
        with _run_lock, torch.inference_mode():
            logits = model(x)
            probs = F.softmax(logits, dim=1)
    finally:
        for h in hooks:
            h.remove()

    outs = {k: v.numpy() for k, v in outs.items()}
    outs["preprocess"] = x.numpy()
    outs["softmax"] = probs.numpy()
    logits_np, p = logits.numpy()[0], probs.numpy()[0]
    w, h = img.size
    shapes["input"] = {"in": [h, w, 3], "out": [h, w, 3]}
    shapes["preprocess"] = {"in": [h, w, 3], "out": [1, 3, 224, 224]}
    shapes["softmax"] = {"in": [1, 1000], "out": [1, 1000]}

    blocks = {}
    for ln, recs in blk.items():
        blocks[ln] = []
        for j, r in enumerate(recs):
            main = r["main"].numpy()
            short = r["short"].numpy() if "short" in r else r["x"].numpy()
            blocks[ln].append({"block": j + 1, "shortcut": "projection" if "short" in r else "identity",
                               "main_mean_abs": round(float(np.abs(main).mean()), 4),
                               "shortcut_mean_abs": round(float(np.abs(short).mean()), 4),
                               "killed_by_relu_pct": round(float(((main + short) < 0).mean() * 100), 1)})
    top = np.argsort(-p)[:5]
    top5 = [{"class_index": int(i), "label": CATEGORIES[i], "score": round(float(p[i]), 5), "logit": round(float(logits_np[i]), 3)} for i in top]
    layers = [{**l, "in_shape": shapes[l["id"]]["in"], "out_shape": shapes[l["id"]]["out"]} for l in layer_meta(model)]
    result = {"preprocessing": {"original_size": [w, h], "steps": steps}, "top5": top5, "layers": layers,
              "random_weights": os.getenv("NEUROVIZ_WEIGHTS") == "random"}
    data = {"outs": outs, "shapes": shapes, "blocks": blocks, "x": x, "crop": crop, "top5": top5, "logits": logits_np, "probs": p}
    return result, data


def filters_png(model):
    """Grid image of all 64 conv1 filters (each scaled to its own min-max for display)."""
    w = model.conv1.weight.detach().cpu().numpy()  # [64, 3, 7, 7]
    g = np.zeros((63, 63, 3), np.float32)
    for i in range(64):
        r, c = divmod(i, 8)
        f = w[i].transpose(1, 2, 0)
        g[r * 8:r * 8 + 7, c * 8:c * 8 + 7] = (f - f.min()) / (f.max() - f.min() + 1e-8)
    return _b64(Image.fromarray((g * 255).astype(np.uint8)).resize((378, 378), Image.NEAREST), 378)


def layer_detail(tr, lid):
    """Real statistics and stage-specific extras for one layer of a captured trace."""
    if lid not in tr["shapes"]:
        raise KeyError(lid)
    model = get_model()
    d = {"id": lid, "shapes": tr["shapes"][lid]}
    out = tr["outs"].get(lid)
    if out is not None:
        d["out_stats"] = stats(out)
        if out.ndim == 4 and out.shape[2] > 1:
            flat = out[0].reshape(out.shape[1], -1)
            d["channels"] = {"count": int(out.shape[1]), "h": int(out.shape[2]), "w": int(out.shape[3]),
                             "min": np.round(flat.min(1), 3).tolist(), "max": np.round(flat.max(1), 3).tolist(),
                             "mean": np.round(flat.mean(1), 3).tolist(),
                             "order": np.argsort(-np.abs(flat).mean(1)).tolist()}
    inp = tr["outs"].get(PREV.get(lid, ""))
    if inp is not None:
        d["in_stats"] = stats(inp)
    ex = {}
    if lid == "conv1":
        ex["filters_image"] = filters_png(model)
    elif lid == "bn1":
        bn = model.bn1
        ex["bn_params"] = {"gamma": stats(bn.weight.detach().numpy()), "beta": stats(bn.bias.detach().numpy()),
                           "running_mean": stats(bn.running_mean.numpy()), "running_var": stats(bn.running_var.numpy())}
    elif lid == "relu":
        ex["neg_fraction_in"] = float((inp < 0).mean())
        ex["zero_fraction_out"] = float((out == 0).mean())
    elif lid == "maxpool":
        a = tr["outs"]["relu"][0]
        c = int(np.argmax(a.mean((1, 2))))
        patch = a[c, 54:58, 54:58]
        ex["pool_example"] = {"channel": c, "patch": np.round(patch, 2).tolist(),
                              "pooled": np.round(patch.reshape(2, 2, 2, 2).max(axis=(1, 3)), 2).tolist(),
                              "note": "Illustrative 2x2 pooling over a real 4x4 patch. The model itself uses a 3x3 window with stride 2."}
    elif lid.startswith("layer"):
        ex["blocks"] = tr["blocks"][lid]
    elif lid == "avgpool":
        v = out[0, :, 0, 0]
        ex["top_features"] = [{"channel": int(i), "value": round(float(v[i]), 3)} for i in np.argsort(-v)[:8]]
        ex["vector"] = np.round(v, 3).tolist()  # 512 values, small enough to send
    elif lid == "fc":
        lg = tr["logits"]
        ex["top_logits"] = [{"label": CATEGORIES[i], "logit": round(float(lg[i]), 3)} for i in np.argsort(-lg)[:5]]
        v2 = tr["outs"]["avgpool"][0, :, 0, 0]
        cls = [t["class_index"] for t in tr["top5"]]
        ch = np.argsort(-v2)[:8]
        wts = model.fc.weight.detach().numpy()[np.ix_(cls, ch)].T  # [8 channels, 5 classes] real fc weights
        ex["edges"] = {"channels": ch.tolist(), "values": np.round(v2[ch], 3).tolist(),
                       "classes": [CATEGORIES[c] for c in cls], "weights": np.round(wts, 3).tolist(),
                       "contrib": np.round(wts * v2[ch][:, None], 3).tolist()}
    elif lid == "softmax":
        ex["top5"] = tr["top5"]
        ex["sum"] = round(float(tr["probs"].sum()), 4)
    d["extra"] = ex
    return d


def feature_map_png(tr, lid, ch, size=112, cmap="viridis"):
    """PNG of one channel of a layer's output (min-max scaled for display only)."""
    out = tr["outs"].get(lid)
    if out is None or out.ndim != 4 or out.shape[2] < 2:
        raise ValueError("This layer has no 2-D feature maps.")
    if not 0 <= ch < out.shape[1]:
        raise IndexError("Channel out of range.")
    m = out[0, ch]
    n = ((m - m.min()) / (m.max() - m.min() + 1e-8) * 255).astype(np.uint8)  # per-map min-max, display only
    rgb = VIRIDIS[n] if cmap == "viridis" else np.stack([n] * 3, axis=-1)
    return _png(Image.fromarray(rgb).resize((size, size), Image.NEAREST))


def conv1_filter(ch):
    """One real learned 7x7x3 filter of conv1 (image + numbers)."""
    w = get_model().conv1.weight.detach().cpu().numpy()
    if not 0 <= ch < w.shape[0]:
        raise IndexError("Filter out of range.")
    k = w[ch]
    img = ((k - k.min()) / (k.max() - k.min() + 1e-8) * 255).astype(np.uint8).transpose(1, 2, 0)
    return {"channel": ch, "shape": list(k.shape), "min": round(float(k.min()), 3), "max": round(float(k.max()), 3),
            "image": _b64(Image.fromarray(img).resize((98, 98), Image.NEAREST), 98), "kernel_r": np.round(k[0], 2).tolist()}


# ---------------------------------------------------------------- Grad-CAM
def gradcam(tr, class_index=None):
    """Grad-CAM on layer4: gradient-weighted channel sum, ReLU, upsampled to 224x224 heat-map."""
    model = get_model()
    ci = int(tr["top5"][0]["class_index"] if class_index is None else class_index)
    x, store = tr["x"].clone(), {}

    def fh(mod, inp, out):
        store["a"] = out
        out.register_hook(lambda g: store.__setitem__("g", g))

    hk = model.layer4.register_forward_hook(fh)
    try:
        with _run_lock, torch.enable_grad():
            model.zero_grad(set_to_none=True)
            model(x)[0, ci].backward()
    finally:
        hk.remove()
    a, g = store["a"].detach()[0], store["g"][0]
    cam = F.relu((g.mean(dim=(1, 2))[:, None, None] * a).sum(0))
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam[None, None], size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()
    heat = Image.fromarray(JET[(np.clip(cam, 0, 1) * 255).astype(np.uint8)])
    return {"class_index": ci, "label": CATEGORIES[ci], "layer": "layer4 (last convolutional stage, 7x7 maps)",
            "crop": _b64(tr["crop"], 224), "heat": _b64(heat, 224)}

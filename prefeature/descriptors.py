"""Explicit non-foundation descriptors. Native quality and comparable digital tiles are separate."""
import numpy as np
from PIL import Image
from .core import require

XYZ = np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]])
WHITE = np.array([.95047, 1., 1.08883])


def lab(rgb):
    a = np.asarray(rgb, dtype=np.float64)/255
    linear = np.where(a <= .04045, a/12.92, ((a+.055)/1.055)**2.4)
    xyz = linear @ XYZ.T / WHITE
    d = 6/29
    f = np.where(xyz > d**3, np.cbrt(xyz), xyz/(3*d*d)+4/29)
    return np.stack([116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])], axis=-1)


def from_lab(value):
    l, a, b = np.moveaxis(value, -1, 0)
    fy = (l+16)/116
    f = np.stack([fy+a/500, fy, fy-b/200], axis=-1)
    d = 6/29
    xyz = np.where(f > d, f**3, 3*d*d*(f-4/29))*WHITE
    linear = xyz @ np.linalg.inv(XYZ).T
    rgb = np.where(linear <= .0031308, 12.92*linear, 1.055*np.maximum(linear, 0)**(1/2.4)-.055)
    return np.round(np.clip(rgb, 0, 1)*255).astype(np.uint8)


def od(rgb):
    return -np.log((np.asarray(rgb, dtype=np.float64)+1)/256)


def tissue(rgb, threshold=.15):
    return np.linalg.norm(od(rgb), axis=-1) > threshold


def summary(rgb, max_side=512):
    rgb = rgb.copy()
    rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
    a = np.asarray(rgb, dtype=np.float64)/255
    g = a @ np.array([.299, .587, .114])
    hsv = np.asarray(rgb.convert("HSV"), dtype=float)/255
    ll = lab(rgb)
    oo = od(rgb)
    mask = tissue(rgb)
    result = {"measurement_width": rgb.width, "measurement_height": rgb.height,
              "tissue_fraction": float(mask.mean()), "background_fraction": float((~mask).mean()),
              "brightness": float(g.mean()), "contrast": float(g.std()),
              "saturation": float(hsv[..., 1].mean()), "clipping_fraction": float(((a <= 0)|(a >= 1)).mean())}
    for name, values in (("RGB", a), ("HSV", hsv), ("LAB", ll), ("OD", oo)):
        for c in range(3):
            v = values[..., c]
            result[f"{name}{c}_mean"] = float(v.mean())
            result[f"{name}{c}_std"] = float(v.std())
            limits = (0, 1) if name in ("RGB", "HSV") else ((0, 100) if c == 0 else (-128, 128)) if name == "LAB" else (0, 5.6)
            hist = np.histogram(v, bins=8, range=limits)[0]/v.size
            result.update({f"{name}{c}_hist{k}": float(x) for k, x in enumerate(hist)})
    center = g[1:-1, 1:-1]
    require(center.size > 0, "Image too small for quality assessment")
    lap = -4*center+g[:-2, 1:-1]+g[2:, 1:-1]+g[1:-1, :-2]+g[1:-1, 2:]
    result["sharpness_laplacian_variance"] = float(lap.var())
    result["noise_mad_highpass_proxy"] = float(np.median(np.abs(lap-np.median(lap)))/.6745/np.sqrt(20))
    edges = np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]]
    result["border_background_fraction"] = float(1-edges.mean())
    # Rotation-sensitive 8-neighbor LBP histogram, audit descriptor only.
    neighbors = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    codes = sum((n >= center).astype(np.uint16)*(1 << i) for i, n in enumerate(neighbors))
    hist = np.histogram(codes, bins=16, range=(0, 256))[0]/codes.size
    result.update({f"LBP{i}": float(v) for i, v in enumerate(hist)})
    try:
        from .stain import stain_matrix, concentrations
        matrix = stain_matrix(rgb, "macenko")
        cs = concentrations(oo.reshape(-1, 3), matrix)
        for i, name in enumerate(("H", "E")):
            result[name+"_concentration_p50_estimate"] = float(np.median(cs[mask.ravel(), i]))
            result[name+"_concentration_p95_estimate"] = float(np.quantile(cs[mask.ravel(), i], .95))
        result["stain_estimation_status"] = "estimated_OD_separation_not_histological_ground_truth"
    except ValueError as exc:
        result["stain_estimation_status"] = "unavailable: " + str(exc)
    return result


def structure_metrics(before, after):
    a = np.asarray(before.convert("L"), dtype=float)/255
    b = np.asarray(after.convert("L"), dtype=float)/255
    require(a.shape == b.shape, "Normalization changed geometry")
    # Non-overlapping 8x8 local SSIM, supporting measure; not skimage default SSIM.
    scores = []
    for y in range(0, a.shape[0]-7, 8):
        for x in range(0, a.shape[1]-7, 8):
            u, v = a[y:y+8, x:x+8], b[y:y+8, x:x+8]
            mu, mv = u.mean(), v.mean()
            scores.append(((2*mu*mv+.01**2)*(2*((u-mu)*(v-mv)).mean()+.03**2)) /
                          ((mu*mu+mv*mv+.01**2)*(u.var()+v.var()+.03**2)))
    gu, gv = np.hypot(*np.gradient(a)), np.hypot(*np.gradient(b))
    corr = float(np.corrcoef(gu.ravel(), gv.ravel())[0, 1]) if gu.std()*gv.std() > 1e-12 else None
    return {"block8_ssim_supporting": float(np.mean(scores)) if scores else None,
            "gradient_correlation_supporting": corr, "geometry_preserved": True,
            "tissue_mask_disagreement": float((tissue(before) != tissue(after)).mean()),
            "clinical_morphology_preservation": "requires_expert_review"}

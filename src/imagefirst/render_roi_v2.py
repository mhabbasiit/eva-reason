#!/usr/bin/env python3
"""Representations R1-HB and R1-VH."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import nibabel as nib, numpy as np
from PIL import Image, ImageDraw

AXIS = {"x": 0, "y": 1, "z": 2}
TILE = 256
SOURCE_VARIANT = "T1w_acpc_dc_restore_brain_mni_rigid_zscore_cropped.nii.gz"

HEAD_BOX = dict(x=(-96.0, 96.0), y=(-132.0, 96.0), z=(-78.0, 114.0))
VENT_BOX = dict(x=(-45.0, 45.0), y=(-60.0, 40.0), z=(-15.0, 35.0))
HB_BOX   = dict(x=(-50.0, 50.0), y=(-50.0, 10.0), z=(-40.0, 5.0))

ROI2 = {
 "R1HB": dict(
   name="bilateral hippocampus, both medial temporal lobes",
   box=HB_BOX,
   panel=[("coronal", "y", 0.0, "roi"), ("coronal", "y", -8.0, "roi"),
          ("coronal", "y", -16.0, "roi"), ("coronal", "y", -24.0, "roi"),
          ("coronal", "y", -32.0, "roi"), ("coronal", "y", -40.0, "roi"),
          ("axial", "z", -26.0, "roi"), ("axial", "z", -20.0, "roi"),
          ("axial", "z", -14.0, "roi"), ("axial", "z", -8.0, "roi"),
          ("sagittal", "x", -26.0, "roi"), ("sagittal", "x", 26.0, "roi")]),
 "R1VH": dict(
   name="ventricles at two fixed scales, with full head extent for intracranial size",
   box=VENT_BOX, head_box=HEAD_BOX,
   panel=[("coronal", "y", 18.0, "roi"), ("coronal", "y", 6.0, "roi"),
          ("coronal", "y", -8.0, "roi"), ("coronal", "y", -22.0, "roi"),
          ("axial", "z", 10.0, "roi"), ("axial", "z", 18.0, "roi"),
          ("coronal", "y", 0.0, "head"), ("coronal", "y", -30.0, "head"),
          ("axial", "z", 15.0, "head"), ("axial", "z", 35.0, "head"),
          ("sagittal", "x", 0.0, "head"), ("sagittal", "x", 30.0, "head")]),
}


def w2i(aff, axis, mm):
    a = AXIS[axis]; return (mm - aff[a, 3]) / aff[a, a]


def i2w(aff, axis, i):
    a = AXIS[axis]; return aff[a, 3] + aff[a, a] * i


def render_roi_v2(path, out_dir, stem, roi_key, tile_px=TILE):
    cfg = ROI2[roi_key]
    img = nib.load(path); aff = img.affine
    vol = np.asanyarray(img.dataobj, dtype=np.float32)
    tiles, metas = [], []
    for plane, axis, mm, scale in cfg["panel"]:
        box = cfg["head_box"] if scale == "head" else cfg["box"]
        a = AXIS[axis]; k = int(round(w2i(aff, axis, mm)))
        inb = 0 <= k < vol.shape[a]; kc = min(max(k, 0), vol.shape[a] - 1)
        sl = np.take(vol, kc, axis=a)
        in_axes = [ax for ax in range(3) if ax != a]
        bounds = []
        for idx, ax in enumerate(in_axes):
            nm = "xyz"[ax]; b0, b1 = box[nm]
            i0, i1 = sorted((w2i(aff, nm, b0), w2i(aff, nm, b1)))
            bounds.append((max(0, int(np.floor(i0))),
                           min(sl.shape[idx] - 1, int(np.ceil(i1)))))
        (r0, r1), (c0, c1) = bounds
        crop = sl[r0:r1 + 1, c0:c1 + 1]
        cm = crop[np.isfinite(crop)]
        lo, hi = (np.percentile(cm, [1, 99]) if cm.size else (0.0, 1.0))
        g = np.clip((crop - lo) / max(hi - lo, 1e-6), 0, 1)
        g = np.flipud(g.T)
        if plane in ("axial", "coronal"): g = np.fliplr(g)      # radiological, as R0 and R1
        im = Image.fromarray((g * 255).astype(np.uint8), mode="L").convert("RGB")
        im = im.resize((tile_px, tile_px), Image.BILINEAR)
        d = ImageDraw.Draw(im)
        tag = "head" if scale == "head" else "roi"
        d.text((8, 8), f"{plane.capitalize()}  {axis}={mm:+.0f} mm  [{tag}]", fill=(255, 255, 0))
        if plane in ("axial", "coronal"):
            d.text((8, tile_px - 22), "L", fill=(0, 255, 255))
            d.text((tile_px - 20, tile_px - 22), "R", fill=(0, 255, 255))
        else:
            d.text((8, tile_px - 22), "P", fill=(0, 255, 255))
            d.text((tile_px - 20, tile_px - 22), "A", fill=(0, 255, 255))
        tiles.append(im)
        metas.append(dict(plane=plane, axis=axis, requested_mm=mm, scale=scale,
            realized_mm=i2w(aff, axis, kc), voxel_index=kc, in_bounds=inb,
            crop_world=[round(i2w(aff, "xyz"[in_axes[i]], bounds[i][0]), 1) for i in (0, 1)] +
                       [round(i2w(aff, "xyz"[in_axes[i]], bounds[i][1]), 1) for i in (0, 1)],
            crop_px=[int(crop.shape[0]), int(crop.shape[1])],
            window=[round(float(lo), 3), round(float(hi), 3)],
            tile_sha16=hashlib.sha256(im.tobytes()).hexdigest()[:16]))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, (im, m) in enumerate(zip(tiles, metas), 1):
        p = out_dir / f"{stem}_{i:02d}_{m['plane']}_{m['axis']}{m['requested_mm']:+.0f}_{m['scale']}.png"
        im.save(p); paths.append(str(p))
    cell = tile_px // 2
    sheet = Image.new("RGB", (cell * 6, cell * 2))
    for i, im in enumerate(tiles):
        sheet.paste(im.resize((cell, cell)), ((i % 6) * cell, (i // 6) * cell))
    sp = out_dir / f"{stem}_contactsheet.png"; sheet.save(sp)
    meta = dict(representation=roi_key, roi=cfg["name"], box=cfg["box"],
        head_box=cfg.get("head_box"), source_variant=SOURCE_VARIANT,
        n_tiles=len(tiles), tile_px=tile_px, tiles=metas, tile_paths=paths,
        contactsheet=str(sp),
        panel_instance_hash=hashlib.sha256(
            "\n".join(m["tile_sha16"] for m in metas).encode()).hexdigest())
    (out_dir / "panel.json").write_text(json.dumps(meta, indent=2))
    return meta

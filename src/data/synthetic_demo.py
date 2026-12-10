from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Union

import numpy as np
from PIL import Image, ImageEnhance

from src.utils.io import ensure_dir

DEFAULT_CLASSES: List[str] = [
    "NonDemented",
    "VeryMildDemented",
    "MildDemented",
    "ModerateDemented",
]

# Progressive structural cues per severity stage (stylized educational MRI simulation)
_STAGE_PARAMS: Dict[str, Dict[str, float]] = {
    "NonDemented": {
        "ventricle_scale": 0.085,
        "cortex_thickness": 0.17,
        "sulcus_depth": 0.06,
        "hippocampus_atrophy": 0.00,
    },
    "VeryMildDemented": {
        "ventricle_scale": 0.115,
        "cortex_thickness": 0.145,
        "sulcus_depth": 0.10,
        "hippocampus_atrophy": 0.18,
    },
    "MildDemented": {
        "ventricle_scale": 0.155,
        "cortex_thickness": 0.12,
        "sulcus_depth": 0.15,
        "hippocampus_atrophy": 0.36,
    },
    "ModerateDemented": {
        "ventricle_scale": 0.205,
        "cortex_thickness": 0.09,
        "sulcus_depth": 0.22,
        "hippocampus_atrophy": 0.58,
    },
}


def _render_mri_slice(
    stage: str,
    image_size: int,
    rng: np.random.Generator,
) -> Image.Image:
    """Render a stylized 2D skull-stripped axial brain MRI slice for a given stage."""
    params = _STAGE_PARAMS[stage]
    y = np.linspace(-1.0, 1.0, image_size, dtype=np.float32)[:, None]
    x = np.linspace(-1.0, 1.0, image_size, dtype=np.float32)[None, :]

    # Per-subject anatomical & slice-position variation (ensures distinct subjects have distinct dHashes)
    cx = float(rng.uniform(-0.10, 0.10))
    cy = float(rng.uniform(-0.10, 0.10))
    rx = float(rng.uniform(0.66, 0.84))
    ry = float(rng.uniform(0.76, 0.94))
    tilt = float(rng.uniform(-0.22, 0.22))
    cos_t, sin_t = float(np.cos(tilt)), float(np.sin(tilt))

    xr = (x - cx) * cos_t - (y - cy) * sin_t
    yr = (x - cx) * sin_t + (y - cy) * cos_t
    dx = xr / rx
    dy = yr / ry
    radial = np.sqrt(dx * dx + dy * dy)
    theta = np.arctan2(dy, dx)

    # Sulcal folding modulation along outer cortical boundary
    folds = (
        0.04 * np.sin(float(rng.integers(5, 11)) * theta + float(rng.uniform(0, 2 * np.pi)))
        + 0.025 * np.cos(float(rng.integers(11, 18)) * theta + float(rng.uniform(0, 2 * np.pi)))
    )
    brain_mask = (radial + folds * (0.5 + params["sulcus_depth"])) <= 0.95

    # Base white/gray matter intensities with per-subject bias field
    bias_x = float(rng.uniform(-0.16, 0.16))
    bias_y = float(rng.uniform(-0.16, 0.16))
    bias_field = 1.0 + bias_x * x + bias_y * y

    cortex_band = np.clip((0.95 - radial) / max(params["cortex_thickness"], 0.05), 0.0, 1.0)
    white_matter = (0.60 + 0.18 * np.exp(-((radial / 0.55) ** 2))) * bias_field
    gray_matter = (0.42 + 0.12 * cortex_band) * bias_field
    parenchyma = np.where(radial > 0.76 - (0.17 - params["cortex_thickness"]), gray_matter, white_matter)

    # Interhemispheric fissure (midline)
    midline = np.exp(-(xr / 0.024) ** 2) * (np.abs(yr) > 0.12)
    parenchyma -= 0.28 * midline

    # Butterfly-shaped lateral ventricles (enlarge with stage)
    vs = params["ventricle_scale"] * float(rng.uniform(0.92, 1.08))
    v_left = ((xr + 0.11) / (vs * 0.75)) ** 2 + ((yr + 0.03) / (vs * 1.45)) ** 2
    v_right = ((xr - 0.11) / (vs * 0.75)) ** 2 + ((yr + 0.03) / (vs * 1.45)) ** 2
    ventricles = (v_left < 1.0) | (v_right < 1.0)

    # Medial temporal / hippocampal region thinning cue
    atrophy = params["hippocampus_atrophy"]
    hippo_l = ((xr + 0.22) / 0.11) ** 2 + ((yr - 0.18) / 0.09) ** 2
    hippo_r = ((xr - 0.22) / 0.11) ** 2 + ((yr - 0.18) / 0.09) ** 2
    hippo_darkening = atrophy * 0.28 * (np.exp(-hippo_l) + np.exp(-hippo_r))

    # Distinct per-subject internal structural lobes + MRI Rician-like noise
    freq = float(rng.uniform(6.0, 13.0))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    texture = 0.06 * np.sin(freq * xr + phase) * np.cos(freq * yr - phase)
    noise = rng.normal(0.0, 0.035, size=(image_size, image_size)).astype(np.float32)

    brain_intensity = np.clip(parenchyma + texture - hippo_darkening + noise, 0.05, 0.98)
    canvas = np.where(brain_mask, brain_intensity, rng.uniform(0.0, 0.025, size=(image_size, image_size)))
    canvas = np.where(ventricles & brain_mask, rng.uniform(0.04, 0.11, size=(image_size, image_size)), canvas)

    uint8_img = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    # Alternate between grayscale ('L') and RGB ('RGB') in some scans to mimic mixed real exports
    mode = "RGB" if float(rng.random()) > 0.2 else "L"
    pil_img = Image.fromarray(uint8_img, mode="L")
    if mode == "RGB":
        pil_img = pil_img.convert("RGB")
    return pil_img


def generate_demo_dataset(
    root_dir: Union[str, Path],
    samples_per_class: int = 20,
    image_size: int = 128,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    """Create a reproducible stylized 4-class MRI demo dataset with deliberate duplicates.

    Generates `samples_per_class` JPG files in each of the four severity class folders.
    Includes 2 exact duplicates and 2 near-duplicates per class (when `samples_per_class >= 8`)
    so the audit and leak-safe splitting pipelines can be demonstrated end-to-end.
    """
    out_root = Path(root_dir)
    if overwrite and out_root.exists():
        shutil.rmtree(out_root)
    ensure_dir(out_root)

    # Check if already populated with expected structure
    if not overwrite and all((out_root / cls).exists() and any((out_root / cls).glob("*.jpg")) for cls in DEFAULT_CLASSES):
        return out_root

    rng = np.random.default_rng(seed)
    for cls_idx, cls_name in enumerate(DEFAULT_CLASSES):
        cls_dir = ensure_dir(out_root / cls_name)
        saved_paths: List[Path] = []

        exact_dup_count = 2 if samples_per_class >= 8 else 0
        near_dup_count = 2 if samples_per_class >= 8 else 0
        unique_count = samples_per_class - exact_dup_count - near_dup_count

        for i in range(unique_count):
            img = _render_mri_slice(cls_name, image_size=image_size, rng=rng)
            out_path = cls_dir / f"{cls_name.lower()}_{i:03d}.jpg"
            img.save(out_path, format="JPEG", quality=92)
            saved_paths.append(out_path)

        # Deliberate exact byte duplicates (simulate upsampled dataset duplicate copies)
        for d in range(exact_dup_count):
            src_path = saved_paths[d % len(saved_paths)]
            dup_path = cls_dir / f"{cls_name.lower()}_exactdup_{d:02d}.jpg"
            shutil.copy2(src_path, dup_path)

        # Deliberate near-duplicates (slight brightness/shift + re-encode, like augmented copies)
        for nd in range(near_dup_count):
            src_path = saved_paths[(nd + 2) % len(saved_paths)]
            with Image.open(src_path) as im:
                mod = ImageEnhance.Brightness(im.convert("L")).enhance(1.03 if nd % 2 == 0 else 0.97)
                nd_path = cls_dir / f"{cls_name.lower()}_neardup_{nd:02d}.jpg"
                mod.save(nd_path, format="JPEG", quality=88)

        _ = cls_idx

    return out_root

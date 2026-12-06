"""Engine B (4-Layer Citizen Media Verifier) & Engine C (Officer Resolution Verifier)."""

from __future__ import annotations

import io
import math
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import cv2
import joblib
import numpy as np
from PIL import ExifTags, Image

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_FORENSICS_MODEL_PATH = ROOT_DIR / "ml" / "models" / "media_forensics_model.joblib"
DEFAULT_RESOLUTION_MODEL_PATH = ROOT_DIR / "ml" / "models" / "resolution_verifier_model.joblib"
DEFAULT_CIVIC_VISION_MODEL_PATH = ROOT_DIR / "ml" / "models" / "civic_vision_classifier.joblib"

CIVIC_VISION_CLASSES: tuple[str, ...] = (
    "road_pothole",
    "water_leak",
    "fire_electrical",
    "garbage",
    "irrelevant",
)

VISION_CLASS_METADATA: dict[str, tuple[str, str | None]] = {
    "road_pothole": ("Road Pothole / Damaged Surface (road_pothole)", "Nagar Nigam (Urban Admin)"),
    "water_leak": ("Water Pipeline Leak / Flooding (water_leak)", "PHE - Water Supply"),
    "fire_electrical": ("Fire / Electrical Hazard (fire_electrical)", "Energy / DISCOM"),
    "garbage": ("Garbage / Solid Waste Accumulation (garbage)", "Nagar Nigam (Urban Admin)"),
    "irrelevant": ("Irrelevant / Non-Civic Media (irrelevant)", None),
}

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
SUSPICIOUS_SOFTWARE_KEYWORDS = (
    "photoshop",
    "gimp",
    "canva",
    "snapseed",
    "picsart",
    "lightroom",
    "midjourney",
    "dall-e",
    "dalle",
    "stable diffusion",
    "comfyui",
    "automatic1111",
    "firefly",
    "bing image",
    "ai generated",
    "screenshot",
    "snipping tool",
)

FORENSIC_FEATURE_NAMES: list[str] = (
    [
        "ela_q90_mean",
        "ela_q90_std",
        "ela_q90_p95",
        "ela_q90_max",
        "ela_q75_mean",
        "ela_q75_std",
        "ela_q90_q75_ratio",
        "ela_r_mean",
        "ela_g_mean",
        "ela_b_mean",
        "laplacian_var",
        "laplacian_abs_mean",
        "noise_res_mean",
        "noise_res_std",
        "noise_rg_corr",
        "noise_gb_corr",
        "noise_rb_corr",
        "edge_density",
        "fft_low_ratio",
        "fft_mid_ratio",
        "fft_high_ratio",
        "rgb_mean_b",
        "rgb_mean_g",
        "rgb_mean_r",
        "rgb_std_b",
        "rgb_std_g",
        "rgb_std_r",
    ]
    + [f"hsv_h_{i}" for i in range(8)]
    + [f"hsv_s_{i}" for i in range(8)]
    + [f"hsv_v_{i}" for i in range(8)]
)

CIVIC_FEATURE_NAMES: list[str] = (
    [f"civic_h_{i}" for i in range(12)]
    + [f"civic_s_{i}" for i in range(8)]
    + [f"civic_v_{i}" for i in range(8)]
    + [
        "asphalt_gray_ratio",
        "skin_pink_ratio",
        "lush_green_ratio",
        "sky_blue_ratio",
        "edge_density",
        "sobel_mean",
        "sobel_std",
        "laplacian_var",
        "bottom_gray_ratio",
        "top_gray_ratio",
        "bottom_edge_density",
        "top_edge_density",
        "grid_mean_std",
        "grid_std_mean",
        "saturation_mean",
        "saturation_std",
    ]
)

DAMAGE_FEATURE_NAMES: list[str] = (
    [f"dmg_h_{i}" for i in range(8)]
    + [f"dmg_s_{i}" for i in range(8)]
    + [f"dmg_v_{i}" for i in range(8)]
    + [
        "full_lap_var",
        "roi_lap_var",
        "full_edge_density",
        "roi_edge_density",
        "roi_dark_cavity_ratio",
        "roi_vs_border_brightness",
        "block_contrast_std",
        "sobel_p90",
        "sobel_mean",
        "grad_hv_ratio",
        "roi_saturation_mean",
        "roi_saturation_std",
    ]
)

_EXIF_TAG_MAP = {tag_id: name for tag_id, name in ExifTags.TAGS.items()}
_GPS_TAG_MAP = {tag_id: name for tag_id, name in ExifTags.GPSTAGS.items()}


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute Pearson correlation safely, returning 0.0 for constant arrays."""
    a_flat = a.ravel()
    b_flat = b.ravel()
    a_std = float(np.std(a_flat))
    b_std = float(np.std(b_flat))
    if a_std < 1e-6 or b_std < 1e-6:
        return 0.0
    corr = float(np.corrcoef(a_flat, b_flat)[0, 1])
    return 0.0 if math.isnan(corr) else corr


def _normalized_hsv_hist(hsv: np.ndarray, h_bins: int, s_bins: int, v_bins: int) -> np.ndarray:
    """Compute L1-normalized 1D histograms for H, S, and V channels."""
    h_hist = cv2.calcHist([hsv], [0], None, [h_bins], [0, 180]).ravel()
    s_hist = cv2.calcHist([hsv], [1], None, [s_bins], [0, 256]).ravel()
    v_hist = cv2.calcHist([hsv], [2], None, [v_bins], [0, 256]).ravel()
    parts = []
    for hist in (h_hist, s_hist, v_hist):
        total = float(hist.sum())
        parts.append(hist / total if total > 0 else hist)
    return np.concatenate(parts).astype(np.float32)


def _compute_ela_stats(rgb_pil: Image.Image, quality: int) -> np.ndarray:
    """Compute Error Level Analysis difference array against JPEG recompression."""
    buf = io.BytesIO()
    rgb_pil.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as recomp:
        recomp_rgb = recomp.convert("RGB")
        diff = np.abs(
            np.asarray(rgb_pil, dtype=np.float32) - np.asarray(recomp_rgb, dtype=np.float32)
        )
    return diff


def extract_forensic_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract ELA, Laplacian sharpness, RGB noise residuals, FFT, edge density & HSV features."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image provided for forensic feature extraction.")

    # Canonical 64x64 view keeps CIFAKE (32x32) and smartphone photos on a consistent scale.
    canonical = cv2.resize(image_bgr, (64, 64), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(canonical, cv2.COLOR_BGR2RGB)
    rgb_pil = Image.fromarray(rgb)

    diff90 = _compute_ela_stats(rgb_pil, quality=90)
    diff75 = _compute_ela_stats(rgb_pil, quality=75)

    ela_q90_mean = float(diff90.mean())
    ela_q90_std = float(diff90.std())
    ela_q90_p95 = float(np.percentile(diff90, 95))
    ela_q90_max = float(diff90.max())
    ela_q75_mean = float(diff75.mean())
    ela_q75_std = float(diff75.std())
    ela_q90_q75_ratio = ela_q90_mean / max(ela_q75_mean, 1e-4)
    ela_r_mean, ela_g_mean, ela_b_mean = [float(diff90[:, :, c].mean()) for c in range(3)]

    gray = cv2.cvtColor(canonical, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    laplacian_var = float(lap.var())
    laplacian_abs_mean = float(np.abs(lap).mean())

    # 3x3 high-pass RGB noise residual & inter-channel residual correlations
    arr = canonical.astype(np.float32)
    residual = arr[1:-1, 1:-1] - 0.25 * (
        arr[:-2, 1:-1] + arr[2:, 1:-1] + arr[1:-1, :-2] + arr[1:-1, 2:]
    )
    noise_res_mean = float(np.abs(residual).mean())
    noise_res_std = float(residual.std())
    noise_rb_corr = _safe_corr(residual[:, :, 2], residual[:, :, 0])
    noise_rg_corr = _safe_corr(residual[:, :, 2], residual[:, :, 1])
    noise_gb_corr = _safe_corr(residual[:, :, 1], residual[:, :, 0])

    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0))

    # 2D FFT radial power spectrum energy ratios
    fshift = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32) - float(gray.mean())))
    mag = np.abs(fshift) ** 2
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = float(np.sqrt(cy**2 + cx**2))
    total_energy = float(mag.sum()) + 1e-8
    fft_low = float(mag[dist <= 0.25 * max_r].sum()) / total_energy
    fft_mid = float(mag[(dist > 0.25 * max_r) & (dist <= 0.60 * max_r)].sum()) / total_energy
    fft_high = float(mag[dist > 0.60 * max_r].sum()) / total_energy

    rgb_means = [float(canonical[:, :, c].mean()) for c in range(3)]
    rgb_stds = [float(canonical[:, :, c].std()) for c in range(3)]

    hsv = cv2.cvtColor(canonical, cv2.COLOR_BGR2HSV)
    hsv_hist = _normalized_hsv_hist(hsv, 8, 8, 8)

    scalar_feats = np.array(
        [
            ela_q90_mean,
            ela_q90_std,
            ela_q90_p95,
            ela_q90_max,
            ela_q75_mean,
            ela_q75_std,
            ela_q90_q75_ratio,
            ela_r_mean,
            ela_g_mean,
            ela_b_mean,
            laplacian_var,
            laplacian_abs_mean,
            noise_res_mean,
            noise_res_std,
            noise_rg_corr,
            noise_gb_corr,
            noise_rb_corr,
            edge_density,
            fft_low,
            fft_mid,
            fft_high,
            *rgb_means,
            *rgb_stds,
        ],
        dtype=np.float32,
    )
    return np.concatenate([scalar_feats, hsv_hist]).astype(np.float32)


def extract_civic_visual_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract scale-normalized civic infrastructure vs non-civic scene visual features."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image provided for civic visual feature extraction.")

    resized = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    hsv_hist = _normalized_hsv_hist(hsv, 12, 8, 8)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    asphalt_gray_ratio = float(np.mean((s_ch < 55) & (v_ch >= 25) & (v_ch <= 200)))
    skin_pink_ratio = float(
        np.mean(((h_ch <= 18) | (h_ch >= 165)) & (s_ch >= 45) & (s_ch <= 175) & (v_ch >= 85))
    )
    lush_green_ratio = float(np.mean((h_ch >= 35) & (h_ch <= 85) & (s_ch >= 60)))
    sky_blue_ratio = float(np.mean((h_ch >= 90) & (h_ch <= 128) & (s_ch >= 50) & (v_ch >= 90)))

    edges = cv2.Canny(gray, 70, 160)
    edge_density = float(np.mean(edges > 0))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    sobel_mean = float(grad_mag.mean())
    sobel_std = float(grad_mag.std())
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_32F, ksize=3).var())

    bottom_gray_ratio = float(np.mean((s_ch[64:, :] < 55) & (v_ch[64:, :] >= 25) & (v_ch[64:, :] <= 200)))
    top_gray_ratio = float(np.mean((s_ch[:64, :] < 55) & (v_ch[:64, :] >= 25) & (v_ch[:64, :] <= 200)))
    bottom_edge_density = float(np.mean(edges[64:, :] > 0))
    top_edge_density = float(np.mean(edges[:64, :] > 0))

    # 4x4 spatial grid texture statistics (separates real outdoor scenes from solid/flat cartoons)
    patch_means, patch_stds = [], []
    for r in range(0, 128, 32):
        for c in range(0, 128, 32):
            patch = gray[r : r + 32, c : c + 32]
            patch_means.append(float(patch.mean()))
            patch_stds.append(float(patch.std()))
    grid_mean_std = float(np.std(patch_means))
    grid_std_mean = float(np.mean(patch_stds))

    scalar_feats = np.array(
        [
            asphalt_gray_ratio,
            skin_pink_ratio,
            lush_green_ratio,
            sky_blue_ratio,
            edge_density,
            sobel_mean,
            sobel_std,
            laplacian_var,
            bottom_gray_ratio,
            top_gray_ratio,
            bottom_edge_density,
            top_edge_density,
            grid_mean_std,
            grid_std_mean,
            float(s_ch.mean()),
            float(s_ch.std()),
        ],
        dtype=np.float32,
    )
    return np.concatenate([hsv_hist, scalar_feats]).astype(np.float32)


def extract_surface_damage_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract road/infrastructure damage vs repaired surface features for Engine C."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image provided for surface damage feature extraction.")

    resized = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    hsv_hist = _normalized_hsv_hist(hsv, 8, 8, 8)
    roi_gray = gray[76:244, 24:232]
    roi_hsv = hsv[76:244, 24:232]

    full_lap_var = float(cv2.Laplacian(gray, cv2.CV_32F, ksize=3).var())
    roi_lap_var = float(cv2.Laplacian(roi_gray, cv2.CV_32F, ksize=3).var())

    full_edges = cv2.Canny(gray, 70, 170)
    roi_edges = cv2.Canny(roi_gray, 70, 170)
    full_edge_density = float(np.mean(full_edges > 0))
    roi_edge_density = float(np.mean(roi_edges > 0))

    roi_dark_cavity_ratio = float(np.mean(roi_gray < 65))
    border_mean = float(np.mean(np.concatenate([gray[:50, :].ravel(), gray[:, :24].ravel(), gray[:, -24:].ravel()])))
    roi_vs_border_brightness = float(roi_gray.mean()) / max(border_mean, 1.0)

    # 8x8 block roughness in road ROI
    blocks = roi_gray[:160, :200].reshape(20, 8, 25, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    block_contrast_std = float(blocks.std(axis=1).mean())

    gx = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx**2 + gy**2)
    sobel_p90 = float(np.percentile(grad_mag, 90))
    sobel_mean = float(grad_mag.mean())
    grad_hv_ratio = float(np.abs(gx).mean()) / max(float(np.abs(gy).mean()), 1e-4)

    roi_sat_mean = float(roi_hsv[:, :, 1].mean())
    roi_sat_std = float(roi_hsv[:, :, 1].std())

    scalar_feats = np.array(
        [
            full_lap_var,
            roi_lap_var,
            full_edge_density,
            roi_edge_density,
            roi_dark_cavity_ratio,
            roi_vs_border_brightness,
            block_contrast_std,
            sobel_p90,
            sobel_mean,
            grad_hv_ratio,
            roi_sat_mean,
            roi_sat_std,
        ],
        dtype=np.float32,
    )
    return np.concatenate([hsv_hist, scalar_feats]).astype(np.float32)


def compute_phash(image_bgr: np.ndarray) -> int:
    """Compute a 64-bit DCT perceptual hash (pHash) for duplicate media detection."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    top_left = dct[:8, :8]
    ac_coeffs = top_left.ravel()[1:]
    median_val = float(np.median(ac_coeffs))
    bits = (top_left.ravel() > median_val).astype(np.uint8)
    phash_int = 0
    for bit in bits:
        phash_int = (phash_int << 1) | int(bit)
    return phash_int


def phash_to_hex(phash_int: int) -> str:
    """Convert a 64-bit integer pHash to a zero-padded 16-char hex string."""
    return f"{int(phash_int) & ((1 << 64) - 1):016x}"


def _parse_phash(value: int | str) -> int:
    """Parse an integer or hex-string pHash into a 64-bit integer."""
    if isinstance(value, int):
        return value
    return int(str(value).strip(), 16)


def hamming_distance(h1: int | str, h2: int | str) -> int:
    """Return Hamming distance between two 64-bit pHashes."""
    return (_parse_phash(h1) ^ _parse_phash(h2)).bit_count()


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two lat/lon coordinates."""
    r_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    return 2.0 * r_km * math.atan2(math.sqrt(a), math.sqrt(max(1.0 - a, 0.0)))


def _dms_to_decimal(dms: Any, ref: str) -> float | None:
    """Convert EXIF GPS DMS tuple/rational values into signed decimal degrees."""
    try:
        vals = [float(x.numerator) / float(x.denominator) if hasattr(x, "numerator") else float(x) for x in dms]
        if len(vals) != 3:
            return None
        dec = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
        if str(ref).upper() in ("S", "W"):
            dec = -dec
        return dec
    except Exception:
        return None


def extract_exif_metadata(media_path: str | Path) -> dict[str, Any]:
    """Extract camera/software EXIF tags, GPS coordinates, and capture timestamp if present."""
    path = Path(media_path)
    meta: dict[str, Any] = {
        "has_exif": False,
        "software": None,
        "suspicious_software": False,
        "camera_make": None,
        "camera_model": None,
        "gps_lat": None,
        "gps_lon": None,
        "exif_datetime": None,
    }
    if path.suffix.lower() in VIDEO_EXTENSIONS:
        return meta

    try:
        with Image.open(path) as img:
            raw_exif = img.getexif()
            if not raw_exif:
                return meta
            meta["has_exif"] = True
            named = {_EXIF_TAG_MAP.get(k, str(k)): v for k, v in raw_exif.items()}

            software = str(named.get("Software", "") or "").strip()
            if software:
                meta["software"] = software
                lower_sw = software.lower()
                meta["suspicious_software"] = any(kw in lower_sw for kw in SUSPICIOUS_SOFTWARE_KEYWORDS)

            meta["camera_make"] = str(named.get("Make", "") or "").strip() or None
            meta["camera_model"] = str(named.get("Model", "") or "").strip() or None

            dt_str = named.get("DateTimeOriginal") or named.get("DateTime")
            if dt_str:
                try:
                    meta["exif_datetime"] = datetime.strptime(str(dt_str).strip(), "%Y:%m:%d %H:%M:%S").replace(
                        tzinfo=timezone.utc
                    )
                except ValueError:
                    pass

            gps_ifd = raw_exif.get_ifd(0x8825) if hasattr(raw_exif, "get_ifd") else named.get("GPSInfo")
            if isinstance(gps_ifd, dict) and gps_ifd:
                gps_named = {_GPS_TAG_MAP.get(k, str(k)): v for k, v in gps_ifd.items()}
                lat = _dms_to_decimal(gps_named.get("GPSLatitude"), gps_named.get("GPSLatitudeRef", "N"))
                lon = _dms_to_decimal(gps_named.get("GPSLongitude"), gps_named.get("GPSLongitudeRef", "E"))
                if lat is not None and lon is not None:
                    meta["gps_lat"] = lat
                    meta["gps_lon"] = lon
    except Exception:
        return meta
    return meta


def _decode_image_input(image_input: str | Path | bytes | bytearray) -> np.ndarray:
    """Decode an image file path or raw bytes into a BGR OpenCV ndarray."""
    if isinstance(image_input, (bytes, bytearray)):
        buf = np.frombuffer(bytes(image_input), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img
        with Image.open(io.BytesIO(bytes(image_input))) as pil_img:
            return cv2.cvtColor(np.asarray(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    path = Path(image_input)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        with Image.open(path) as pil_img:
            rgb = np.asarray(pil_img.convert("RGB"))
            img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return img


def load_media_frames(media_path: str | Path, max_frames: int = 3) -> tuple[list[np.ndarray], str]:
    """Load an image or sample up to `max_frames` evenly spaced keyframes from a video."""
    path = Path(media_path)
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    if path.suffix.lower() in VIDEO_EXTENSIONS:
        target_frames = max(1, min(int(max_frames), 3))
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video stream: {path}")
        try:
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            frames: list[np.ndarray] = []
            if 0 < frame_count <= 100000:
                indices = sorted(
                    {int(i) for i in np.linspace(0, max(frame_count - 1, 0), num=min(target_frames, frame_count))}
                )
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        frames.append(frame)
            if not frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                seq_frames: list[np.ndarray] = []
                while len(seq_frames) < 240:
                    ok, frame = cap.read()
                    if not ok or frame is None or frame.size == 0:
                        break
                    seq_frames.append(frame)
                if seq_frames:
                    sample_idx = sorted(
                        {
                            int(i)
                            for i in np.linspace(0, len(seq_frames) - 1, num=min(target_frames, len(seq_frames)))
                        }
                    )
                    frames = [seq_frames[i] for i in sample_idx]
            if not frames:
                raise ValueError(f"No readable frames in video: {path}")
            return frames, "video"
        finally:
            cap.release()

    return [_decode_image_input(path)], "image"


def compute_ssim(gray1: np.ndarray, gray2: np.ndarray) -> float:
    """Compute Gaussian-windowed Structural Similarity Index (SSIM) in [0, 1]."""
    g1 = cv2.resize(gray1, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float64)
    g2 = cv2.resize(gray2, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    ksize = (11, 11)
    sigma = 1.5

    mu1 = cv2.GaussianBlur(g1, ksize, sigma)
    mu2 = cv2.GaussianBlur(g2, ksize, sigma)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(g1 * g1, ksize, sigma) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(g2 * g2, ksize, sigma) - mu2_sq
    sigma12 = cv2.GaussianBlur(g1 * g2, ksize, sigma) - mu1_mu2

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.clip(ssim_map.mean(), 0.0, 1.0))


def compute_peripheral_ssim(gray1: np.ndarray, gray2: np.ndarray) -> float:
    """Compute SSIM over outer context frame (top, left, right borders) excluding road repair center."""
    g1 = cv2.resize(gray1, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float64)
    g2 = cv2.resize(gray2, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float64)

    # Compare top 35% + left 22% + right 22% context bands
    regions = [
        (g1[:90, :], g2[:90, :]),
        (g1[90:, :56], g2[90:, :56]),
        (g1[90:, -56:], g2[90:, -56:]),
    ]
    scores = []
    weights = []
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    for r1, r2 in regions:
        mu1 = cv2.GaussianBlur(r1, (9, 9), 1.5)
        mu2 = cv2.GaussianBlur(r2, (9, 9), 1.5)
        s1 = cv2.GaussianBlur(r1 * r1, (9, 9), 1.5) - mu1 * mu1
        s2 = cv2.GaussianBlur(r2 * r2, (9, 9), 1.5) - mu2 * mu2
        s12 = cv2.GaussianBlur(r1 * r2, (9, 9), 1.5) - mu1 * mu2
        val = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / np.maximum((mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2), 1e-12)
        scores.append(float(np.clip(val.mean(), 0.0, 1.0)))
        weights.append(r1.size)
    return float(np.average(scores, weights=weights))


def compute_orb_similarity(gray1: np.ndarray, gray2: np.ndarray) -> float:
    """Compute ORB keypoint match score between two scenes using Lowe's ratio test."""
    g1 = cv2.resize(gray1, (256, 256), interpolation=cv2.INTER_AREA)
    g2 = cv2.resize(gray2, (256, 256), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(g1, None)
    kp2, des2 = orb.detectAndCompute(g2, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return 0.0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn_matches = matcher.knnMatch(des1, des2, k=2)
    good = []
    for pair in knn_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.78 * n.distance:
                good.append(m)

    denom = max(min(len(kp1), len(kp2)), 1)
    return float(np.clip((len(good) / denom) * 2.5, 0.0, 1.0))


def _parse_datetime_utc(value: datetime | str | None) -> datetime | None:
    """Parse an ISO timestamp string or datetime into timezone-aware UTC datetime."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip().replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
    else:
        dt = value
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@lru_cache(maxsize=2)
def load_forensics_model(model_path: str | Path = DEFAULT_FORENSICS_MODEL_PATH) -> dict[str, Any]:
    """Load and cache Engine B media forensics & civic relevance bundle."""
    return joblib.load(Path(model_path))


@lru_cache(maxsize=2)
def load_resolution_model(model_path: str | Path = DEFAULT_RESOLUTION_MODEL_PATH) -> dict[str, Any]:
    """Load and cache Engine C officer resolution verifier bundle."""
    return joblib.load(Path(model_path))


@lru_cache(maxsize=2)
def load_civic_vision_model(model_path: str | Path = DEFAULT_CIVIC_VISION_MODEL_PATH) -> dict[str, Any] | None:
    """Load and cache the multi-class civic visual category classifier if present."""
    path = Path(model_path)
    if not path.exists():
        return None
    return joblib.load(path)


def _gradient_orientation_hist(gray: np.ndarray, bins: int = 8) -> np.ndarray:
    """Compute magnitude-weighted gradient orientation histogram (HOG-style)."""
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx**2 + gy**2)
    ang = (np.arctan2(gy, gx) + np.pi) * (bins / (2.0 * np.pi))
    bin_idx = np.clip(ang.astype(np.int32), 0, bins - 1)
    hist = np.bincount(bin_idx.ravel(), weights=mag.ravel(), minlength=bins).astype(np.float32)
    total = float(hist.sum())
    return hist / total if total > 1e-6 else hist


def extract_multiscale_vision_features(image_bgr: np.ndarray) -> np.ndarray:
    """Extract multi-scale color, spatial, edge-gradient, and texture descriptors for 5-class vision."""
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Empty image provided for multi-scale vision feature extraction.")

    img128 = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    img64 = cv2.resize(image_bgr, (64, 64), interpolation=cv2.INTER_AREA)

    hsv128 = cv2.cvtColor(img128, cv2.COLOR_BGR2HSV)
    lab128 = cv2.cvtColor(img128, cv2.COLOR_BGR2LAB)
    gray128 = cv2.cvtColor(img128, cv2.COLOR_BGR2GRAY)
    gray64 = cv2.cvtColor(img64, cv2.COLOR_BGR2GRAY)

    # 1. Global HSV histogram (32 dims) + LAB stats (6 dims) + BGR stats (6 dims)
    global_hsv = _normalized_hsv_hist(hsv128, 16, 8, 8)
    lab_stats = np.array(
        [float(lab128[:, :, c].mean()) for c in range(3)]
        + [float(lab128[:, :, c].std()) for c in range(3)],
        dtype=np.float32,
    )
    bgr_stats = np.array(
        [float(img128[:, :, c].mean()) for c in range(3)]
        + [float(img128[:, :, c].std()) for c in range(3)],
        dtype=np.float32,
    )

    # 2. 2x2 Spatial Quadrant HSV (4 * 16 = 64 dims) + Quadrant Gradient Orientation (4 * 8 = 32 dims)
    quad_feats: list[np.ndarray] = []
    for r0, r1 in ((0, 64), (64, 128)):
        for c0, c1 in ((0, 64), (64, 128)):
            quad_feats.append(_normalized_hsv_hist(hsv128[r0:r1, c0:c1], 8, 4, 4))
            quad_feats.append(_gradient_orientation_hist(gray128[r0:r1, c0:c1], bins=8))

    # 3. Center vs border contrast (12 dims)
    center_bgr = img128[32:96, 32:96]
    border_mask = np.ones((128, 128), dtype=bool)
    border_mask[32:96, 32:96] = False
    border_bgr = img128[border_mask]
    center_border = np.array(
        [float(center_bgr[:, :, c].mean()) - float(border_bgr[:, c].mean()) for c in range(3)]
        + [float(center_bgr[:, :, c].std()) for c in range(3)]
        + [float(border_bgr[:, c].std()) for c in range(3)],
        dtype=np.float32,
    )

    # 4. Multi-scale HOG & Edge-Gradient Descriptors
    hog128 = _gradient_orientation_hist(gray128, bins=8)
    hog64 = _gradient_orientation_hist(gray64, bins=8)
    edges128 = cv2.Canny(gray128, 70, 165)
    edges64 = cv2.Canny(gray64, 70, 165)
    edge_bands = np.array(
        [
            float(np.mean(edges128 > 0)),
            float(np.mean(edges64 > 0)),
            float(np.mean(edges128[:42, :] > 0)),
            float(np.mean(edges128[42:86, :] > 0)),
            float(np.mean(edges128[86:, :] > 0)),
            float(cv2.Laplacian(gray128, cv2.CV_32F, ksize=3).var()),
            float(cv2.Laplacian(gray64, cv2.CV_32F, ksize=3).var()),
        ],
        dtype=np.float32,
    )

    # 5. Semantic texture & color ratios (fire/electrical, water, road/asphalt, foliage, skin, roughness)
    h_ch, s_ch, v_ch = hsv128[:, :, 0], hsv128[:, :, 1], hsv128[:, :, 2]
    fire_warm = float(np.mean(((h_ch <= 24) | (h_ch >= 166)) & (s_ch >= 105) & (v_ch >= 135)))
    fire_core = float(np.mean((v_ch >= 235) & (s_ch <= 90)))
    water_hue = float(np.mean((h_ch >= 84) & (h_ch <= 132) & (s_ch >= 35) & (v_ch >= 40)))
    water_specular = float(np.mean((s_ch[64:, :] < 35) & (v_ch[64:, :] > 200)))
    asphalt_gray = float(np.mean((s_ch < 50) & (v_ch >= 25) & (v_ch <= 190)))
    dark_cavity = float(np.mean(v_ch[50:, :] < 58))
    lush_green = float(np.mean((h_ch >= 35) & (h_ch <= 85) & (s_ch >= 60)))
    skin_tone = float(np.mean(((h_ch <= 18) | (h_ch >= 165)) & (s_ch >= 45) & (s_ch <= 175) & (v_ch >= 85)))

    blocks = gray128.reshape(16, 8, 16, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    block_std_mean = float(blocks.std(axis=1).mean())
    block_std_p90 = float(np.percentile(blocks.std(axis=1), 90))
    grid_means = gray128.reshape(4, 32, 4, 32).transpose(0, 2, 1, 3).reshape(-1, 1024).mean(axis=1)
    grid_mean_std = float(np.std(grid_means))

    semantic = np.array(
        [
            fire_warm,
            fire_core,
            water_hue,
            water_specular,
            asphalt_gray,
            dark_cavity,
            lush_green,
            skin_tone,
            block_std_mean,
            block_std_p90,
            grid_mean_std,
            float(s_ch.mean()),
            float(s_ch.std()),
        ],
        dtype=np.float32,
    )

    return np.concatenate(
        [global_hsv, lab_stats, bgr_stats, *quad_feats, center_border, hog128, hog64, edge_bands, semantic]
    ).astype(np.float32)


def detect_visual_civic_category(
    frames: list[np.ndarray],
    vision_bundle: dict[str, Any] | None = None,
) -> tuple[str, str | None, str, float, dict[str, float]]:
    """Classify civic issue category & department across frames using civic_vision_classifier."""
    if not frames:
        return "Road Pothole / Damaged Surface (road_pothole)", "Nagar Nigam (Urban Admin)", "road_pothole", 0.5, {}

    bundle = vision_bundle if vision_bundle is not None else load_civic_vision_model()
    if bundle is not None:
        clf = bundle["classifier"]
        classes = [str(c) for c in bundle.get("classes", clf.classes_)]
        feats = np.vstack([extract_multiscale_vision_features(f) for f in frames])
        probs_per_frame = clf.predict_proba(feats)
        mean_probs = np.mean(probs_per_frame, axis=0)
        class_probs = {cls: round(float(p), 4) for cls, p in zip(classes, mean_probs)}
        best_idx = int(np.argmax(mean_probs))
        best_cls = classes[best_idx]
        best_conf = float(mean_probs[best_idx])
        cat_label, suggested_dept = VISION_CLASS_METADATA.get(
            best_cls, (f"Civic Issue ({best_cls})", "Nagar Nigam (Urban Admin)")
        )
        return cat_label, suggested_dept, best_cls, best_conf, class_probs

    # Heuristic fallback if civic_vision_classifier.joblib is absent
    mid = frames[len(frames) // 2]
    resized = cv2.resize(mid, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    water_hue_ratio = float(np.mean((h_ch >= 85) & (h_ch <= 132) & (s_ch >= 38) & (v_ch >= 45)))
    if water_hue_ratio >= 0.16:
        return VISION_CLASS_METADATA["water_leak"][0], "PHE - Water Supply", "water_leak", 0.70, {"water_leak": 0.70}
    return VISION_CLASS_METADATA["road_pothole"][0], "Nagar Nigam (Urban Admin)", "road_pothole", 0.70, {"road_pothole": 0.70}


def _reject_media(
    status: str,
    reason: str,
    media_type: str,
    phash_int: int,
    civic_score: float,
    fake_probability: float,
    distance_km: float | None,
    age_days: float | None,
    matched_duplicate_distance: int | None,
    exif: dict[str, Any],
    layer_results: dict[str, Any],
    detected_visual_category: str = "Rejected / Non-Civic",
    suggested_department: str | None = None,
    detected_visual_class: str = "irrelevant",
    visual_confidence: float = 0.0,
    visual_class_probabilities: dict[str, float] | None = None,
) -> dict[str, Any]:
    return {
        "is_valid": False,
        "status": status,
        "reason": reason,
        "media_type": media_type,
        "phash": phash_to_hex(phash_int),
        "phash_int": phash_int,
        "civic_score": round(civic_score, 4),
        "fake_probability": round(fake_probability, 4),
        "distance_km": round(distance_km, 3) if distance_km is not None else None,
        "age_days": round(age_days, 3) if age_days is not None else None,
        "matched_duplicate_distance": matched_duplicate_distance,
        "detected_visual_category": detected_visual_category,
        "detected_visual_class": detected_visual_class,
        "suggested_department": suggested_department,
        "visual_confidence": round(visual_confidence, 4),
        "visual_class_probabilities": visual_class_probabilities or {},
        "exif": exif,
        "layer_results": layer_results,
    }


@lru_cache(maxsize=1)
def _load_haar_face_cascade() -> Any | None:
    """Return cached OpenCV Haar frontal-face cascade when available in the OpenCV build."""
    cls_factory = getattr(cv2, "CascadeClassifier", None)
    data_mod = getattr(cv2, "data", None)
    if cls_factory is None or data_mod is None or not hasattr(data_mod, "haarcascades"):
        return None
    xml_path = Path(data_mod.haarcascades) / "haarcascade_frontalface_default.xml"
    if not xml_path.exists():
        return None
    cascade = cls_factory(str(xml_path))
    return None if cascade.empty() else cascade


def _detect_face_area_ratio(
    frames: list[np.ndarray], visual_class: str = "", visual_conf: float = 0.0
) -> tuple[bool, float]:
    """Run Haar frontal-face cascade + upper-body/selfie skin-tone heuristics across frames."""
    cascade = _load_haar_face_cascade()
    face_detected = False
    best_ratio = 0.0

    for frame in frames:
        if frame is None or frame.size == 0:
            continue
        h_orig, w_orig = frame.shape[:2]

        # 1. OpenCV Haar Frontal Face Cascade
        if cascade is not None:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=4, minSize=(32, 32))
            if len(faces) > 0:
                face_detected = True
                for (_, _, fw, fh) in faces:
                    best_ratio = max(best_ratio, float(fw * fh) / float(max(1, w_orig * h_orig)))

        # 2. Upper-body / Selfie skin-tone & portrait-aspect heuristic
        # Avoid false-positive face flags on bona-fide high-confidence orange fire/electrical images unless Haar triggered.
        if visual_class == "fire_electrical" and visual_conf >= 0.85:
            continue

        small = cv2.resize(frame, (160, 160), interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        gray_sm = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        y_ch, cr_ch, cb_ch = ycrcb[:, :, 0], ycrcb[:, :, 1], ycrcb[:, :, 2]
        h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

        skin_mask = (
            (y_ch > 55)
            & (cr_ch >= 133)
            & (cr_ch <= 178)
            & (cb_ch >= 75)
            & (cb_ch <= 132)
            & ((cr_ch.astype(np.int16) - cb_ch.astype(np.int16)) >= 8)
            & ((h_ch <= 24) | (h_ch >= 168))
            & (s_ch >= 30)
            & (s_ch <= 175)
            & (v_ch >= 65)
        ).astype(np.uint8) * 255
        skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        edges_sm = cv2.Canny(gray_sm, 70, 150) > 0
        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(skin_mask)

        for i in range(1, num_labels):
            x, yy, bw, bh, area = stats[i]
            ratio = float(area) / 25600.0
            if not (0.04 <= ratio <= 0.65):
                continue
            cx, cy = centroids[i]
            # Portraits / selfies center head in middle/upper frame
            if not (24 <= cx <= 136 and 14 <= cy <= 132):
                continue
            aspect = float(bw) / float(max(1, bh))
            fill = float(area) / float(max(1, bw * bh))
            if not (0.45 <= aspect <= 1.55) or fill < 0.45:
                continue
            roi_edges = float(np.mean(edges_sm[yy : yy + bh, x : x + bw]))
            roi_std = float(np.std(gray_sm[yy : yy + bh, x : x + bw]))
            cr_cb_diff = float(np.mean(cr_ch[yy : yy + bh, x : x + bw].astype(np.float32) - cb_ch[yy : yy + bh, x : x + bw].astype(np.float32)))
            if roi_edges < 0.16 and roi_std < 55.0 and cr_cb_diff >= 9.0:
                best_ratio = max(best_ratio, ratio)
                if ratio >= 0.06:
                    face_detected = True

    return face_detected, round(best_ratio, 4)


def verify_citizen_media(
    media_path: str | Path | bytes | bytearray,
    ward_lat: float | None = None,
    ward_lon: float | None = None,
    claimed_lat: float | None = None,
    claimed_lon: float | None = None,
    captured_at: datetime | str | None = None,
    reference_time: datetime | None = None,
    existing_phashes: Iterable[int | str] | None = None,
    max_distance_km: float = 5.0,
    max_age_days: float = 7.0,
    phash_threshold: int = 8,
    forensics_bundle: dict[str, Any] | None = None,
    vision_bundle: dict[str, Any] | None = None,
    keyframe_image: str | Path | bytes | bytearray | None = None,
) -> dict[str, Any]:
    """Run 4-layer verification on citizen-uploaded images or videos.

    Layers:
      1. Multi-class civic vision & relevance check (rejects non-civic/face/selfie media)
      2. AI/fake/edited/screenshot detection (CIFAKE classifier + EXIF Software checks)
      3. GPS ward geo-fence (<= 5.0 km) and timestamp freshness (<= 7 days)
      4. Cross-complaint duplicate detection via 64-bit pHash Hamming distance
    """
    bundle = forensics_bundle or load_forensics_model()
    v_bundle = vision_bundle if vision_bundle is not None else load_civic_vision_model()

    temp_video_path: Path | None = None
    try:
        if isinstance(media_path, (bytes, bytearray)):
            tmp = tempfile.NamedTemporaryFile(suffix=".webm", delete=False)
            tmp.write(bytes(media_path))
            tmp.close()
            temp_video_path = Path(tmp.name)
            actual_media_path = temp_video_path
        else:
            actual_media_path = Path(media_path)

        is_video_ext = actual_media_path.suffix.lower() in VIDEO_EXTENSIONS
        exif = extract_exif_metadata(actual_media_path)

        keyframe_frames: list[np.ndarray] = []
        if keyframe_image is not None:
            try:
                keyframe_frames = [_decode_image_input(keyframe_image)]
            except Exception:
                keyframe_frames = []

        frames: list[np.ndarray] = []
        media_type = "video" if is_video_ext else "image"
        decode_error: Exception | None = None
        try:
            frames, media_type = load_media_frames(actual_media_path, max_frames=3 if is_video_ext else 5)
        except Exception as exc:
            decode_error = exc
            if is_video_ext and keyframe_frames:
                frames = keyframe_frames
                media_type = "video"
            else:
                return _reject_media(
                    status="REJECTED_UNREADABLE_MEDIA",
                    reason=f"Could not decode media file: {decode_error}",
                    media_type="unknown",
                    phash_int=0,
                    civic_score=0.0,
                    fake_probability=1.0,
                    distance_km=None,
                    age_days=None,
                    matched_duplicate_distance=None,
                    exif=exif,
                    layer_results={"decode": {"passed": False, "error": str(decode_error)}},
                )
    finally:
        if temp_video_path is not None:
            temp_video_path.unlink(missing_ok=True)

    inspection_frames = keyframe_frames if decode_error is not None else (frames + keyframe_frames)
    mid_frame = frames[len(frames) // 2]
    phash_int = compute_phash(mid_frame)
    visual_category, suggested_dept, visual_class, visual_conf, visual_probs = detect_visual_civic_category(
        inspection_frames, vision_bundle=v_bundle
    )

    # Layer 1: Civic Relevance, Frontal-Face / Selfie Guard & Multi-Class Civic Vision Check
    civic_clf = bundle["civic_classifier"]
    civic_threshold = float(bundle.get("civic_threshold", 0.35))
    civic_feats = np.vstack([extract_civic_visual_features(f) for f in inspection_frames])
    civic_probs = civic_clf.predict_proba(civic_feats)[:, 1]
    civic_score = float(np.mean(civic_probs))
    face_detected, face_area_ratio = _detect_face_area_ratio(
        inspection_frames, visual_class=visual_class, visual_conf=visual_conf
    )
    is_flat_blank = float(np.std(mid_frame)) < 4.0

    civic_classes = ("road_pothole", "water_leak", "fire_electrical", "garbage")
    max_civic_prob = max((float(visual_probs.get(c, 0.0)) for c in civic_classes), default=0.0)
    total_civic_prob = sum(float(visual_probs.get(c, 0.0)) for c in civic_classes)
    irrelevant_prob = float(visual_probs.get("irrelevant", 0.0))
    civic_confidence_ok = (max_civic_prob >= 0.55) or (total_civic_prob >= 0.68 and irrelevant_prob <= 0.18)

    if v_bundle is not None:
        layer1_passed = (
            (not face_detected)
            and (face_area_ratio <= 0.08)
            and (not is_flat_blank)
            and (visual_class != "irrelevant")
            and civic_confidence_ok
        )
    else:
        layer1_passed = (not face_detected) and (face_area_ratio <= 0.08) and (not is_flat_blank) and (civic_score >= civic_threshold)

    # Layer 2: AI / Edited / Screenshot Forensics
    forensic_clf = bundle["forensics_classifier"]
    fake_threshold = float(bundle.get("fake_threshold", 0.60))
    forensic_feats = np.vstack([extract_forensic_features(f) for f in inspection_frames])
    fake_probs = forensic_clf.predict_proba(forensic_feats)[:, 1]
    fake_probability = float(np.mean(fake_probs))

    layer_results: dict[str, Any] = {
        "layer1_civic_relevance": {
            "passed": layer1_passed,
            "civic_score": round(civic_score, 4),
            "detected_visual_class": visual_class,
            "visual_confidence": round(visual_conf, 4),
            "max_civic_confidence": round(max_civic_prob, 4),
            "face_detected": face_detected,
            "face_area_ratio": face_area_ratio,
            "keyframe_fallback_used": bool(decode_error is not None and keyframe_frames),
        },
        "layer2_forensics": {
            "passed": (not exif["suspicious_software"]) and (fake_probability < fake_threshold),
            "fake_probability": round(fake_probability, 4),
            "suspicious_software": exif["suspicious_software"],
        },
        "layer3_geofence_freshness": {"passed": True},
        "layer4_duplicate_phash": {"passed": True},
    }

    if face_detected or face_area_ratio > 0.08:
        return _reject_media(
            status="REJECTED_IRRELEVANT_MEDIA",
            reason=(
                "Rejected: Non-civic / selfie or animal detected (human face in frame). "
                "Please record a 5–10s live video of the actual civic issue (broken pipe, pothole, garbage, or electrical hazard)."
            ),
            media_type=media_type,
            phash_int=phash_int,
            civic_score=civic_score,
            fake_probability=fake_probability,
            distance_km=None,
            age_days=None,
            matched_duplicate_distance=None,
            exif=exif,
            layer_results=layer_results,
            detected_visual_category=visual_category,
            suggested_department=None,
            detected_visual_class="irrelevant",
            visual_confidence=visual_conf,
            visual_class_probabilities=visual_probs,
        )

    if not layer1_passed:
        return _reject_media(
            status="REJECTED_IRRELEVANT_MEDIA",
            reason=(
                "Rejected: Non-civic / selfie or animal detected. "
                "Please record a 5–10s live video of the actual civic issue (broken pipe, pothole, garbage, or electrical hazard)."
            ),
            media_type=media_type,
            phash_int=phash_int,
            civic_score=civic_score,
            fake_probability=fake_probability,
            distance_km=None,
            age_days=None,
            matched_duplicate_distance=None,
            exif=exif,
            layer_results=layer_results,
            detected_visual_category=visual_category,
            suggested_department=None,
            detected_visual_class=visual_class,
            visual_confidence=visual_conf,
            visual_class_probabilities=visual_probs,
        )

    if exif["suspicious_software"] or fake_probability >= fake_threshold:
        reason = (
            f"Suspicious editing/AI software tag detected in EXIF ({exif['software']})."
            if exif["suspicious_software"]
            else f"AI-generated or manipulated media suspected (fake_prob={fake_probability:.3f} >= {fake_threshold:.2f})."
        )
        return _reject_media(
            status="REJECTED_FAKE_OR_EDITED",
            reason=reason,
            media_type=media_type,
            phash_int=phash_int,
            civic_score=civic_score,
            fake_probability=fake_probability,
            distance_km=None,
            age_days=None,
            matched_duplicate_distance=None,
            exif=exif,
            layer_results=layer_results,
        )

    # Layer 3: GPS Ward Geo-Fence (<= 5.0 km) & Timestamp Freshness (<= 7 days)
    distance_km: float | None = None
    age_days: float | None = None

    effective_lat = exif["gps_lat"] if exif["gps_lat"] is not None else claimed_lat
    effective_lon = exif["gps_lon"] if exif["gps_lon"] is not None else claimed_lon
    if ward_lat is not None and ward_lon is not None and effective_lat is not None and effective_lon is not None:
        distance_km = haversine_km(ward_lat, ward_lon, effective_lat, effective_lon)
        if distance_km > max_distance_km:
            layer_results["layer3_geofence_freshness"] = {
                "passed": False,
                "distance_km": round(distance_km, 3),
                "max_distance_km": max_distance_km,
            }
            return _reject_media(
                status="REJECTED_LOCATION_OR_DATE_MISMATCH",
                reason=f"Media GPS location is {distance_km:.2f} km from assigned ward (limit {max_distance_km:.1f} km).",
                media_type=media_type,
                phash_int=phash_int,
                civic_score=civic_score,
                fake_probability=fake_probability,
                distance_km=distance_km,
                age_days=age_days,
                matched_duplicate_distance=None,
                exif=exif,
                layer_results=layer_results,
            )

    effective_ts = exif["exif_datetime"] or _parse_datetime_utc(captured_at)
    if effective_ts is not None:
        ref_dt = _parse_datetime_utc(reference_time) or datetime.now(timezone.utc)
        age_days = (ref_dt - effective_ts).total_seconds() / 86400.0
        if age_days > max_age_days or age_days < -1.0:
            layer_results["layer3_geofence_freshness"] = {
                "passed": False,
                "age_days": round(age_days, 3),
                "max_age_days": max_age_days,
            }
            return _reject_media(
                status="REJECTED_LOCATION_OR_DATE_MISMATCH",
                reason=f"Media timestamp age is {age_days:.2f} days (allowed <= {max_age_days:.1f} days).",
                media_type=media_type,
                phash_int=phash_int,
                civic_score=civic_score,
                fake_probability=fake_probability,
                distance_km=distance_km,
                age_days=age_days,
                matched_duplicate_distance=None,
                exif=exif,
                layer_results=layer_results,
            )

    layer_results["layer3_geofence_freshness"] = {
        "passed": True,
        "distance_km": round(distance_km, 3) if distance_km is not None else None,
        "age_days": round(age_days, 3) if age_days is not None else None,
    }

    # Layer 4: Cross-complaint 64-bit pHash Duplicate Check
    min_hamming: int | None = None
    if existing_phashes:
        distances = [hamming_distance(phash_int, prev) for prev in existing_phashes]
        if distances:
            min_hamming = min(distances)
            if min_hamming <= phash_threshold:
                layer_results["layer4_duplicate_phash"] = {
                    "passed": False,
                    "min_hamming_distance": min_hamming,
                    "threshold": phash_threshold,
                }
                return _reject_media(
                    status="REJECTED_DUPLICATE_MEDIA",
                    reason=f"Duplicate media detected (64-bit pHash Hamming distance {min_hamming} <= {phash_threshold}).",
                    media_type=media_type,
                    phash_int=phash_int,
                    civic_score=civic_score,
                    fake_probability=fake_probability,
                    distance_km=distance_km,
                    age_days=age_days,
                    matched_duplicate_distance=min_hamming,
                    exif=exif,
                    layer_results=layer_results,
                )

    layer_results["layer4_duplicate_phash"] = {"passed": True, "min_hamming_distance": min_hamming}
    return {
        "is_valid": True,
        "status": "VERIFIED",
        "reason": "Passed all 4 citizen media verification layers.",
        "media_type": media_type,
        "phash": phash_to_hex(phash_int),
        "phash_int": phash_int,
        "civic_score": round(civic_score, 4),
        "fake_probability": round(fake_probability, 4),
        "distance_km": round(distance_km, 3) if distance_km is not None else None,
        "age_days": round(age_days, 3) if age_days is not None else None,
        "matched_duplicate_distance": min_hamming,
        "detected_visual_category": visual_category,
        "detected_visual_class": visual_class,
        "suggested_department": suggested_dept,
        "visual_confidence": round(visual_conf, 4),
        "visual_class_probabilities": visual_probs,
        "exif": exif,
        "layer_results": layer_results,
    }


def verify_officer_resolution_media(
    before_media_path: str | Path,
    after_media_path: str | Path,
    resolution_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify officer Before-vs-After repair proof using damage classifier + SSIM + ORB matching."""
    bundle = resolution_bundle or load_resolution_model()
    surface_clf = bundle["surface_classifier"]
    repaired_threshold = float(bundle.get("repaired_threshold", 0.50))
    scene_sim_threshold = float(bundle.get("scene_similarity_threshold", 0.30))

    try:
        before_frames, _ = load_media_frames(before_media_path, max_frames=1)
        after_frames, _ = load_media_frames(after_media_path, max_frames=1)
    except Exception as exc:
        return {
            "is_verified": False,
            "status": "REJECTED_UNREADABLE_MEDIA",
            "reason": f"Could not load before/after media: {exc}",
            "before_damage_prob": 0.0,
            "after_repaired_prob": 0.0,
            "after_damage_prob": 1.0,
            "ssim_score": 0.0,
            "peripheral_ssim": 0.0,
            "orb_similarity": 0.0,
            "scene_similarity": 0.0,
            "phash_distance": 64,
            "confidence": 0.0,
        }

    before_img = before_frames[0]
    after_img = after_frames[0]

    before_feats = extract_surface_damage_features(before_img).reshape(1, -1)
    after_feats = extract_surface_damage_features(after_img).reshape(1, -1)

    # Class 1 = damaged/pothole, Class 0 = normal/repaired
    before_probs = surface_clf.predict_proba(before_feats)[0]
    after_probs = surface_clf.predict_proba(after_feats)[0]
    before_damage_prob = float(before_probs[1])
    after_damage_prob = float(after_probs[1])
    after_repaired_prob = float(after_probs[0])

    gray_before = cv2.cvtColor(before_img, cv2.COLOR_BGR2GRAY)
    gray_after = cv2.cvtColor(after_img, cv2.COLOR_BGR2GRAY)
    ssim_score = compute_ssim(gray_before, gray_after)
    peripheral_ssim = compute_peripheral_ssim(gray_before, gray_after)
    orb_similarity = compute_orb_similarity(gray_before, gray_after)
    phash_dist = hamming_distance(compute_phash(before_img), compute_phash(after_img))

    scene_similarity = float(
        0.45 * peripheral_ssim + 0.30 * ssim_score + 0.25 * orb_similarity
    )

    metrics_payload = {
        "before_damage_prob": round(before_damage_prob, 4),
        "after_repaired_prob": round(after_repaired_prob, 4),
        "after_damage_prob": round(after_damage_prob, 4),
        "ssim_score": round(ssim_score, 4),
        "peripheral_ssim": round(peripheral_ssim, 4),
        "orb_similarity": round(orb_similarity, 4),
        "scene_similarity": round(scene_similarity, 4),
        "phash_distance": int(phash_dist),
    }

    if phash_dist <= 2 and ssim_score >= 0.96:
        return {
            "is_verified": False,
            "status": "REJECTED_IDENTICAL_BEFORE_AFTER",
            "reason": "After photo is identical or near-identical to the before photo.",
            "confidence": round(1.0 - ssim_score, 4),
            **metrics_payload,
        }

    if after_repaired_prob < repaired_threshold:
        return {
            "is_verified": False,
            "status": "REJECTED_STILL_DAMAGED",
            "reason": f"After photo still exhibits road/surface damage (repaired_prob={after_repaired_prob:.3f} < {repaired_threshold:.2f}).",
            "confidence": round(after_repaired_prob, 4),
            **metrics_payload,
        }

    if scene_similarity < scene_sim_threshold and orb_similarity < 0.20:
        return {
            "is_verified": False,
            "status": "REJECTED_UNRELATED_SCENE",
            "reason": (
                f"After photo structural context does not match the before scene "
                f"(scene_similarity={scene_similarity:.3f}, orb={orb_similarity:.3f})."
            ),
            "confidence": round(scene_similarity, 4),
            **metrics_payload,
        }

    confidence = float(np.clip(0.60 * after_repaired_prob + 0.40 * scene_similarity, 0.0, 1.0))
    return {
        "is_verified": True,
        "status": "VERIFIED_REPAIRED",
        "reason": "Scene structure matches the original complaint location and surface damage is resolved.",
        "confidence": round(confidence, 4),
        **metrics_payload,
    }

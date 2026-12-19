"""
Core Module — Tugas CPMK 4 (Computational Photography)
Track M: Image Matting & Compositing
Nama : Shabrina Sarayati
NRP  : 5054241009 (D3=0, D2=0, D1=9)
  - Matting      : Closed-Form Matting (pymatting) dengan trimap
  - Blending 1   : Alpha Blending (feathering) — baseline
  - Blending 2   : Laplacian Pyramid Blending — implementasi sendiri
  - Harmonization: Pencocokan mean & standar deviasi per kanal warna CIE Lab
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from pymatting import estimate_alpha_cf, estimate_foreground_ml
from pymatting.preconditioner.ichol import ichol
from pymatting.preconditioner.jacobi import jacobi
from scipy.ndimage import distance_transform_edt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


# ---------------------------------------------------------------------------
# 1. Util I/O & EXIF
# ---------------------------------------------------------------------------
def load_rgb(path: str, max_side: Optional[int] = None) -> np.ndarray:
    """Membaca gambar sebagai float64 RGB pada rentang [0, 1]."""
    img_bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise FileNotFoundError(f"Gambar tidak ditemukan: {path}")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    if max_side is not None:
        h, w = img_rgb.shape[:2]
        scale = min(1.0, max_side / float(max(h, w)))
        if scale < 1.0:
            new_w, new_h = int(round(w * scale)), int(round(h * scale))
            img_rgb = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img_rgb.astype(np.float64) / 255.0


def save_rgb(path: str, img_rgb: np.ndarray) -> None:
    """Menyimpan gambar float [0, 1] RGB ke file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img_u8 = np.clip(img_rgb * 255.0, 0, 255).astype(np.uint8)
    cv2.imwrite(path, cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR))


def load_trimap(path: str, target_shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """Membaca trimap grayscale float64 pada rentang [0, 1] (0=BG, 0.5=Unknown, 1=FG)."""
    tri = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if tri is None:
        raise FileNotFoundError(f"Trimap tidak ditemukan: {path}")
    if target_shape is not None and tri.shape[:2] != target_shape:
        tri = cv2.resize(tri, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_NEAREST)
    # Kuantisasi tegas ke {0, 0.5, 1.0} agar aman dari artefak kompresi
    out = np.full(tri.shape, 0.5, dtype=np.float64)
    out[tri <= 40] = 0.0
    out[tri >= 215] = 1.0
    return out


def inspect_exif_folder(raw_dir: str) -> List[Dict]:
    """Memeriksa resolusi dan keberadaan EXIF pada seluruh foto di data/raw/."""
    rows = []
    for fname in sorted(os.listdir(raw_dir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        fpath = os.path.join(raw_dir, fname)
        with Image.open(fpath) as im:
            exif = im.getexif()
            rows.append({
                "file": fname,
                "width": im.width,
                "height": im.height,
                "exif_tags": len(exif),
                "camera_make": exif.get(271, "-"),
                "camera_model": exif.get(272, "-"),
                "datetime": exif.get(306, "-"),
            })
    return rows


# ---------------------------------------------------------------------------
# 2. Helper Pembuatan Trimap Awal (Berbasis GrabCut + Morfologi)
# ---------------------------------------------------------------------------
def generate_initial_trimap(
    img_rgb: np.ndarray,
    rect_rel: Tuple[float, float, float, float] = (0.20, 0.08, 0.60, 0.84),
    erode_px: int = 12,
    dilate_px: int = 18,
    grabcut_iters: int = 5,
) -> np.ndarray:
    """
    Membuat trimap awal (0=BG pasti, 128=Unknown, 255=FG pasti) dalam uint8.
    rect_rel = (x_rel, y_rel, w_rel, h_rel) relatif terhadap ukuran gambar.
    Trimap ini dapat disempurnakan secara manual (misal di Photopea/GIMP).
    """
    h, w = img_rgb.shape[:2]
    img_u8 = np.clip(img_rgb * 255.0, 0, 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

    x = int(rect_rel[0] * w)
    y = int(rect_rel[1] * h)
    rw = int(rect_rel[2] * w)
    rh = int(rect_rel[3] * h)

    mask = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, mask, (x, y, rw, rh), bgd_model, fgd_model, grabcut_iters, cv2.GC_INIT_WITH_RECT)

    fg_bin = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

    # Ambil komponen terkoneksi terbesar agar noise latar tidak ikut masuk
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
    if num_labels > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        fg_bin = (labels == largest).astype(np.uint8)

    # Tutup lubang kecil di dalam objek (misal mata/hidung gelap pada boneka)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fg_bin = cv2.morphologyEx(fg_bin, cv2.MORPH_CLOSE, k_close)
    flood = fg_bin.copy()
    h_pad, w_pad = h + 2, w + 2
    cv2.floodFill(flood, np.zeros((h_pad, w_pad), np.uint8), (0, 0), 1)
    holes = (1 - flood)
    fg_bin = np.clip(fg_bin | holes, 0, 1).astype(np.uint8)

    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))

    sure_fg = cv2.erode(fg_bin, k_erode)
    sure_fg_plus_unk = cv2.dilate(fg_bin, k_dilate)

    trimap = np.zeros((h, w), dtype=np.uint8)
    trimap[sure_fg_plus_unk == 1] = 128  # Unknown band (tepi objek)
    trimap[sure_fg == 1] = 255           # Sure Foreground
    return trimap


# ---------------------------------------------------------------------------
# 3. Closed-Form Matting (D3 = 0 -> D3 mod 2 = 0)
# ---------------------------------------------------------------------------
def extract_alpha_closed_form(
    img_rgb: np.ndarray,
    trimap: np.ndarray,
    estimate_fg: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Menghitung alpha matte menggunakan Closed-Form Matting (Levin et al., 2008)
    melalui pustaka pymatting.

    Returns:
        alpha   : float64 (H, W) dalam [0, 1]
        fg_est  : float64 (H, W, 3) estimasi warna foreground bersih (atau img_rgb)
        elapsed : waktu proses dalam detik
    """
    t0 = time.perf_counter()
    # Gunakan ichol dengan batas max_nnz hemat memori (~76 MB) agar aman di RAM terbatas
    try:
        alpha = estimate_alpha_cf(
            img_rgb, trimap, preconditioner=lambda A: ichol(A, max_nnz=int(10e6))
        )
    except MemoryError:
        alpha = estimate_alpha_cf(img_rgb, trimap, preconditioner=jacobi)
    alpha = np.clip(alpha, 0.0, 1.0)
    if estimate_fg:
        fg_est = estimate_foreground_ml(img_rgb, alpha)
        fg_est = np.clip(fg_est, 0.0, 1.0)
    else:
        fg_est = img_rgb.copy()
    elapsed = time.perf_counter() - t0
    return alpha, fg_est, elapsed


# ---------------------------------------------------------------------------
# 4. Penempatan Objek FG pada Kanvas BG
# ---------------------------------------------------------------------------
def place_foreground_on_canvas(
    fg_rgb: np.ndarray,
    alpha: np.ndarray,
    bg_shape: Tuple[int, int],
    scale: float = 0.55,
    center_rel: Tuple[float, float] = (0.50, 0.55),
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Memotong bounding box objek FG berdasarkan alpha, lalu menempatkannya
    pada kanvas seukuran BG di posisi center_rel=(cx, cy) dengan skala tinggi=scale*H_bg.
    """
    bh, bw = bg_shape
    ys, xs = np.where(alpha > 0.05)
    if len(ys) == 0:
        return np.zeros((bh, bw, 3), dtype=np.float64), np.zeros((bh, bw), dtype=np.float64)

    y0, y1 = max(0, int(ys.min()) - 4), min(fg_rgb.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 4), min(fg_rgb.shape[1], int(xs.max()) + 5)

    fg_crop = fg_rgb[y0:y1, x0:x1]
    a_crop = alpha[y0:y1, x0:x1]

    ch, cw = fg_crop.shape[:2]
    target_h = max(8, int(round(bh * scale)))
    target_w = max(8, int(round(cw * (target_h / float(ch)))))

    fg_res = cv2.resize(fg_crop, (target_w, target_h), interpolation=cv2.INTER_AREA)
    a_res = cv2.resize(a_crop, (target_w, target_h), interpolation=cv2.INTER_AREA)

    cx = int(round(center_rel[0] * bw))
    cy = int(round(center_rel[1] * bh))
    top = cy - target_h // 2
    left = cx - target_w // 2

    canvas_fg = np.zeros((bh, bw, 3), dtype=np.float64)
    canvas_a = np.zeros((bh, bw), dtype=np.float64)

    # Clipping bila objek sedikit melewati tepi kanvas
    dst_y0, dst_y1 = max(0, top), min(bh, top + target_h)
    dst_x0, dst_x1 = max(0, left), min(bw, left + target_w)
    src_y0, src_y1 = dst_y0 - top, dst_y1 - top
    src_x0, src_x1 = dst_x0 - left, dst_x1 - left

    canvas_fg[dst_y0:dst_y1, dst_x0:dst_x1] = fg_res[src_y0:src_y1, src_x0:src_x1]
    canvas_a[dst_y0:dst_y1, dst_x0:dst_x1] = a_res[src_y0:src_y1, src_x0:src_x1]
    return canvas_fg, canvas_a


# ---------------------------------------------------------------------------
# 5. Color Harmonization — Pencocokan Mean & Std per Kanal CIE Lab
# ---------------------------------------------------------------------------
def rgb_to_lab_f64(img_rgb: np.ndarray) -> np.ndarray:
    """Konversi RGB float [0, 1] -> CIE Lab float64 (L: 0..100, a,b: -128..127)."""
    img_f32 = np.clip(img_rgb, 0.0, 1.0).astype(np.float32)
    return cv2.cvtColor(img_f32, cv2.COLOR_RGB2LAB).astype(np.float64)


def lab_to_rgb_f64(img_lab: np.ndarray) -> np.ndarray:
    """Konversi CIE Lab float64 -> RGB float64 [0, 1]."""
    lab_f32 = img_lab.astype(np.float32)
    lab_f32[:, :, 0] = np.clip(lab_f32[:, :, 0], 0.0, 100.0)
    lab_f32[:, :, 1] = np.clip(lab_f32[:, :, 1], -127.0, 127.0)
    lab_f32[:, :, 2] = np.clip(lab_f32[:, :, 2], -127.0, 127.0)
    return np.clip(cv2.cvtColor(lab_f32, cv2.COLOR_LAB2RGB).astype(np.float64), 0.0, 1.0)


def extend_fg_colors(fg_canvas: np.ndarray, alpha: np.ndarray, threshold: float = 0.25) -> np.ndarray:
    """
    Memperluas warna tepi foreground ke area kanvas kosong (alpha < threshold)
    menggunakan nearest-neighbor distance transform agar piksel hitam (0,0,0) di luar
    objek tidak ikut merembes (mencegah artefak halo pada harmonization & Laplacian Pyramid).
    """
    mask_empty = alpha < threshold
    if not np.any(~mask_empty) or not np.any(mask_empty):
        return fg_canvas.copy()
    _, indices = distance_transform_edt(mask_empty, return_indices=True)
    return fg_canvas[indices[0], indices[1]]


def harmonize_lab(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha: np.ndarray,
    strength: float = 0.75,
    chroma_scale: float = 0.35,
    use_local_bg: bool = True,
) -> np.ndarray:
    """
    Color Harmonization (Reinhard et al., 2001) pada ruang warna CIE Lab:
    menyamakan mean dan standar deviasi per kanal (L, a, b) dari area FG (alpha > 0.5)
    agar mengikuti statistik warna BG.

    - use_local_bg=True menghitung statistik BG di sekitar lokasi objek (locality property)
      sehingga pencahayaan lebih sesuai dengan area penempatan.
    - chroma_scale (default 0.35) meredam pergeseran kanal warna (a, b) agar warna asli objek
      cerah tidak berubah kusam/abu-abu saat BG bernuansa netral, sementara kanal kecerahan L
      mengikuti strength penuh.
    - Area di luar objek diperluas dari tepi FG agar tidak menimbulkan halo hitam/cyan.
    """
    fg_ext = extend_fg_colors(fg_canvas, alpha, threshold=0.25)
    fg_lab = rgb_to_lab_f64(fg_ext)
    bg_lab = rgb_to_lab_f64(bg_rgb)

    fg_mask = alpha > 0.5
    if fg_mask.sum() < 10:
        return fg_ext.copy()

    # Pilih area BG lokal di sekitar bounding box objek (ekspansi 1.5x) jika use_local_bg=True
    bg_mask = alpha < 0.05
    if use_local_bg:
        ys, xs = np.where(fg_mask)
        bh, bw = bg_rgb.shape[:2]
        h_obj, w_obj = int(ys.max() - ys.min()), int(xs.max() - xs.min())
        pad_y, pad_x = max(20, int(0.75 * h_obj)), max(20, int(0.75 * w_obj))
        y0, y1 = max(0, int(ys.min()) - pad_y), min(bh, int(ys.max()) + pad_y)
        x0, x1 = max(0, int(xs.min()) - pad_x), min(bw, int(xs.max()) + pad_x)
        local_region = np.zeros_like(bg_mask)
        local_region[y0:y1, x0:x1] = True
        local_bg_mask = local_region & bg_mask
        if local_bg_mask.sum() > 200:
            bg_mask = local_bg_mask

    out_lab = fg_lab.copy()
    ch_strengths = [strength, strength * chroma_scale, strength * chroma_scale]
    for ch in range(3):
        fg_vals = fg_lab[:, :, ch][fg_mask]
        bg_vals = bg_lab[:, :, ch][bg_mask]

        mu_fg, std_fg = float(np.mean(fg_vals)), float(np.std(fg_vals)) + 1e-6
        mu_bg, std_bg = float(np.mean(bg_vals)), float(np.std(bg_vals)) + 1e-6

        # Batasi rasio skala std agar tidak ekstrem pada BG monokrom/netral
        std_ratio = float(np.clip(std_bg / std_fg, 0.5, 1.5))
        matched = (fg_lab[:, :, ch] - mu_fg) * std_ratio + mu_bg
        w_ch = ch_strengths[ch]
        out_lab[:, :, ch] = (1.0 - w_ch) * fg_lab[:, :, ch] + w_ch * matched

    return lab_to_rgb_f64(out_lab)


def compute_lab_stats_diff(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha: np.ndarray,
) -> Dict[str, float]:
    """Menghitung selisih mean dan std per kanal Lab antara FG (alpha>0.5) dan BG."""
    fg_lab = rgb_to_lab_f64(fg_canvas)
    bg_lab = rgb_to_lab_f64(bg_rgb)
    fg_mask = alpha > 0.5

    stats: Dict[str, float] = {}
    names = ["L", "a", "b"]
    for idx, ch_name in enumerate(names):
        mu_fg = float(np.mean(fg_lab[:, :, idx][fg_mask]))
        std_fg = float(np.std(fg_lab[:, :, idx][fg_mask]))
        mu_bg = float(np.mean(bg_lab[:, :, idx]))
        std_bg = float(np.std(bg_lab[:, :, idx]))
        stats[f"d_mean_{ch_name}"] = abs(mu_fg - mu_bg)
        stats[f"d_std_{ch_name}"] = abs(std_fg - std_bg)
    return stats


# ---------------------------------------------------------------------------
# 6. Blending 1 (Baseline): Alpha Blending dengan Feathering
# ---------------------------------------------------------------------------
def alpha_blend_feather(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha: np.ndarray,
    feather_sigma: float = 1.5,
) -> np.ndarray:
    """
    Baseline Alpha Blending:
        C = alpha_f * FG + (1 - alpha_f) * BG
    dengan optional Gaussian feathering pada mask alpha dan perluasan warna tepi FG
    agar piksel kosong di luar mask tidak menciptakan pinggiran gelap.
    """
    fg_ext = extend_fg_colors(fg_canvas, alpha, threshold=0.25)
    if feather_sigma > 0.0:
        alpha_f = cv2.GaussianBlur(alpha, (0, 0), sigmaX=feather_sigma, sigmaY=feather_sigma)
    else:
        alpha_f = alpha
    alpha_3 = alpha_f[:, :, None]
    comp = alpha_3 * fg_ext + (1.0 - alpha_3) * bg_rgb
    return np.clip(comp, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 7. Blending 2 (Wajib D2 = 0): Laplacian Pyramid Blending (Implementasi Sendiri)
# ---------------------------------------------------------------------------
def build_gaussian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
    """Membangun Gaussian Pyramid dari resolusi asli (level 0) hingga level-1."""
    gp = [img.astype(np.float64)]
    for _ in range(levels - 1):
        gp.append(cv2.pyrDown(gp[-1]))
    return gp


def build_laplacian_pyramid(img: np.ndarray, levels: int) -> List[np.ndarray]:
    """
    Membangun Laplacian Pyramid (implementasi sendiri):
      L[i] = G[i] - upsample(G[i+1])  untuk i = 0 .. levels-2
      L[levels-1] = G[levels-1]       (residual frekuensi terendah)
    """
    gp = build_gaussian_pyramid(img, levels)
    lp: List[np.ndarray] = []
    for i in range(levels - 1):
        up = cv2.pyrUp(gp[i + 1], dstsize=(gp[i].shape[1], gp[i].shape[0]))
        lp.append(gp[i] - up)
    lp.append(gp[-1])
    return lp


def laplacian_pyramid_blend(
    fg_canvas: np.ndarray,
    bg_rgb: np.ndarray,
    alpha: np.ndarray,
    levels: int = 5,
) -> np.ndarray:
    """
    Laplacian Pyramid Blending (Burt & Adelson, 1983) — implementasi sendiri:
      1. Perluas warna tepi FG ke area luar mask agar kanvas kosong (0,0,0) tidak
         menimbulkan artefak halo gelap/terang pada level piramida kasar.
      2. Bangun Laplacian Pyramid untuk FG dan BG.
      3. Bangun Gaussian Pyramid untuk mask alpha.
      4. Gabungkan tiap level: L_blend[i] = G_a[i]*L_fg[i] + (1 - G_a[i])*L_bg[i].
      5. Rekonstruksi dari level teratas (kasar) ke level 0 (halus).
    """
    # Batasi level agar dimensi minimum pyramid tidak kurang dari 4 piksel
    max_levels = max(2, int(np.floor(np.log2(min(bg_rgb.shape[:2])))) - 2)
    levels = max(2, min(int(levels), max_levels))

    fg_ext = extend_fg_colors(fg_canvas, alpha, threshold=0.25)
    lp_fg = build_laplacian_pyramid(fg_ext, levels)
    lp_bg = build_laplacian_pyramid(bg_rgb, levels)
    gp_alpha = build_gaussian_pyramid(alpha, levels)

    lp_blend: List[np.ndarray] = []
    for l_fg, l_bg, g_a in zip(lp_fg, lp_bg, gp_alpha):
        a3 = np.clip(g_a, 0.0, 1.0)[:, :, None]
        lp_blend.append(a3 * l_fg + (1.0 - a3) * l_bg)

    # Rekonstruksi top-down
    reconstructed = lp_blend[-1]
    for i in range(levels - 2, -1, -1):
        up = cv2.pyrUp(reconstructed, dstsize=(lp_blend[i].shape[1], lp_blend[i].shape[0]))
        reconstructed = up + lp_blend[i]

    return np.clip(reconstructed, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 8. Metrik Evaluasi Kuantitatif
# ---------------------------------------------------------------------------
def compute_matte_metrics(
    pred_alpha: np.ndarray,
    gt_alpha: np.ndarray,
    trimap: np.ndarray,
) -> Dict[str, float]:
    """Menghitung SAD dan MSE alpha matte khusus pada wilayah unknown (trimap == 0.5)."""
    unk = np.abs(trimap - 0.5) < 0.2
    if unk.sum() == 0:
        unk = np.ones_like(pred_alpha, dtype=bool)
    diff = pred_alpha[unk] - gt_alpha[unk]
    sad = float(np.sum(np.abs(diff))) / 1000.0  # standar literature: SAD dalam ribuan piksel
    mse = float(np.mean(diff ** 2))
    return {"SAD_1e3": sad, "MSE": mse, "unknown_pixels": int(unk.sum())}


def compute_composite_metrics(
    pred_rgb: np.ndarray,
    gt_rgb: np.ndarray,
    lpips_fn=None,
) -> Dict[str, float]:
    """Menghitung PSNR, SSIM, dan LPIPS (opsional) antara citra komposit dan foto acuan."""
    if pred_rgb.shape != gt_rgb.shape:
        pred_rgb = cv2.resize(pred_rgb, (gt_rgb.shape[1], gt_rgb.shape[0]), interpolation=cv2.INTER_AREA)
    psnr = float(peak_signal_noise_ratio(gt_rgb, pred_rgb, data_range=1.0))
    ssim = float(structural_similarity(gt_rgb, pred_rgb, channel_axis=2, data_range=1.0))
    out = {"PSNR": psnr, "SSIM": ssim, "LPIPS": float("nan")}

    if lpips_fn is not None:
        import torch
        t_pred = torch.from_numpy(pred_rgb.transpose(2, 0, 1)).unsqueeze(0).float() * 2.0 - 1.0
        t_gt = torch.from_numpy(gt_rgb.transpose(2, 0, 1)).unsqueeze(0).float() * 2.0 - 1.0
        with torch.no_grad():
            out["LPIPS"] = float(lpips_fn(t_pred, t_gt).item())
    return out

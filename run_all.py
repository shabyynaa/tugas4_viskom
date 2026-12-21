"""
run_all.py — Skrip Reproducibility & Live Demo Unseen Input
Tugas CPMK 4 (Computational Photography) — Track M
Nama : Shabrina Sarayati
NRP  : 5054241009 (D3=0, D2=0, D1=9)

Cara pakai:
  1) Reproduksi semua eksperimen dari data/raw/:
       python run_all.py

  2) Live Demo Unseen Input (argumen path citra & trimap/mask baru):
       python run_all.py --demo ^
           --fg data/raw/fg_botol.jpg ^
           --trimap data/trimaps/fg_01_trimap.png ^
           --bg data/raw/bg_bangkuplaspen.jpg ^
           --levels 5 --feather 1.5 --harmonize 1.0 --scale 0.285 --cx 0.505 --cy 0.285
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from typing import Dict, List, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pymatting import estimate_alpha_knn
from pymatting.preconditioner.jacobi import jacobi

# Pastikan folder src dapat diimpor dari mana saja
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from matting_compositing import (
    alpha_blend_feather,
    compute_composite_metrics,
    compute_lab_stats_diff,
    compute_matte_metrics,
    extract_alpha_closed_form,
    generate_initial_trimap,
    harmonize_lab,
    inspect_exif_folder,
    laplacian_pyramid_blend,
    load_rgb,
    load_trimap,
    place_foreground_on_canvas,
    save_rgb,
)

# Seed acak tetap untuk reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Konfigurasi 5 Foreground & bounding box awal untuk trimap (x, y, w, h relatif)
FG_CONFIGS = [
    {"id": "fg_01", "file": "fg_botol.jpg",    "rect": (0.37, 0.11, 0.30, 0.80), "erode": 6, "dilate": 10},
    {"id": "fg_02", "file": "fg_boneka01.jpg", "rect": (0.26, 0.05, 0.50, 0.80), "erode": 6, "dilate": 11},
    {"id": "fg_03", "file": "fg_boneka02.jpg", "rect": (0.29, 0.06, 0.54, 0.84), "erode": 6, "dilate": 11},
    {"id": "fg_04", "file": "fg_botol02.jpg",  "rect": (0.37, 0.11, 0.30, 0.80), "erode": 6, "dilate": 10},
    {"id": "fg_05", "file": "fg_boneka03.jpg", "rect": (0.33, 0.15, 0.38, 0.76), "erode": 6, "dilate": 10},
]

# Pasangan eksperimen compositing (FG -> BG)
COMPOSITE_PAIRS = [
    {
        "name": "pair1_botol_to_bangku_GT",
        "fg_file": "fg_botol.jpg",
        "bg_file": "bg_bangkuplaspen.jpg",
        "gt_file": "gt_bangkubotol.jpg",
        "scale": 0.285,
        "center": (0.505, 0.278),
        "desc": "Botol rajut (kos) -> Bangku Plasa IF (dibandingkan dengan GT-1)",
    },
    {
        "name": "pair2_beruang_to_plasa_if",
        "fg_file": "fg_boneka01.jpg",
        "bg_file": "bg_plaspen.jpg",
        "gt_file": None,
        "scale": 0.33,
        "center": (0.36, 0.69),
        "desc": "Beruang berbulu (tepi halus #1, kos) -> Plasa IF (siang)",
    },
    {
        "name": "pair3_beruang2_to_gedung_if",
        "fg_file": "fg_boneka02.jpg",
        "bg_file": "bg_lapangan.jpg",
        "gt_file": None,
        "scale": 0.34,
        "center": (0.50, 0.68),
        "desc": "Beruang berbulu (tepi halus #2) -> Gedung IF",
    },
    {
        "name": "pair4_botol_redup_to_mejabelajar",
        "fg_file": "fg_botol02.jpg",
        "bg_file": "bg_05_mejabelajar.jpg",
        "gt_file": None,
        "scale": 0.56,
        "center": (0.50, 0.50),
        "desc": "Botol rajut (cahaya redup) -> Meja Belajar Kos",
    },
    {
        "name": "pair5_hellokitty_to_meja_redup",
        "fg_file": "fg_boneka03.jpg",
        "bg_file": "bg_05_mejabelajar.jpg",
        "gt_file": None,
        "scale": 0.48,
        "center": (0.50, 0.52),
        "desc": "Hello Kitty terang -> Meja kos redup (kasus warna putih & beda cahaya)",
    },
]


def get_lpips_model():
    """Memuat model LPIPS jika torch & lpips tersedia; jika tidak, kembalikan None."""
    try:
        import lpips
        import torch

        orig_load = torch.load

        def _compat_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return orig_load(*args, **kwargs)

        torch.load = _compat_load
        try:
            return lpips.LPIPS(net="alex")
        finally:
            torch.load = orig_load
    except Exception:
        return None


def save_comparison_grid(
    out_path: str,
    title: str,
    panels: List[tuple],
) -> None:
    """Menyimpan grid gambar berdampingan (label, img_rgb_atau_gray)."""
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.0))
    if n == 1:
        axes = [axes]
    for ax, (lbl, img) in zip(axes, panels):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        else:
            ax.imshow(np.clip(img, 0, 1))
        ax.set_title(lbl, fontsize=10)
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def crop_square(img: np.ndarray, cy: int, cx: int, size: int = 200) -> np.ndarray:
    """Memotong area persegi size x size di sekitar (cy, cx) dengan clipping aman."""
    h, w = img.shape[:2]
    half = size // 2
    y0 = max(0, min(h - size, cy - half))
    x0 = max(0, min(w - size, cx - half))
    return img[y0:y0 + size, x0:x0 + size]


def prepare_and_evaluate_gt_crops(
    raw_dir: str,
    tri_dir: str,
    gt_crop_dir: str,
    out_dir: str,
    max_side: int,
    mattes: Dict[str, tuple],
) -> None:
    """
    Menyiapkan minimal 2 crop 200x200 px pada wilayah tepi kritis (bulu beruang & rajut botol)
    di data/gt_crops/, lalu menghitung SAD & MSE Closed-Form Matting pada wilayah unknown.

    Jika file crop_*_gt_alpha.png belum diedit manual oleh pengguna, skrip membuat referensi
    awal (high-precision tight-trimap KNN matte) yang dapat disempurnakan secara manual di
    Photopea/GIMP lalu dihitung ulang dengan `python run_all.py`.
    """
    os.makedirs(gt_crop_dir, exist_ok=True)

    crop_specs = [
        {
            "id": "crop_01_beruang_bulu",
            "fg_file": "fg_boneka01.jpg",
            "center_rel": (0.36, 0.24),  # Tepi telinga & bulu kiri atas beruang
            "label": "Crop 1 (200x200): Tepi Bulu Beruang",
        },
        {
            "id": "crop_02_botol_rajut",
            "fg_file": "fg_botol.jpg",
            "center_rel": (0.60, 0.48),  # Tepi tali & jaring rajut kanan botol
            "label": "Crop 2 (200x200): Tepi Tali Rajut Botol",
        },
    ]

    sad_mse_rows = []
    fig_panels = []

    for spec in crop_specs:
        if spec["fg_file"] not in mattes:
            continue
        fg, trimap, alpha_cf, _ = mattes[spec["fg_file"]]
        h, w = fg.shape[:2]
        cx = int(round(spec["center_rel"][0] * w))
        cy = int(round(spec["center_rel"][1] * h))

        c_rgb = crop_square(fg, cy, cx, size=200)
        c_tri = crop_square(trimap, cy, cx, size=200)
        c_cf = crop_square(alpha_cf, cy, cx, size=200)

        rgb_path = os.path.join(gt_crop_dir, f"{spec['id']}_rgb.png")
        tri_path = os.path.join(gt_crop_dir, f"{spec['id']}_trimap.png")
        gt_path = os.path.join(gt_crop_dir, f"{spec['id']}_gt_alpha.png")

        save_rgb(rgb_path, c_rgb)
        cv2.imwrite(tri_path, np.clip(c_tri * 255.0, 0, 255).astype(np.uint8))

        if os.path.exists(gt_path):
            gt_u8 = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            if gt_u8.shape[:2] != (200, 200):
                gt_u8 = cv2.resize(gt_u8, (200, 200), interpolation=cv2.INTER_LINEAR)
            c_gt = gt_u8.astype(np.float64) / 255.0
            source_note = "manual_or_saved_gt"
        else:
            # Referensi awal berbasis KNN Matting pada crop 200x200 (dapat diperhalus manual)
            c_gt = np.clip(estimate_alpha_knn(c_rgb, c_tri, preconditioner=jacobi), 0.0, 1.0)
            cv2.imwrite(gt_path, np.clip(c_gt * 255.0, 0, 255).astype(np.uint8))
            source_note = "initial_ref_editable"

        m = compute_matte_metrics(c_cf, c_gt, c_tri)
        sad_mse_rows.append({
            "crop_id": spec["id"],
            "source_file": spec["fg_file"],
            "crop_size": "200x200",
            "unknown_pixels": m["unknown_pixels"],
            "SAD_1e3": round(m["SAD_1e3"], 4),
            "MSE": round(m["MSE"], 6),
            "gt_source": source_note,
        })
        fig_panels.append((spec["label"], c_rgb, c_tri, c_cf, c_gt, np.abs(c_cf - c_gt)))

    if sad_mse_rows:
        with open(os.path.join(out_dir, "matte_metrics_sad_mse.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["crop_id", "source_file", "crop_size", "unknown_pixels", "SAD_1e3", "MSE", "gt_source"]
            )
            writer.writeheader()
            writer.writerows(sad_mse_rows)

        fig, axes = plt.subplots(len(fig_panels), 5, figsize=(16, 3.6 * len(fig_panels)))
        if len(fig_panels) == 1:
            axes = np.expand_dims(axes, axis=0)
        col_titles = ["RGB Crop (200x200)", "Trimap", "Pred Alpha (CF)", "Acuan Alpha (GT)", "|Error|"]
        for r_idx, (lbl, c_rgb, c_tri, c_cf, c_gt, err) in enumerate(fig_panels):
            imgs = [c_rgb, c_tri, c_cf, c_gt, err]
            for c_idx, im in enumerate(imgs):
                ax = axes[r_idx, c_idx]
                if im.ndim == 2:
                    cmap = "inferno" if c_idx == 4 else "gray"
                    ax.imshow(im, cmap=cmap, vmin=0, vmax=1)
                else:
                    ax.imshow(np.clip(im, 0, 1))
                if r_idx == 0:
                    ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(lbl, fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
        plt.suptitle("Evaluasi Alpha Matte — 2 Crop 200x200 px (SAD & MSE Wilayah Unknown)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "matte_crops_comparison.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


def generate_blind_survey_kit(
    survey_dir: str,
    pair_outputs: Dict[str, Dict[str, np.ndarray]],
) -> None:
    """
    Membuat lembar survei blind-test berurutan acak (label A, B, C, D) untuk evaluasi
    subjektif >= 5 responden, beserta answer_key.csv dan template pencatatan suara.
    """
    os.makedirs(survey_dir, exist_ok=True)
    rng = random.Random(SEED)

    survey_targets = [
        ("Q1", "pair1_botol_to_bangku_GT", "Pertanyaan 1: Botol di Bangku Plasa IF"),
        ("Q2", "pair2_beruang_to_plasa_if", "Pertanyaan 2: Boneka Beruang di Plasa IF"),
        ("Q3", "pair4_botol_redup_to_mejabelajar", "Pertanyaan 3: Botol Rajut di Meja Belajar Kos"),
        ("Q4", "pair5_hellokitty_to_meja_redup", "Pertanyaan 4: Hello Kitty di Meja Kos Redup"),
    ]

    key_rows = []
    for qid, pname, qtitle in survey_targets:
        if pname not in pair_outputs:
            continue
        methods = list(pair_outputs[pname].items())
        rng.shuffle(methods)
        labels = ["A", "B", "C", "D"]

        fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
        axes = axes.reshape(-1)
        for ax, lbl, (m_name, img) in zip(axes, labels, methods):
            ax.imshow(np.clip(img, 0, 1))
            ax.set_title(f"Opsi {lbl}", fontsize=13, fontweight="bold")
            ax.axis("off")
            key_rows.append({"question": qid, "pair": pname, "option": lbl, "method": m_name})

        plt.suptitle("Pilih opsi A / B / C / D yang paling realistis", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(os.path.join(survey_dir, f"survey_{qid}.png"), dpi=140, bbox_inches="tight")
        plt.close(fig)

    with open(os.path.join(survey_dir, "answer_key.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "pair", "option", "method"])
        writer.writeheader()
        writer.writerows(key_rows)

    tmpl_path = os.path.join(survey_dir, "survey_results_template.csv")
    if not os.path.exists(tmpl_path):
        with open(tmpl_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["responden", "Q1_pilihan", "Q2_pilihan", "Q3_pilihan", "Q4_pilihan", "catatan_singkat"])
            for i in range(1, 6):
                writer.writerow([f"Responden_{i}", "", "", "", "", ""])


def generate_zoom_and_failure_visuals(
    raw_dir: str,
    out_dir: str,
    max_side: int,
    mattes: Dict[str, tuple],
    pair_outputs: Dict[str, Dict[str, np.ndarray]],
) -> None:
    """
    Menghasilkan gambar zoom wilayah kritis & paket visual (gambar + zoom) untuk 3 kandidat
    kasus gagal agar siap dianalisis sendiri oleh mahasiswa di laporan/presentasi.
    """
    fail_dir = os.path.join(out_dir, "failure_cases")
    os.makedirs(fail_dir, exist_ok=True)

    # 1. Zoom wilayah kritis tepi bulu beruang (pair2)
    if "pair2_beruang_to_plasa_if" in pair_outputs:
        p2 = pair_outputs["pair2_beruang_to_plasa_if"]
        h, w = p2["Alpha Blend"].shape[:2]
        cy, cx = int(0.56 * h), int(0.32 * w)
        save_comparison_grid(
            os.path.join(out_dir, "zoom_critical_regions.png"),
            "Zoom Wilayah Kritis — Tepi Bulu Beruang (Plasa IF)",
            [
                ("Zoom Alpha Blend", crop_square(p2["Alpha Blend"], cy, cx, 160)),
                ("Zoom Alpha + Lab", crop_square(p2["Alpha + Lab Harm"], cy, cx, 160)),
                ("Zoom Laplacian (L=5)", crop_square(p2["Laplacian (L=5)"], cy, cx, 160)),
                ("Zoom Laplacian + Lab", crop_square(p2["Laplacian + Lab Harm"], cy, cx, 160)),
            ],
        )

        # Kandidat Kasus Gagal 2: Halo / Color Bleeding pada Tepi Bulu Beruang
        save_comparison_grid(
            os.path.join(fail_dir, "failure_case_2_beruang_halo_bleeding.png"),
            "Kandidat Kasus Gagal 2 — Area Tepi Bulu Beruang di Plasa IF (Full & Zoom)",
            [
                ("Laplacian + Lab (Full)", p2["Laplacian + Lab Harm"]),
                ("Zoom Alpha + Lab", crop_square(p2["Alpha + Lab Harm"], cy, cx, 180)),
                ("Zoom Laplacian + Lab", crop_square(p2["Laplacian + Lab Harm"], cy, cx, 180)),
            ],
        )

    # 2. Kandidat Kasus Gagal 1: Color Shift Global Lab (strength=1.0 penuh) vs Perbaikan Lokal vs GT-1
    if "pair1_botol_to_bangku_GT" in pair_outputs and os.path.exists(os.path.join(raw_dir, "gt_bangkubotol.jpg")):
        p1 = pair_outputs["pair1_botol_to_bangku_GT"]
        gt = load_rgb(os.path.join(raw_dir, "gt_bangkubotol.jpg"), max_side=max_side)
        bg1 = load_rgb(os.path.join(raw_dir, "bg_bangkuplaspen.jpg"), max_side=max_side)
        _, _, a_b, fg_b = mattes["fg_botol.jpg"]
        fg_c1, a_c1 = place_foreground_on_canvas(fg_b, a_b, bg1.shape[:2], scale=0.285, center_rel=(0.505, 0.278))
        fg_global_over = harmonize_lab(fg_c1, bg1, a_c1, strength=1.0, chroma_scale=1.0, use_local_bg=False)
        comp_global_over = alpha_blend_feather(fg_global_over, bg1, a_c1, feather_sigma=1.5)
        h, w = gt.shape[:2]
        cy, cx = int(0.278 * h), int(0.505 * w)
        save_comparison_grid(
            os.path.join(fail_dir, "failure_case_1_lab_overshift_botol.png"),
            "Kandidat Kasus Gagal 1 — Global Lab Over-Shift vs. Perbaikan Lab Lokal & GT-1",
            [
                ("Global Lab 100% (Gagal)", crop_square(comp_global_over, cy, cx, 200)),
                ("Local Lab Balanced (Fix)", crop_square(p1["Alpha + Lab Harm"], cy, cx, 200)),
                ("Laplacian + Local Lab", crop_square(p1["Laplacian + Lab Harm"], cy, cx, 200)),
                ("Ground Truth GT-1", crop_square(gt, cy, cx, 200)),
            ],
        )

    # 3. Kandidat Kasus Gagal 3: Celah Tali Rajut Botol & Pantulan/Warna Putih Hello Kitty
    if "fg_botol.jpg" in mattes and "fg_boneka03.jpg" in mattes:
        fg1, _, a1, est1 = mattes["fg_botol.jpg"]
        fg5, _, a5, est5 = mattes["fg_boneka03.jpg"]
        h1, w1 = fg1.shape[:2]
        h5, w5 = fg5.shape[:2]
        save_comparison_grid(
            os.path.join(fail_dir, "failure_case_3_celah_rajut_dan_hellokitty.png"),
            "Kandidat Kasus Gagal 3 — Celah Tali Rajut (FG-1) & Tepi Putih/Pantulan (FG-5)",
            [
                ("FG-1 Celah Tali (Zoom)", crop_square(fg1, int(0.45 * h1), int(0.60 * w1), 180)),
                ("FG-1 Alpha Matte (Zoom)", crop_square(a1, int(0.45 * h1), int(0.60 * w1), 180)),
                ("FG-5 Hello Kitty (Zoom)", crop_square(fg5, int(0.62 * h5), int(0.45 * w5), 180)),
                ("FG-5 Alpha Matte (Zoom)", crop_square(a5, int(0.62 * h5), int(0.45 * w5), 180)),
            ],
        )


def run_demo_mode(args: argparse.Namespace) -> None:
    """Mode Live Demo Unseen Input: menerima path citra FG, trimap, BG, dan parameter."""
    print("=== LIVE DEMO UNSEEN INPUT (Track M — NRP 5054241009) ===")
    fg = load_rgb(args.fg, max_side=args.max_side)
    bg = load_rgb(args.bg, max_side=args.max_side)

    if args.trimap and os.path.exists(args.trimap):
        trimap = load_trimap(args.trimap, target_shape=fg.shape[:2])
    else:
        print("[Info] Trimap tidak diberikan; membuat trimap awal otomatis dengan GrabCut...")
        tri_u8 = generate_initial_trimap(fg)
        trimap = tri_u8.astype(np.float64) / 255.0

    alpha, fg_est, elapsed = extract_alpha_closed_form(fg, trimap, estimate_fg=True)
    print(f"Closed-Form Matting selesai dalam {elapsed:.2f} detik.")

    fg_canvas, a_canvas = place_foreground_on_canvas(
        fg_est, alpha, bg.shape[:2], scale=args.scale, center_rel=(args.cx, args.cy)
    )

    fg_harm = harmonize_lab(fg_canvas, bg, a_canvas, strength=args.harmonize)
    comp_alpha = alpha_blend_feather(fg_canvas, bg, a_canvas, feather_sigma=args.feather)
    comp_alpha_h = alpha_blend_feather(fg_harm, bg, a_canvas, feather_sigma=args.feather)
    comp_lap = laplacian_pyramid_blend(fg_canvas, bg, a_canvas, levels=args.levels)
    comp_lap_h = laplacian_pyramid_blend(fg_harm, bg, a_canvas, levels=args.levels)

    diff_before = compute_lab_stats_diff(fg_canvas, bg, a_canvas)
    diff_after = compute_lab_stats_diff(fg_harm, bg, a_canvas)
    print(f"Selisih Mean Lab (L,a,b) Sebelum Harmonization: "
          f"dL={diff_before['d_mean_L']:.2f}, da={diff_before['d_mean_a']:.2f}, db={diff_before['d_mean_b']:.2f}")
    print(f"Selisih Mean Lab (L,a,b) Sesudah Harmonization: "
          f"dL={diff_after['d_mean_L']:.2f}, da={diff_after['d_mean_a']:.2f}, db={diff_after['d_mean_b']:.2f}")

    out_dir = os.path.join(ROOT_DIR, "outputs", "live_demo")
    os.makedirs(out_dir, exist_ok=True)
    save_rgb(os.path.join(out_dir, "alpha_blend.png"), comp_alpha)
    save_rgb(os.path.join(out_dir, "alpha_blend_harm.png"), comp_alpha_h)
    save_rgb(os.path.join(out_dir, "laplacian_blend.png"), comp_lap)
    save_rgb(os.path.join(out_dir, "laplacian_blend_harm.png"), comp_lap_h)

    grid_path = os.path.join(out_dir, "live_demo_comparison.png")
    save_comparison_grid(
        grid_path,
        f"Live Demo (levels={args.levels}, feather={args.feather}, harm={args.harmonize})",
        [
            ("Alpha Matte (CF)", alpha),
            ("Alpha Blend", comp_alpha),
            ("Alpha + Lab Harm", comp_alpha_h),
            (f"Laplacian (L={args.levels})", comp_lap),
            ("Laplacian + Lab Harm", comp_lap_h),
        ],
    )
    print(f"Output tersimpan di: {out_dir}")


def run_full_pipeline(max_side: int = 800) -> None:
    """Menjalankan seluruh reproduksi eksperimen dari data/raw/."""
    raw_dir = os.path.join(ROOT_DIR, "data", "raw")
    tri_dir = os.path.join(ROOT_DIR, "data", "trimaps")
    gt_crop_dir = os.path.join(ROOT_DIR, "data", "gt_crops")
    out_dir = os.path.join(ROOT_DIR, "outputs")
    os.makedirs(tri_dir, exist_ok=True)
    os.makedirs(gt_crop_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Audit EXIF
    exif_rows = inspect_exif_folder(raw_dir)
    with open(os.path.join(out_dir, "exif_report.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "width", "height", "exif_tags", "camera_make", "camera_model", "datetime"])
        writer.writeheader()
        writer.writerows(exif_rows)
    print(f"[1/6] EXIF check selesai ({len(exif_rows)} file) -> outputs/exif_report.csv")

    # 2. Trimap & Closed-Form Matting untuk semua FG
    mattes: Dict[str, tuple] = {}
    for cfg in FG_CONFIGS:
        fpath = os.path.join(raw_dir, cfg["file"])
        if not os.path.exists(fpath):
            print(f"[Skip] {cfg['file']} tidak ditemukan.")
            continue
        fg = load_rgb(fpath, max_side=max_side)
        tri_path = os.path.join(tri_dir, f"{cfg['id']}_trimap.png")
        if os.path.exists(tri_path):
            trimap = load_trimap(tri_path, target_shape=fg.shape[:2])
        else:
            tri_u8 = generate_initial_trimap(
                fg, rect_rel=cfg["rect"], erode_px=cfg["erode"], dilate_px=cfg["dilate"]
            )
            cv2.imwrite(tri_path, tri_u8)
            trimap = tri_u8.astype(np.float64) / 255.0

        alpha, fg_est, elapsed = extract_alpha_closed_form(fg, trimap, estimate_fg=True)
        mattes[cfg["file"]] = (fg, trimap, alpha, fg_est)
        print(f"  - {cfg['file']}: Closed-Form Matting selesai ({elapsed:.2f}s)")

        save_comparison_grid(
            os.path.join(out_dir, "mattes", f"{cfg['id']}_matte.png"),
            f"Closed-Form Matting — {cfg['file']}",
            [("Input FG", fg), ("Trimap", trimap), ("Alpha Matte (CF)", alpha), ("Estimated FG", fg_est * alpha[:, :, None])],
        )
    print("[2/6] Ekstraksi Closed-Form Matting selesai -> outputs/mattes/")

    # 3. Evaluasi SAD & MSE Alpha Matte pada 2 Crop 200x200 px
    prepare_and_evaluate_gt_crops(raw_dir, tri_dir, gt_crop_dir, out_dir, max_side, mattes)
    print("[3/6] Evaluasi SAD & MSE 2 crop 200x200 px selesai -> outputs/matte_metrics_sad_mse.csv")

    # 4. Compositing, Harmonization & Evaluasi Kuantitatif
    lpips_fn = get_lpips_model()
    metrics_rows = []
    lab_rows = []
    pair_outputs: Dict[str, Dict[str, np.ndarray]] = {}

    for pair in COMPOSITE_PAIRS:
        if pair["fg_file"] not in mattes:
            continue
        bg_path = os.path.join(raw_dir, pair["bg_file"])
        if not os.path.exists(bg_path):
            continue

        _, _, alpha, fg_est = mattes[pair["fg_file"]]
        bg = load_rgb(bg_path, max_side=max_side)
        fg_canvas, a_canvas = place_foreground_on_canvas(
            fg_est, alpha, bg.shape[:2], scale=pair["scale"], center_rel=pair["center"]
        )
        fg_harm = harmonize_lab(fg_canvas, bg, a_canvas, strength=0.75, chroma_scale=0.35, use_local_bg=True)

        # 4 variasi utama
        comp_alpha = alpha_blend_feather(fg_canvas, bg, a_canvas, feather_sigma=1.5)
        comp_alpha_h = alpha_blend_feather(fg_harm, bg, a_canvas, feather_sigma=1.5)
        comp_lap = laplacian_pyramid_blend(fg_canvas, bg, a_canvas, levels=5)
        comp_lap_h = laplacian_pyramid_blend(fg_harm, bg, a_canvas, levels=5)

        pair_outputs[pair["name"]] = {
            "Alpha Blend": comp_alpha,
            "Alpha + Lab Harm": comp_alpha_h,
            "Laplacian (L=5)": comp_lap,
            "Laplacian + Lab Harm": comp_lap_h,
        }

        # Statistik warna Lab sebelum vs sesudah harmonization
        d_before = compute_lab_stats_diff(fg_canvas, bg, a_canvas)
        d_after = compute_lab_stats_diff(fg_harm, bg, a_canvas)
        lab_rows.append({"pair": pair["name"], "stage": "Before Harmonization", **d_before})
        lab_rows.append({"pair": pair["name"], "stage": "After Lab Harmonization", **d_after})

        panels = [
            ("Alpha Blend", comp_alpha),
            ("Alpha + Lab Harm", comp_alpha_h),
            ("Laplacian (L=5)", comp_lap),
            ("Laplacian + Lab Harm", comp_lap_h),
        ]

        # Jika ada foto acuan Ground Truth (GT-1), hitung PSNR, SSIM, LPIPS
        if pair["gt_file"]:
            gt_path = os.path.join(raw_dir, pair["gt_file"])
            if os.path.exists(gt_path):
                gt = load_rgb(gt_path, max_side=max_side)
                panels.append(("Ground Truth (GT-1)", gt))
                for m_name, m_img in pair_outputs[pair["name"]].items():
                    m = compute_composite_metrics(m_img, gt, lpips_fn=lpips_fn)
                    metrics_rows.append({"pair": pair["name"], "method": m_name, **m})

        save_comparison_grid(
            os.path.join(out_dir, "composites", f"{pair['name']}.png"),
            pair["desc"],
            panels,
        )

    if metrics_rows:
        with open(os.path.join(out_dir, "composite_metrics_gt.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["pair", "method", "PSNR", "SSIM", "LPIPS"])
            writer.writeheader()
            writer.writerows(metrics_rows)
    if lab_rows:
        with open(os.path.join(out_dir, "lab_harmonization_stats.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["pair", "stage", "d_mean_L", "d_std_L", "d_mean_a", "d_std_a", "d_mean_b", "d_std_b"]
            )
            writer.writeheader()
            writer.writerows(lab_rows)
    print("[4/6] Compositing & evaluasi kuantitatif selesai -> outputs/composites/")

    # 5. Evaluasi Kualitatif: Zoom Kritis, Paket Survei Blind-Test (>=5 responden), Visual 3 Kasus Gagal
    generate_blind_survey_kit(os.path.join(out_dir, "survey_blind_test"), pair_outputs)
    generate_zoom_and_failure_visuals(raw_dir, out_dir, max_side, mattes, pair_outputs)
    print("[5/6] Paket survei responden, zoom kritis & visual 3 kasus gagal selesai -> outputs/")

    # 6. Studi Ablasi (>= 4 nilai parameter: jumlah level Laplacian Pyramid = 2..7)
    gt_pair = COMPOSITE_PAIRS[0]
    if gt_pair["fg_file"] in mattes and os.path.exists(os.path.join(raw_dir, gt_pair["gt_file"])):
        _, _, alpha, fg_est = mattes[gt_pair["fg_file"]]
        bg = load_rgb(os.path.join(raw_dir, gt_pair["bg_file"]), max_side=max_side)
        gt = load_rgb(os.path.join(raw_dir, gt_pair["gt_file"]), max_side=max_side)
        fg_canvas, a_canvas = place_foreground_on_canvas(
            fg_est, alpha, bg.shape[:2], scale=gt_pair["scale"], center_rel=gt_pair["center"]
        )
        fg_harm = harmonize_lab(fg_canvas, bg, a_canvas, strength=0.75, chroma_scale=0.35, use_local_bg=True)

        levels_list = [2, 3, 4, 5, 6, 7]
        ablation_rows = []
        abl_panels = []
        for lv in levels_list:
            comp = laplacian_pyramid_blend(fg_harm, bg, a_canvas, levels=lv)
            m = compute_composite_metrics(comp, gt, lpips_fn=lpips_fn)
            ablation_rows.append({"levels": lv, **m})
            if lv in (2, 4, 5, 7):
                abl_panels.append((f"Levels={lv}\nPSNR={m['PSNR']:.2f}", comp))

        with open(os.path.join(out_dir, "ablation_laplacian_levels.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["levels", "PSNR", "SSIM", "LPIPS"])
            writer.writeheader()
            writer.writerows(ablation_rows)

        save_comparison_grid(
            os.path.join(out_dir, "ablation_laplacian_visual.png"),
            "Ablation Study — Jumlah Level Laplacian Pyramid (dengan Lab Harmonization)",
            abl_panels,
        )

        # Plot kurva metrik ablasi
        fig, ax1 = plt.subplots(figsize=(6.5, 4.0))
        lvs = [r["levels"] for r in ablation_rows]
        psnrs = [r["PSNR"] for r in ablation_rows]
        ssims = [r["SSIM"] for r in ablation_rows]
        ax1.plot(lvs, psnrs, marker="o", color="#1f77b4", label="PSNR (dB)")
        ax1.set_xlabel("Jumlah Level Laplacian Pyramid")
        ax1.set_ylabel("PSNR (dB)", color="#1f77b4")
        ax2 = ax1.twinx()
        ax2.plot(lvs, ssims, marker="s", color="#d62728", linestyle="--", label="SSIM")
        ax2.set_ylabel("SSIM", color="#d62728")
        plt.title("Ablation Study: Pengaruh Jumlah Level Laplacian Pyramid")
        fig.tight_layout()
        plt.savefig(os.path.join(out_dir, "ablation_laplacian_curve.png"), dpi=150)
        plt.close(fig)
        print("[6/6] Studi ablasi selesai -> outputs/ablation_laplacian_curve.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tugas CPMK 4 — Track M Pipeline (NRP 5054241009)")
    parser.add_argument("--demo", action="store_true", help="Jalankan mode Live Demo unseen input")
    parser.add_argument("--fg", type=str, default="", help="Path citra foreground (untuk --demo)")
    parser.add_argument("--trimap", type=str, default="", help="Path citra trimap (untuk --demo)")
    parser.add_argument("--bg", type=str, default="", help="Path citra background (untuk --demo)")
    parser.add_argument("--levels", type=int, default=5, help="Jumlah level Laplacian Pyramid")
    parser.add_argument("--feather", type=float, default=1.5, help="Sigma Gaussian feathering Alpha Blending")
    parser.add_argument("--harmonize", type=float, default=1.0, help="Kekuatan Lab Harmonization [0..1]")
    parser.add_argument("--scale", type=float, default=0.35, help="Skala tinggi objek terhadap tinggi BG")
    parser.add_argument("--cx", type=float, default=0.50, help="Posisi pusat X objek [0..1]")
    parser.add_argument("--cy", type=float, default=0.50, help="Posisi pusat Y objek [0..1]")
    parser.add_argument("--max-side", type=int, default=640, help="Batas sisi terpanjang untuk percepatan proses")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.demo:
        if not args.fg or not args.bg:
            print("Error: mode --demo memerlukan minimal --fg dan --bg.")
            sys.exit(1)
        run_demo_mode(args)
    else:
        run_full_pipeline(max_side=args.max_side)

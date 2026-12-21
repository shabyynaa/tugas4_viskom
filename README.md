# Tugas CPMK 4. Computational Photography (Track M: Image Matting & Compositing)

- **Nama:** Shabrina Sarayati
- **NRP:** 5054241009
- **Mata Kuliah:** Visi Komputer

---

## 1. Penugasan Berbasis NRP (5054241009)
Tiga digit terakhir NRP: **D3 = 0, D2 = 0, D1 = 9**

| Komponen | Aturan | Hasil Penugasan |
| :--- | :--- | :--- |
| **Track** | D1 = 9 (ganjil) | Track M: Image Matting & Compositing |
| **Metode Blending Kedua** | D2 = 0 (0 mod 3 = 0) |Laplacian Pyramid Blending |
| **Variasi Eksperimen** | D3 = 0 (0 mod 2 = 0) | Closed-Form Matting |

---

## 2. Pernyataan Izin Foto
- **Pernyataan Izin & Etika Foto:** Seluruh objek utama merupakan barang pribadi yang dipotret sendiri di kamar kos dan lingkungan kampus ITS. Tidak ada subjek manusia sebagai objek utama yang memerlukan izin khusus.

---

## 3. Cara Menjalankan

### Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### Reproduksi Seluruh Eksperimen
Menjalankan seluruh pipeline dari `data/raw/` (cek EXIF, Closed-Form Matting, evaluasi SAD/MSE, compositing & harmonisasi Lab, metrik PSNR/SSIM/LPIPS, visualisasi survei & kasus gagal, serta ablation study):
```bash
python run_all.py
```

### Live Demo Unseen Input
Menjalankan pipeline pada citra foreground, trimap/mask, dan background baru dengan parameter yang dapat diubah:
```bash
python run_all.py --demo --fg path/ke/fg.jpg --trimap path/ke/trimap.png --bg path/ke/bg.jpg --levels 5 --feather 1.5 --harmonize 0.75
```

Parameter opsional: `--levels` (jumlah level Laplacian Pyramid), `--feather` (sigma feathering Alpha Blending), `--harmonize` (kekuatan harmonisasi CIE Lab `0..1`), `--scale`, `--cx`, `--cy`.

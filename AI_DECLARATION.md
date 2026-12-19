# AI Usage Declaration — Tugas CPMK 4

- **Nama:** Shabrina Sarayati
- **NRP:** 5054241009

---

## Log Penggunaan AI

| Alat | Tujuan | Prompt utama | Bagian dari AI | Yang Anda ubah |
| :--- | :--- | :--- | :--- | :--- |
| Antigravity (Gemini) | Referensi implementasi pipeline Track M (Closed-Form Matting, Alpha Blending, Laplacian Pyramid Blending, CIE Lab Harmonization) dan debugging error | *"Bagaimana struktur implementasi Closed-Form Matting (`pymatting`) dan Laplacian Pyramid Blending manual di Python?"*; *"Kenapa hasil harmonisasi CIE Lab terlihat pudar dan muncul halo di tepi objek?"* | Referensi fungsi `src/matting_compositing.py`, `run_all.py`, serta perbaikan bug memori dan harmonisasi warna | Menentukan sendiri pasangan skenario komposit (termasuk penyesuaian botol ke meja belajar), menyusun versi akhir notebook, menjalankan eksperimen, dan mengevaluasi hasil visual |
| Antigravity (Gemini) | Rekapitulasi otomatis hasil *blind test* dan pembuatan grafik | *"Buatkan script Python untuk mencocokkan pilihan responden A/B/C/D dengan kunci jawaban dan membuat grafik batang"* | Script tabulasi `survey_results.csv`, `survey_summary.csv`, dan grafik `survey_summary_chart.png` | Pengambilan data dari 16 responden dilakukan sendiri, menyesuaikan penamaan skenario, serta menulis seluruh analisis Hipotesis vs. Hasil dan Kasus Gagal sendiri tanpa AI |

---

## Contoh Saran / Kode AI yang Salah atau Kurang Tepat

### 1. Kegagalan Alokasi Memori (`MemoryError`) pada Closed-Form Matting
1. **Kesalahan / Ketidaktepatan Saran AI:**
   - Kode awal pemanggilan `pymatting.estimate_alpha_cf` menggunakan konfigurasi preconditioner bawaan (`ichol` dengan `max_nnz=250_000_000`) tanpa pembatasan memori untuk resolusi gambar yang dipakai.
2. **Cara Mendeteksi (tes / error log):**
   - Saat `run_all.py` dijalankan pada foto dataset lokal, program langsung gagal dengan pesan `MemoryError: Unable to allocate 1.86 GiB for an array`.
3. **Cara Memperbaiki:**
   - Menambahkan parameter preconditioner kustom `ichol(A, max_nnz=int(10e6))` disertai *fallback* ke preconditioner `jacobi` di `src/matting_compositing.py`. Setelah diperbaiki, ekstraksi alpha matte berjalan stabil tanpa error memori dalam waktu ~0,17–0,48 detik per gambar.

### 2. Artefak Halo Gelap dan Desaturasi Warna pada Implementasi Awal Harmonisasi CIE Lab
1. **Kesalahan / Ketidaktepatan Saran AI:**
   - Implementasi awal `harmonize_lab` menghitung statistik warna rata-rata secara global di seluruh *background* dengan kekuatan 100% (`strength=1.0`), serta memproses kanvas *foreground* yang piksel di luar *mask*-nya bernilai hitam `(0, 0, 0)`. Akibatnya warna objek (terutama botol rajut pink) menjadi terlalu pudar/tertarik warna latar dan muncul halo di tepi objek saat di-blend dengan Laplacian Pyramid.
2. **Cara Mendeteksi (inspeksi visual):**
   - Diperiksa langsung dari grid hasil komposit (`composites/`) dan dibandingkan dengan foto *ground truth* (`gt_bangkubotol.jpg`), terlihat jelas pergeseran warna tidak natural dan batas tepi yang kurang bersih.
3. **Cara Memperbaiki:**
   - Menambahkan fungsi `extend_fg_colors` menggunakan `scipy.ndimage.distance_transform_edt` untuk memperluas warna tepi *foreground* ke area luar *mask* (mencegah kebocoran piksel hitam), mengganti referensi statistik ke area *background* lokal di sekitar objek (`use_local_bg=True`), serta menurunkan bobot adaptasi (`strength=0.75`, `chroma_scale=0.35`). Versi sebelum perbaikan tetap disimpan sebagai dokumentasi Kasus Gagal 1 (`failure_case_1_lab_overshift_botol.png`).

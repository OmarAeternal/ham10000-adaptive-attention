# MobileNetV3-Small + Adaptive Attention — HAM10000

Implementasi **Lightweight CNN (MobileNetV3-Small)** yang diperkuat dengan modul **Adaptive Attention** untuk klasifikasi 7 kelas lesi kulit pada dataset dermatoskopi **HAM10000**, lengkap dengan **ablation study 3 seed (`42, 1337, 2024`)**, model pembanding (*MobileNetV3-Large* & *EfficientNet-B0*), dokumentasi proposal/laporan, serta seluruh artefak hasil eksperimen.

**Kelompok 1 — Computer Vision (CCE60303):**
- Keirio Omar Attallah (`245150307111061`)
- Syarief Choirul Anwar (`245150301111028`)

> **Pertanyaan penelitian:** apakah penambahan modul **Adaptive Attention** pada **Lightweight CNN (MobileNetV3-Small)** meningkatkan performa klasifikasi 7 kelas lesi kulit HAM10000 — dan apakah peningkatannya **signifikan secara statistik**?

---

## Struktur Repositori

| Folder / Berkas | Keterangan |
|---|---|
| [`notebooks/HAM10000_Adaptive_Attention.ipynb`](notebooks/HAM10000_Adaptive_Attention.ipynb) | Notebook utama — 51 sel (26 penjelasan + 25 kode) untuk *ablation study* 3 seed (Model A vs Model B) |
| [`notebooks/Train_Pembanding_Cepat_Colab.ipynb`](notebooks/Train_Pembanding_Cepat_Colab.ipynb) | Notebook pelatihan model pembanding (*MobileNetV3-Large* & *EfficientNet-B0*) pada *split* identik |
| [`docs/PROPOSAL.md`](docs/PROPOSAL.md) | Dokumen proposal & rancangan lengkap (Bab 1 Dasar Teori & Rancangan + Bab 2 Analisis & Rencana Solusi) |
| [`docs/PENJELASAN.md`](docs/PENJELASAN.md) | Penjelasan teknis arsitektur, kode, kaitan materi kuliah, dan laporan hasil eksperimen 3 seed |
| [`docs/PENJELASAN_HASIL.md`](docs/PENJELASAN_HASIL.md) | Analisis rinci seluruh tabel kuantitatif, uji McNemar, gerbang adaptif, dan panduan membaca grafik |
| [`docs/DIAGRAM_ARSITEKTUR.md`](docs/DIAGRAM_ARSITEKTUR.md) | Kumpulan diagram arsitektur (Mermaid & PlantUML) untuk Model A, Model B, dan modul `AdaptiveAttention` |
| [`docs/Laporan_Akhir_Kelompok1_Adaptive_Attention.docx`](docs/Laporan_Akhir_Kelompok1_Adaptive_Attention.docx) | Laporan akhir final (format Word `.docx`) |
| [`docs/Tabel_Pengujian_Kuantitatif_Adaptive_Attention_HAM10000_v2.docx`](docs/Tabel_Pengujian_Kuantitatif_Adaptive_Attention_HAM10000_v2.docx) | Dokumen tabel pengujian kuantitatif final (v2) |
| [`docs/Presentasi_Kelompok1_Adaptive_Attention.pptx`](docs/Presentasi_Kelompok1_Adaptive_Attention.pptx) | Slide presentasi akhir (`.pptx`) |
| [`docs/skrip_presentasi.txt`](docs/skrip_presentasi.txt) | Naskah presentasi lengkap Slide 1 s.d. Slide 10 |
| [`results/adaptive_attention/`](results/adaptive_attention/) | Seluruh artefak hasil eksperimen utama (`ringkasan.json`, `tabel1..7*.csv`, `tabel_gerbang_adaptif.csv`, `laporan_kelas_*.csv`, dan 7 visualisasi `.png`) |
| [`results/comparison_models/`](results/comparison_models/) | Artefak hasil model pembanding (`pembanding_ringkasan.json`, `pembanding_ringkasan.csv`, `pembanding_per_run.csv`, `pembanding_mcnemar.csv`) |

> **Catatan:** Berkas bobot model (`.pt`) dan dump prediksi mentah (`.npz`) dikecualikan melalui `.gitignore` agar repositori tetap ringan dan dapat direproduksi langsung dengan menjalankan notebook di Google Colab.

---

## 1. Desain Eksperimen Terkendali (Model A vs Model B)

Yang dibangun adalah **dua model yang dibandingkan secara adil (*ablation study* berpasangan pada 3 seed: `42, 1337, 2024`)**:

| Komponen | **Model A (Baseline)** | **Model B (Baseline + Adaptive Attention)** |
|---|---|---|
| Backbone | MobileNetV3-Small (pretrained ImageNet) | MobileNetV3-Small (pretrained ImageNet) |
| Modul Attention | Tidak ada (`nn.Identity()`) | **`AdaptiveAttention`** sebelum GAP |
| Head Classifier | `576 -> 1024 -> 7` | `576 -> 1024 -> 7` (identik) |
| Split data, augmentasi, loss, optimizer, LR, epoch, seed | Sama (`soft_weight` $p=0{,}5$, smoothing $0{,}05$) | Sama (`soft_weight` $p=0{,}5$, smoothing $0{,}05$) |
| Jumlah parameter | `1.525.031` | `1.587.642` (`+62.611` / `+4,11%`) |
| Latensi inferensi | `5,72 ms/citra` | `7,03 ms/citra` (`+1,31 ms`) |
| Waktu latih rata-rata | `22,8 menit/run` | `20,5 menit/run` |

Satu-satunya variabel pembeda antara Model A dan Model B adalah modul **`AdaptiveAttention`**.

---

## 2. Arsitektur Modul Adaptive Attention

Modul `AdaptiveAttention` dipasang di antara keluaran *feature extractor* (`576 × 7 × 7`) dan *Global Average Pooling* (GAP) agar pembobotan fitur terjadi **sebelum** informasi spasial diringkas menjadi satu vektor. Modul ini bekerja secara dinamis pada **setiap citra masukan $x$** melalui tiga komponen:

1. **`AdaptiveChannelAttention`** — memprediksi bobot softmax per-citra $(w_{\text{avg}}(x), w_{\text{max}}(x))$ untuk menyeimbangkan deskriptor rata-rata global (`AvgPool`) dan deskriptor fitur menonjol (`MaxPool`) sebelum menghasilkan bobot kanal $M_c(F)$.
2. **`AdaptiveSpatialAttention`** — mengekstrak peta perhatian spasial pada dua skala reseptif paralel ($3\times 3$ lokal untuk tepi/detail halus dan $3\times 3$ *dilated* $d=3$ berbidang reseptif efektif $7\times 7$ untuk struktur lesi menyeluruh), lalu memadukannya dengan bobot softmax per-citra $(w_{\text{local}}(x), w_{\text{broad}}(x))$ menjadi $M_s(F')$.
3. **Dynamic Gating & Visual Sentinel** — memprediksi tiga gerbang kontekstual per-citra $\alpha(x), \beta(x), s(x) \in (0, 1)$ dari konteks global citra:
   $$F' = F \otimes \big((1 - \alpha(x)) + \alpha(x)\,M_c(F)\big)$$
   $$F'' = F' \otimes \big((1 - \beta(x)) + \beta(x)\,M_s(F')\big)$$
   $$Y = (1 - s(x))\,F + s(x)\,F''$$

```
Citra 224 x 224 x 3
      |
MobileNetV3-Small features (pretrained ImageNet1K_V1)
      |
 feature map F (576 x 7 x 7)
      |
 +----+----------------------------------------------------------+   <-- Model A: nn.Identity()
 |                                                               |
 |  Model B: AdaptiveAttention (SEBELUM GAP)                     |
 |   1. Context Encoder -> w_scale(x) & gates alpha, beta, s(x)  |
 |   2. Adaptive Channel : fusi Avg/Max dinamis -> Mc            |
 |      F'  = F  * ((1 - alpha) + alpha * Mc)                    |
 |   3. Adaptive Spatial : skala 3x3 & d=3 dinamis -> Ms         |
 |      F'' = F' * ((1 - beta)  + beta  * Ms)                    |
 |   4. Visual Sentinel  : Y = (1 - s) * F + s * F''             |
 +----+----------------------------------------------------------+
      |
 Global Average Pooling -> 576
      |
 Linear 576 -> 1024 (Hardswish) -> Dropout 0.3 -> Linear 1024 -> 7
```

---

## 3. Ringkasan Hasil Eksperimen Nyata (3 Seed: `42, 1337, 2024`)

Seluruh angka di bawah ini berasal dari [`results/adaptive_attention/ringkasan.json`](results/adaptive_attention/ringkasan.json) dan berkas CSV terkait:
- **Titik nol macro-F1 (sebelum pelatihan):** `0,0623`

### 3.1 Perbandingan Metrik Utama & Biaya Komputasi ([`tabel1_perbandingan.csv`](results/adaptive_attention/tabel1_perbandingan.csv), [`tabel2_biaya.csv`](results/adaptive_attention/tabel2_biaya.csv))

| Metrik | Tugas 3 (lama) | **A: Baseline (mean ± std)** | **B: + Adaptive Attention (mean ± std)** | **Delta (B − A)** |
|---|---:|---:|---:|---:|
| Accuracy | 0,7250 (72,50%) | 0,7877 ± 0,0140 (78,77%) | **0,7915 ± 0,0123 (79,15%)** | **+0,0039** |
| Balanced accuracy | 0,7090 (70,90%) | 0,5878 ± 0,0065 (58,78%) | **0,6043 ± 0,0251 (60,43%)** | **+0,0165** |
| Precision (macro) | 0,5204 | 0,6117 ± 0,0021 | **0,6300 ± 0,0177** | **+0,0183** |
| Recall (macro) | 0,7090 | 0,5878 ± 0,0065 | **0,6043 ± 0,0251** | **+0,0165** |
| **F1 (macro) ← UTAMA** | **0,5803** | **0,5871 ± 0,0015** | **0,6030 ± 0,0160** | **+0,0159** *(unggul 3/3 seed)* |
| AUC (OvR macro) | 0,9207 | 0,9314 ± 0,0098 | 0,9212 ± 0,0101 | -0,0102 |
| Cohen's Kappa | 0,5325 | 0,5910 ± 0,0113 | 0,5899 ± 0,0058 | -0,0011 |
| **Recall melanoma** | **0,5269** | 0,4981 ± 0,0453 | 0,4915 ± 0,0705 | -0,0066 *(seed 2024: `0,5031 -> 0,5912`)* |
| Jumlah parameter | 1.525.031 | 1.525.031 | 1.587.642 | +62.611 (+4,11%) |
| Latensi inferensi | — | 5,72 ms/citra | 7,03 ms/citra | +1,31 ms/citra |
| Waktu latih | — | 22,8 menit/run | 20,5 menit/run | -2,3 menit/run |

- **Macro-F1 per seed:** Model B unggul konsisten pada **3 dari 3 seed**:
  - **Seed 42:** `0,5890 -> 0,6243` (**`+0,0353`**)
  - **Seed 1337:** `0,5852 -> 0,5859` (**`+0,0006`**)
  - **Seed 2024:** `0,5870 -> 0,5989` (**`+0,0119`**, dengan recall melanoma melonjak dari **`0,5031` [80/159]** menjadi **`0,5912` [94/159]**).

### 3.2 F1-Score per Kelas — Rata-rata 3 Seed ([`tabel5_f1_per_kelas.csv`](results/adaptive_attention/tabel5_f1_per_kelas.csv))

F1-score meningkat pada **5 dari 7 kelas** dan **3 dari 3 kelas minoritas** (`df`, `akiec`, `vasc`):

| Kelas | Kategori | n uji (seed 42) | F1 A (Baseline) | F1 B (+ Adaptive Attention) | Delta (B − A) |
|---|---|---:|---:|---:|---:|
| `df` | **Minoritas** | 20 | 0,3513 | **0,4530** | **+0,1016** |
| `akiec` | **Minoritas** | 52 | 0,3343 | **0,3665** | **+0,0321** |
| `bcc` | Menengah | 71 | 0,6373 | **0,6453** | **+0,0079** |
| `vasc` | **Minoritas** | 21 | 0,7800 | **0,7818** | **+0,0018** |
| `nv` | Mayoritas | 1.004 | 0,9021 | **0,9030** | **+0,0009** |
| `mel` | Ganas utama | 167 | 0,5022 | 0,4875 | -0,0147 |
| `bkl` | Menengah | 167 | 0,6024 | 0,5844 | -0,0180 |

### 3.3 Uji Signifikansi McNemar ([`tabel6_mcnemar.csv`](results/adaptive_attention/tabel6_mcnemar.csv))

| Seed | n uji | Hanya A benar | Hanya B benar | p-value | Kesimpulan |
|---:|---:|---:|---:|---:|---|
| **42** | 1.502 | 84 | **123** | **0,0081** | **SIGNIFIKAN ($p < 0{,}01$, B lebih baik)** |
| **1337** | 1.515 | 51 | **54** | 0,8454 | Tidak signifikan (B lebih baik) |
| **2024** | 1.525 | 114 | 89 | 0,0918 | Tidak signifikan (A unggul akurasi total, B unggul macro-F1 & recall melanoma) |

### 3.4 Statistik Gerbang Adaptif per Kelas pada Data Uji Seed 42 ([`tabel_gerbang_adaptif.csv`](results/adaptive_attention/tabel_gerbang_adaptif.csv))

| Kelas | $\alpha(x)$ Channel | $\beta(x)$ Spatial | $s(x)$ Sentinel | $w_{\text{local}}(x)$ ($3\times 3$) | $w_{\text{broad}}(x)$ ($d=3$) | $w_{\text{avg}}(x)$ Pool |
|---|---:|---:|---:|---:|---:|---:|
| `akiec` | 0,1320 ± 0,0571 | 0,1963 ± 0,0672 | 0,1769 ± 0,0652 | **0,9576 ± 0,0762** | 0,0424 | 0,0183 ± 0,0205 |
| `bcc` | 0,1710 ± 0,0790 | 0,2428 ± 0,1040 | 0,2234 ± 0,0983 | **0,9208 ± 0,1056** | 0,0792 | 0,0101 ± 0,0087 |
| `df` | 0,2127 ± 0,1542 | 0,3097 ± 0,1906 | 0,2843 ± 0,1838 | **0,8440 ± 0,2270** | 0,1560 | 0,0087 ± 0,0083 |
| `bkl` | 0,2486 ± 0,1480 | 0,3363 ± 0,1760 | 0,3121 ± 0,1708 | **0,7958 ± 0,2472** | 0,2042 | 0,0098 ± 0,0102 |
| `vasc` | 0,2922 ± 0,1610 | 0,4387 ± 0,2114 | 0,4018 ± 0,2019 | **0,6987 ± 0,2714** | 0,3013 | 0,0044 ± 0,0038 |
| `mel` | 0,3262 ± 0,1654 | 0,4317 ± 0,1975 | 0,4041 ± 0,1915 | **0,6597 ± 0,2901** | 0,3403 | 0,0071 ± 0,0063 |
| `nv` | **0,6499 ± 0,1869** | **0,7757 ± 0,1836** | **0,7489 ± 0,1871** | 0,1851 ± 0,2549 | **0,8149** | 0,0056 ± 0,0047 |

> **Bukti Adaptasi Nyata:** Jaringan membedakan skala spasial dan porsi *sentinel* secara kontras antar kelas: $w_{\text{local}}$ sangat tinggi pada lesi bertekstur/berbatas lokal (`akiec 0,9576`, `bcc 0,9208`, `df 0,8440`, `bkl 0,7958`, `vasc 0,6987`, `mel 0,6597`) dan rendah pada `nv` (`0,1851`, sehingga $w_{\text{broad}} = 0{,}8149$ mendominasi), sedangkan *sentinel* $s(x)$ tinggi pada `nv` (`0,7489`) dan moderat/rendah pada kelas lokal untuk menjaga keutuhan fitur *backbone* *pretrained*.

### 3.5 Perbandingan dengan Arsitektur Pembanding — Seed 42 ([`pembanding_ringkasan.csv`](results/comparison_models/pembanding_ringkasan.csv))

| Model | Params (M) | Accuracy | Macro-F1 | AUC | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| **MobileNetV3-Small (Model A)** | **1,525** | 0,7877 *(3-seed)* | 0,5871 *(3-seed)* | 0,9314 | **5,72** |
| **MobileNetV3-Small + Adaptive Attention (Model B)** | **1,588** | 0,7915 *(3-seed)* | 0,6030 *(seed 42: 0,6243)* | 0,9212 | 7,03 |
| MobileNetV3-Large *(pembanding, seed 42)* | 4,211 | 0,8136 | 0,6731 | 0,9427 | 6,25 |
| EfficientNet-B0 *(pembanding, seed 42)* | 4,017 | 0,8109 | 0,7041 | 0,9570 | 8,26 |

Model B beroperasi dengan **~2,6× lebih sedikit parameter** dibanding *MobileNetV3-Large* (`4,21M`) maupun *EfficientNet-B0* (`4,02M`), sehingga tetap mempertahankan profil sangat ringan (*lightweight*).

---

## 4. Visualisasi Kunci

![Visualisasi Adaptive Attention dan Grad-CAM](results/adaptive_attention/attention_visual.png)

![Perbandingan F1 per Kelas](results/adaptive_attention/f1_per_kelas.png)

Visualisasi lainnya tersedia di [`results/adaptive_attention/`](results/adaptive_attention/):
- [`distribusi_kelas.png`](results/adaptive_attention/distribusi_kelas.png)
- [`perbandingan_praproses.png`](results/adaptive_attention/perbandingan_praproses.png)
- [`kurva_training.png`](results/adaptive_attention/kurva_training.png)
- [`confusion_matrix.png`](results/adaptive_attention/confusion_matrix.png)
- [`distribusi_gerbang_adaptif.png`](results/adaptive_attention/distribusi_gerbang_adaptif.png)

---

## 5. Cara Menjalankan di Google Colab

1. Buka [kaggle.com](https://www.kaggle.com) → **Settings** → **API** → **Create New Token** untuk mendapatkan `KAGGLE_USERNAME` dan `KAGGLE_KEY` Anda.
2. Buka [colab.research.google.com](https://colab.research.google.com) → **Upload** → pilih [`notebooks/HAM10000_Adaptive_Attention.ipynb`](notebooks/HAM10000_Adaptive_Attention.ipynb).
3. Menu **Runtime → Change runtime type → T4 GPU** → *Save*.
4. Masukkan kredensial Kaggle Anda pada **CELL 1** (atau melalui *Colab Secrets* / variabel lingkungan `KAGGLE_USERNAME` & `KAGGLE_KEY`).
5. Jalankan **CELL 1** sampai **CELL 25** secara berurutan:
   - Untuk uji coba awal (±20 menit), set `QUICK_MODE = True` di **CELL 2**.
   - Untuk eksperimen penuh sesuai proposal (**3 seed: 42, 1337, 2024; 25 epoch**), set `QUICK_MODE = False`.

---

## 6. Peta Sel & Keluaran

| CELL | Isi | Keluaran utama di [`results/adaptive_attention/`](results/adaptive_attention/) |
|---|---|---|
| 1–4 | Setup Kaggle, konfigurasi `CFG`, metadata, split per-`lesion_id` | [`distribusi_kelas.png`](results/adaptive_attention/distribusi_kelas.png), verifikasi anti-kebocoran |
| 5–7 | Center crop 450×450 → resize 256, augmentasi minoritas, bobot lunak | [`perbandingan_praproses.png`](results/adaptive_attention/perbandingan_praproses.png) |
| 8–12 | `AdaptiveAttention`, `SkinNet`, `FocalLoss`, `evaluasi()`, `train_satu_run()` | Titik nol (`0,0623`) & verifikasi dimensi/parameter |
| 13 | Ablation study: Model A vs Model B × 3 seed | Bobot terbaik berdasarkan macro-F1 validasi |
| 14–20 | Tabel mean ± std, kurva training, confusion matrix, F1 per kelas, melanoma, McNemar, overfitting | [`tabel1_perbandingan.csv`](results/adaptive_attention/tabel1_perbandingan.csv) s.d. [`tabel7_overfitting.csv`](results/adaptive_attention/tabel7_overfitting.csv), [`kurva_training.png`](results/adaptive_attention/kurva_training.png), [`confusion_matrix.png`](results/adaptive_attention/confusion_matrix.png), [`f1_per_kelas.png`](results/adaptive_attention/f1_per_kelas.png) |
| 21 | Visualisasi $M_s$, Grad-CAM, dan statistik gerbang adaptif seluruh data uji | [`attention_visual.png`](results/adaptive_attention/attention_visual.png), [`distribusi_gerbang_adaptif.png`](results/adaptive_attention/distribusi_gerbang_adaptif.png), [`tabel_gerbang_adaptif.csv`](results/adaptive_attention/tabel_gerbang_adaptif.csv) |
| 22 | *(Opsional)* Studi 5 strategi ketidakseimbangan kelas | `tabel8_studi_konfigurasi.csv`, `studi_konfigurasi.png` |
| 23–25 | Simpan `.pt`/`.json`/`.npz`, verifikasi muat ulang 100%, ringkasan laporan | [`ringkasan.json`](results/adaptive_attention/ringkasan.json) |

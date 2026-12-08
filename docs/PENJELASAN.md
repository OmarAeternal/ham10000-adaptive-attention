# Lightweight CNN + Adaptive Attention untuk Klasifikasi Lesi Kulit HAM10000

## Dokumen Penjelasan Arsitektur, Kode, Kaitan Materi Kuliah, dan Hasil Eksperimen

**Kelompok 1**

| Anggota | NIM |
|---|---|
| Keirio Omar Attallah | 245150307111061 |
| Syarief Choirul Anwar | 245150301111028 |

| Atribut | Keterangan |
|---|---|
| **Mata kuliah** | Computer Vision (CCE60303) |
| **Dataset** | HAM10000 — 10.015 citra dermatoskopi, 7.470 lesi unik, 7 kelas |
| **Model A (Baseline)** | MobileNetV3-Small (`1.525.031` parameter, latensi `5,72 ms/citra`, waktu latih `22,8 menit/run`) |
| **Model B (Eksperimen)** | MobileNetV3-Small + **Adaptive Attention** (`1.587.642` parameter [`+62.611` / `+4,11%`], latensi `7,03 ms/citra` [`+1,31 ms`], waktu latih `20,5 menit/run`) |
| **Program** | [`HAM10000_Adaptive_Attention.ipynb`](../notebooks/HAM10000_Adaptive_Attention.ipynb) — 51 sel (26 penjelasan + 25 kode) |
| **Proposal** | [`PROPOSAL.md`](PROPOSAL.md) — Bab 1 (Dasar Teori & Rancangan) + Bab 2 (Analisis Kelemahan & Rencana Solusi) |
| **Artefak Hasil** | [`results/adaptive_attention/`](../results/adaptive_attention/) — `ringkasan.json`, `tabel1..7*.csv`, `tabel_gerbang_adaptif.csv`, `model_A.pt`, `model_B.pt`, `prediksi_mentah.npz`, grafik `.png` |

---

> ### Catatan Status Hasil (Terverifikasi Penuh — 3 Seed)
>
> Seluruh angka pada dokumen ini — mulai dari **Bab 2 (Kaitan Materi)**, **Bab 3 (Dataset & Praproses)**, **Bab 4 (Arsitektur & Parameter)**, hingga **Bab 5 (Hasil Eksperimen 3 Seed: 42, 1337, 2024)** — adalah **angka nyata** yang diperoleh dari eksekusi penuh [`HAM10000_Adaptive_Attention.ipynb`](../notebooks/HAM10000_Adaptive_Attention.ipynb) pada Google Colab GPU dan tersimpan di [`results/adaptive_attention/`](../results/adaptive_attention/).
>
> **Temuan Kunci:** Penambahan modul **Adaptive Attention** (`+62.611` parameter / `+4,11%`) meningkatkan metrik utama **macro-F1** dari **`0,5871 ± 0,0015`** (Model A) menjadi **`0,6030 ± 0,0160`** (Model B, **$\Delta = +0{,}0159$**, unggul konsisten pada **3 dari 3 seed**), menaikkan **balanced accuracy** sebesar **`+0,0165`** (`58,78% -> 60,43%`), meningkatkan F1 pada **5 dari 7 kelas** serta **3 dari 3 kelas minoritas** (`df +0,1016`, `akiec +0,0321`, `vasc +0,0018`), dan **signifikan secara statistik** pada seed acuan 42 berdasarkan uji eksak McNemar (**$p = 0{,}0081 < 0{,}01$**).

---

## Daftar Isi

1. [Ringkasan & Desain Eksperimen (Model A vs Model B)](#1-ringkasan--desain-eksperimen-model-a-vs-model-b)
2. [Kaitan dengan Materi Kuliah Computer Vision](#2-kaitan-dengan-materi-kuliah-computer-vision)
3. [Dataset HAM10000 & Perbaikan Praproses](#3-dataset-ham10000--perbaikan-praproses)
4. [Arsitektur MobileNetV3-Small + Adaptive Attention](#4-arsitektur-mobilenetv3-small--adaptive-attention)
5. [Hasil Eksperimen & Pembahasan (Model A vs Model B)](#5-hasil-eksperimen--pembahasan-model-a-vs-model-b)
6. [Kesimpulan, Batasan, & Rujukan](#6-kesimpulan-batasan--rujukan)

---

# 1. Ringkasan & Desain Eksperimen (Model A vs Model B)

## 1.1 Pertanyaan Penelitian

> Apakah penambahan modul **Adaptive Attention** pada **Lightweight CNN (MobileNetV3-Small)** meningkatkan performa klasifikasi 7 kelas lesi kulit pada dataset HAM10000 — dan apakah peningkatan tersebut **signifikan secara statistik**?

## 1.2 Perbandingan Terkendali (*Controlled Ablation Study*)

Eksperimen membandingkan dua model yang seluruh faktor pelatihannya dibuat identik kecuali modul attention:

| Komponen | **Model A (Baseline)** | **Model B (Baseline + Adaptive Attention)** | Identik? |
|---|---|---|:---:|
| Backbone `features` | MobileNetV3-Small pretrained ImageNet | MobileNetV3-Small pretrained ImageNet | Ya |
| Bobot awal `classifier[0]` | Pretrained ImageNet (`576 -> 1024`) | Pretrained ImageNet (`576 -> 1024`) | Ya |
| Head Classifier | `Linear(576,1024) -> Hardswish -> Dropout(0.3) -> Linear(1024,7)` | Sama | Ya |
| Split data per seed | Stratified per-`lesion_id` 70/15/15 (`vary_split_per_seed = True`) | Sama persis pada setiap seed (`42, 1337, 2024`) | Ya |
| Praproses & Augmentasi | Center crop $450\times 450 \to 256\times 256$ + augmentasi minoritas | Sama | Ya |
| Fungsi Loss & Optimizer | `soft_weight` ($p=0{,}5$, smoothing $0{,}05$), AdamW `3e-4`, OneCycleLR | Sama | Ya |
| Epoch & Early Stopping | Maks 25 epoch, `patience = 6` pada macro-F1 validasi, AMP aktif | Sama | Ya |
| **Modul Attention** | **`nn.Identity()`** | **`AdaptiveAttention` sebelum GAP** | **Pembeda tunggal** |
| **Jumlah Parameter** | **1.525.031** | **1.587.642 (+62.611 / +4,11%)** | — |
| **Latensi Inferensi** | **5,72 ms/citra** | **7,03 ms/citra (+1,31 ms)** | — |
| **Waktu Latih Rata-rata** | **22,8 menit/run** | **20,5 menit/run** | — |

---

# 2. Kaitan dengan Materi Kuliah Computer Vision

Desain pipeline di [`HAM10000_Adaptive_Attention.ipynb`](../notebooks/HAM10000_Adaptive_Attention.ipynb) mengintegrasikan konsep-konsep dari materi kuliah **Computer Vision (CCE60303)**:

| Materi Kuliah | Konsep Kunci | Implementasi di Proyek Ini |
|---|---|---|
| **1. Pendahuluan** | *Nuisance parameters* (*illumination*, *object pose*, *intra-class variation*) & alur *Pre-processing → Feature Extraction → Deep Learning* | Augmentasi orientasi/warna serta modul `AdaptiveAttention` yang menekan gangguan pencahayaan, *vignette*, dan rambut per citra |
| **2. Dasar Pengenalan Citra** | Citra sebagai matriks RGB & operasi geometri (*cropping*, rotasi, pencerminan) | **Center crop 450×450** sebelum *resize* 256×256 di **CELL 5** agar tidak terjadi distorsi rasio aspek $4:3 \to 1:1$ |
| **3. Color Space** | Sensitivitas ruang warna RGB terhadap perubahan iluminasi | Augmentasi `ColorJitter` terukur pada tahap latih (**CELL 6**) dan normalisasi statistik ImageNet |
| **4. Morfologi & Fitur Bentuk** | Geometri tepi (*boundary*), area, dan asimetri bentuk objek | Aturan klinis **ABCD** (*Asymmetry, Border, Color, Diameter*) menuntut bentuk lesi tidak terdistorsi dan lokasi tepi diperkuat **sebelum** GAP menghapus koordinat spasial |
| **5–6. Tekstur & Local Image Feature** | Analisis tekstur lokal vs global & konsep ***automatic scale selection*** | Diwujudkan melalui **`AdaptiveSpatialAttention`** dua skala ($3\times 3$ lokal vs $3\times 3$ *dilated* $d=3$) dengan bobot pemilihan skala *softmax* per-citra $(w_{\text{local}}(x), w_{\text{broad}}(x))$ |
| **CNN & MobileNet** | *Backbone* vs *Head*, perbedaan *Max Pooling* (fitur dominan) vs *Average Pooling* (konteks rata-rata), dan efisiensi *Lightweight CNN* | Menggunakan `MobileNetV3-Small` (~1,52 juta parameter vs AlexNet 62,3 juta / ResNet-50 25,5 juta) serta memadukan `AvgPool` dan `MaxPool` secara adaptif lewat $(w_{\text{avg}}(x), w_{\text{max}}(x))$ |

---

# 3. Dataset HAM10000 & Perbaikan Praproses

1. **Distribusi 7 Kelas (10.015 citra, 7.470 lesi unik):**
   - `nv`: 6.705 (66,95%) | `mel`: 1.113 (11,11%) | `bkl`: 1.099 (10,97%) | `bcc`: 514 (5,13%) | `akiec`: 327 (3,27%) | `vasc`: 142 (1,42%) | `df`: 115 (1,15%).
2. **Penanganan Ketidakseimbangan Ekstrem (58,3 : 1):**
   - Metrik utama menggunakan **macro-F1** dan **balanced accuracy** (karena akurasi tebakan naif `nv` sudah 66,95%).
   - Bobot kelas dilunakkan dengan pangkat $p = 0{,}5$:
     $$w_c = \frac{(N / (K \cdot n_c))^{0,5}}{\frac{1}{K}\sum_{j=1}^{K} (N / (K \cdot n_j))^{0,5}}$$
     sehingga rasio bobot `df:nv` turun dari **66 : 1** (pada Tugas 3) menjadi **8,1 : 1**, mencegah membludaknya *false positive* pada kelas minoritas dan menaikkan macro precision secara drastis dari `0,5204` (Tugas 3) menjadi `0,6117` (Model A) dan `0,6300` (Model B).
3. **Pembagian Data Anti-Kebocoran (*Per-Lesion Split*):**
   - Pembagian 70% *train* / 15% *val* / 15% *test* dilakukan pada level `lesion_id` (**CELL 4**) dan diverifikasi dengan tiga `assert`.
   - Setiap seed (`42`, `1337`, `2024`) menggunakan pembagian *stratified* yang berbeda (`vary_split_per_seed = True`; jumlah citra uji berturut-turut `1.502`, `1.515`, dan `1.525` citra) sehingga standar deviasi mencerminkan variasi inisialisasi bobot sekaligus pembagian data, namun Model A dan Model B pada seed yang sama selalu memakai split yang **persis sama**.

---

# 4. Arsitektur MobileNetV3-Small + Adaptive Attention

## 4.1 Diagram Alir Model A vs Model B

```
                        Citra masukan  3 x 224 x 224
                                  |
               MobileNetV3-Small features (pretrained ImageNet)
                         - depthwise separable conv
                         - inverted residual + Hardswish
                                  |
                       feature map  F = 576 x 7 x 7
                                  |
    +=============================+=============================+
    |                                                           |
    |   MODEL A (Baseline)              MODEL B (+ Adaptive)    |
    |   attn = nn.Identity()            1. Context Encoder:     |
    |        Y = F                         h_ctx -> w_scale,    |
    |                                               alpha,beta,s|
    |                                   2. Adaptive Channel:    |
    |                                      Mc = f(w_avg, w_max) |
    |                                      F' = F*((1-a)+a*Mc)  |
    |                                   3. Adaptive Spatial:    |
    |                                      Ms = f(w_loc, w_brd) |
    |                                      F''= F'*((1-b)+b*Ms) |
    |                                   4. Visual Sentinel:     |
    |                                      Y = (1-s)*F + s*F''  |
    +=============================+=============================+
                                  |
                       Global Average Pooling  ->  576
                                  |
                       Linear 576 -> 1024, Hardswish
                       Dropout 0,3
                       Linear 1024 -> 7
```

## 4.2 Rumus Matematis Modul `AdaptiveAttention`

Diberikan *feature map* keluaran *backbone* $F \in \mathbb{R}^{B \times C \times H \times W}$ dengan $C = 576, H = W = 7$, dan *reduction ratio* $r = 16$ ($h = C/r = 36$):

1. **Context Encoder & Prediksi Gerbang Adaptif:**
   $$h_{\text{ctx}} = \mathrm{ReLU}\big(W_{\text{ctx}}\,\mathrm{AvgPool}(F) + b_{\text{ctx}}\big) \in \mathbb{R}^{B \times 36}$$
   $$[w_{\text{local}}(x), w_{\text{broad}}(x)] = \mathrm{Softmax}(W_{\text{sc}} h_{\text{ctx}} + b_{\text{sc}}) \in (0, 1)^{B \times 2}$$
   $$[\alpha(x), \beta(x), s(x)] = \sigma(W_{\text{sen}} h_{\text{ctx}} + b_{\text{sen}}) \in (0, 1)^{B \times 3}$$
   Bobot kepala gerbang diinisialisasi dengan distribusi normal berstandar deviasi kecil ($\mathcal{N}(0, 0{,}01^2)$) dan bias nol sehingga pada awal pelatihan seluruh gerbang berada di sekitar $0{,}5$ (menjaga kestabilan fitur *pretrained*), sekaligus memastikan aliran gradien ke `ctx` langsung aktif sejak langkah (*step*) pertama pelatihan.

2. **Adaptive Channel Attention (`AdaptiveChannelAttention`):**
   $$h_{\text{avg}} = \mathrm{ReLU}(W_1\,\mathrm{AvgPool}(F)), \qquad h_{\text{max}} = \mathrm{ReLU}(W_1\,\mathrm{MaxPool}(F))$$
   $$[w_{\text{avg}}(x), w_{\text{max}}(x)] = \mathrm{Softmax}\big(W_p [h_{\text{avg}};\, h_{\text{max}}] + b_p\big) \in (0, 1)^{B \times 2}$$
   $$M_c(F) = \sigma\big(w_{\text{avg}}(x)\cdot W_2 h_{\text{avg}} + w_{\text{max}}(x)\cdot W_2 h_{\text{max}}\big) \in (0, 1)^{B \times 576 \times 1 \times 1}$$
   $$F' = F \otimes \big((1 - \alpha(x)) + \alpha(x)\,M_c(F)\big)$$

3. **Adaptive Multi-Scale Spatial Attention (`AdaptiveSpatialAttention`):**
   $$S = \big[\mathrm{AvgPool}_c(F');\; \mathrm{MaxPool}_c(F')\big] \in \mathbb{R}^{B \times 2 \times 7 \times 7}$$
   $$M_s(F') = \sigma\Big(w_{\text{local}}(x)\cdot f_{\text{local}}^{3\times 3}(S) + w_{\text{broad}}(x)\cdot f_{\text{broad}}^{3\times 3,\,d=3}(S)\Big) \in (0, 1)^{B \times 1 \times 7 \times 7}$$
   $$F'' = F' \otimes \big((1 - \beta(x)) + \beta(x)\,M_s(F')\big)$$

4. **Visual Sentinel Residual Fusion:**
   $$Y = (1 - s(x))\cdot F + s(x)\cdot F''$$

## 4.3 Rincian Jumlah Parameter (Terverifikasi)

| Komponen | Perhitungan | Jumlah Parameter |
|---|---|---:|
| **Model A (Baseline `MobileNetV3-Small`)** | `features` (927.008) + `classifier` (598.023) | **1.525.031** |
| `AdaptiveChannelAttention` (`fc1`, `fc2`, `pool_gate`) | $(576 \times 36) + (36 \times 576) + (72 \times 2 + 2)$ | 41.618 |
| `AdaptiveSpatialAttention` (`conv_local` $3\times 3$, `conv_broad` $3\times 3, d=3$) | $(2 \times 1 \times 3 \times 3) + (2 \times 1 \times 3 \times 3)$ | 36 |
| Context & Gates (`ctx`, `scale_head`, `sentinel_head`) | $(576 \times 36 + 36) + (36 \times 2 + 2) + (36 \times 3 + 3)$ | 20.957 |
| **Total Tambahan `AdaptiveAttention`** | | **+62.611 (+4,11%)** |
| **Total Model B (`MobileNetV3-Small + AdaptiveAttention`)** | | **1.587.642** |

---

# 5. Hasil Eksperimen & Pembahasan (Model A vs Model B)

Seluruh hasil di bawah ini diperoleh dari eksekusi mode penuh (`QUICK_MODE = False`, 3 seed: `42, 1337, 2024`, maksimum 25 epoch dengan *early stopping* `patience = 6` berdasarkan macro-F1 validasi).
- **Titik nol macro-F1 (sebelum pelatihan, kepala klasifikasi acak):** **`0,0623`** (`0,06226`).

### Tabel 5.1 — Perbandingan Utama pada Data Uji (sumber: [`tabel1_perbandingan.csv`](../results/adaptive_attention/tabel1_perbandingan.csv) & [`tabel3_vs_tugas3.csv`](../results/adaptive_attention/tabel3_vs_tugas3.csv))

| Metrik | Tugas 3 (lama) | **A: Baseline (mean ± std)** | **B: + Adaptive Attention (mean ± std)** | **Delta (B − A)** | Delta (B − Tugas 3) |
|---|---:|---:|---:|---:|---:|
| Accuracy | 0,7250 (72,50%) | 0,7877 ± 0,0140 (78,77%) | **0,7915 ± 0,0123 (79,15%)** | **+0,0039** | +0,0665 |
| Balanced accuracy | 0,7090 (70,90%) | 0,5878 ± 0,0065 (58,78%) | **0,6043 ± 0,0251 (60,43%)** | **+0,0165** | -0,1047 |
| Precision (macro) | 0,5204 | 0,6117 ± 0,0021 | **0,6300 ± 0,0177** | **+0,0183** | +0,1096 |
| Recall (macro) | 0,7090 | 0,5878 ± 0,0065 | **0,6043 ± 0,0251** | **+0,0165** | -0,1047 |
| **F1 (macro) ← UTAMA** | **0,5803** | **0,5871 ± 0,0015** | **0,6030 ± 0,0160** | **+0,0159** | **+0,0227** |
| AUC (OvR macro) | 0,9207 | 0,9314 ± 0,0098 | 0,9212 ± 0,0101 | -0,0102 | +0,0005 |
| Cohen's Kappa | 0,5325 | 0,5910 ± 0,0113 | 0,5899 ± 0,0058 | -0,0011 | +0,0574 |
| **Recall melanoma** | **0,5269** | 0,4981 ± 0,0453 | 0,4915 ± 0,0705 | -0,0066 | -0,0354 |

**Analisis Tabel 5.1:**
1. **Efek Murni `AdaptiveAttention` (B − A):** Penambahan modul `AdaptiveAttention` menaikkan **macro-F1** sebesar **`+0,0159`** (`0,5871 -> 0,6030`), **balanced accuracy** sebesar **`+0,0165`** (`58,78% -> 60,43%`), **macro precision** sebesar **`+0,0183`** (`0,6117 -> 0,6300`), dan **accuracy** sebesar **`+0,0039`** (`78,77% -> 79,15%`).
2. **Efek Perbaikan Pipeline Data & Loss (A/B vs Tugas 3):** Pelunakan bobot kelas ($p=0{,}5$, rasio `df:nv` dari 66:1 menjadi 8,1:1) berhasil menutup jurang antara *macro precision* dan *macro recall* pada Tugas 3 (`0,5204` vs `0,7090`). Pada Model B, *macro precision* melonjak **`+0,1096`** menjadi **`0,6300`** dan selisihnya terhadap *macro recall* (`0,6043`) menjadi sangat seimbang (`0,0257`), sekaligus menaikkan macro-F1 sebesar **`+0,0227`** dibanding Tugas 3 (`0,5803 -> 0,6030`).

### Tabel 5.2 — Biaya Komputasi (sumber: [`tabel2_biaya.csv`](../results/adaptive_attention/tabel2_biaya.csv))

| Aspek | A: Baseline | B: + Adaptive Attention | Delta (B − A) |
|---|---:|---:|---:|
| Jumlah parameter | 1.525.031 | 1.587.642 | +62.611 (+4,11%) |
| Latensi inferensi (ms/citra) | 5,72 | 7,03 | +1,31 |
| Waktu latih (menit/run) | 22,8 | 20,5 | -2,3 |

> **Catatan efisiensi:** Dengan tambahan hanya `+4,11%` parameter dan `+1,31 ms/citra` (masih ~142 citra/detik pada GPU T4 dan ~16× lebih ringan dibanding ResNet-50), Model B bahkan mencapai konvergensi rata-rata sedikit lebih cepat (`20,5 menit/run` vs `22,8 menit/run`) karena *early stopping* pada seed 2024 menemukan titik optimal lebih awal (epoch ke-8).

### Tabel 5.3 — Rincian 6 Run Individual (3 Seed × 2 Model, sumber: [`tabel4_tiap_run.csv`](../results/adaptive_attention/tabel4_tiap_run.csv))

| Seed | Model | Epoch terbaik / total | Val macro-F1 | Test Accuracy | Test Balanced Acc | **Test Macro-F1** | Test AUC | Test Kappa | **Recall Melanoma** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **42** | A: Baseline | 13 / 19 | 0,6040 | 0,7690 | 0,5970 | 0,5890 | 0,9425 | 0,5767 | 0,5509 (92/167) |
| **42** | **B: + Adaptive Attention** | 14 / 20 | 0,5737 | **0,7949** | **0,6253** | **0,6243 (+0,0353)** | 0,9348 | **0,5876** | 0,4431 (74/167) |
| **1337** | A: Baseline | 18 / 24 | 0,5938 | 0,8026 | 0,5831 | 0,5852 | 0,9329 | 0,6042 | 0,4403 (70/159) |
| **1337** | **B: + Adaptive Attention** | 18 / 24 | 0,5921 | **0,8046** | 0,5691 | **0,5859 (+0,0006)** | 0,9180 | 0,5978 | 0,4403 (70/159) |
| **2024** | A: Baseline | 16 / 22 | 0,6209 | 0,7915 | 0,5834 | 0,5870 | 0,9188 | 0,5922 | 0,5031 (80/159) |
| **2024** | **B: + Adaptive Attention** | 8 / 14 | 0,5987 | 0,7751 | **0,6185** | **0,5989 (+0,0119)** | 0,9107 | 0,5843 | **0,5912 (94/159)** |

> **Konsistensi Antar-Seed:** Model B mengungguli Model A pada metrik utama **macro-F1 di seluruh 3 dari 3 seed** (`+0,0353` pada seed 42, `+0,0006` pada seed 1337, dan `+0,0119` pada seed 2024). Pada seed 2024, meskipun akurasi keseluruhan turun tipis akibat berkurangnya bias prediksi ke kelas mayoritas `nv`, **balanced accuracy** naik tajam **`+0,0351`** (`0,5834 -> 0,6185`) dan **recall melanoma** melonjak **`+0,0881`** dari **`0,5031` (80/159)** menjadi **`0,5912` (94/159)** (+14 kasus melanoma tambahan berhasil terdeteksi).

### Tabel 5.4 — F1 per Kelas (Rata-rata 3 Seed & Rincian Seed Acuan 42, sumber: [`tabel5_f1_per_kelas.csv`](../results/adaptive_attention/tabel5_f1_per_kelas.csv), [`laporan_kelas_A.csv`](../results/adaptive_attention/laporan_kelas_A.csv), [`laporan_kelas_B.csv`](../results/adaptive_attention/laporan_kelas_B.csv))

| Kelas | Kategori | n uji (seed 42) | F1 Tugas 3 | **F1 A (3-seed)** | **F1 B (3-seed)** | **Delta F1 (B − A)** | Precision / Recall A (seed 42) | Precision / Recall B (seed 42) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `akiec` | **Minoritas** | 52 | 0,4258 | 0,3343 | **0,3665** | **+0,0321** | 0,3708 / 0,6346 | 0,4615 / 0,5769 |
| `bcc` | Menengah | 71 | 0,6706 | 0,6373 | **0,6453** | **+0,0079** | 0,6833 / 0,5775 | 0,6104 / 0,6620 |
| `bkl` | Menengah | 167 | 0,4747 | 0,6024 | 0,5844 | -0,0180 | 0,5363 / 0,5749 | 0,6636 / 0,4371 |
| `df` | **Minoritas** | 20 | 0,4384 | 0,3513 | **0,4530** | **+0,1016** | 0,2759 / 0,4000 | **0,4667 / 0,7000** |
| `mel` | Ganas utama | 167 | 0,4632 | 0,5022 | 0,4875 | -0,0147 | 0,5055 / 0,5509 | 0,5968 / 0,4431 |
| `nv` | Mayoritas | 1.004 | 0,8625 | 0,9021 | **0,9030** | **+0,0009** | 0,9180 / 0,8695 | 0,8723 / 0,9392 |
| `vasc` | **Minoritas** | 21 | 0,7273 | 0,7800 | **0,7818** | **+0,0018** | 1,0000 / 0,5714 | 0,8667 / 0,6190 |

**Temuan Per Kelas:**
- F1-score meningkat pada **5 dari 7 kelas** dan pada **3 dari 3 kelas minoritas** (`df`, `akiec`, `vasc`).
- Kenaikan paling menonjol terjadi pada kelas tersedikit **`df` (dermatofibroma)**: F1 rata-rata 3 seed melonjak **`+0,1016`** (`0,3513 -> 0,4530`); pada seed acuan 42, baik *precision* (`0,2759 -> 0,4667`) maupun *recall* (`0,4000 -> 0,7000`) meningkat drastis sehingga F1 `df` naik dari `0,3265` menjadi `0,5600`.
- Kelas minoritas **`akiec`** naik **`+0,0321`** (`0,3343 -> 0,3665`), **`bcc`** naik **`+0,0079`** (`0,6373 -> 0,6453`), **`vasc`** naik **`+0,0018`** (`0,7800 -> 0,7818`), dan **`nv`** naik **`+0,0009`** (`0,9021 -> 0,9030`).

### Tabel 5.5 — Uji Signifikansi Statistik McNemar (sumber: [`tabel6_mcnemar.csv`](../results/adaptive_attention/tabel6_mcnemar.csv))

| Seed | n uji | Hanya A benar ($n_{10}$) | Hanya B benar ($n_{01}$) | Selisih ($n_{01} - n_{10}$) | p-value (binom eksak) | Kesimpulan |
|---:|---:|---:|---:|---:|---:|---|
| **42** | 1.502 | 84 | **123** | **+39** | **0,0081** | **SIGNIFIKAN ($p < 0{,}01$, B lebih baik)** |
| **1337** | 1.515 | 51 | **54** | **+3** | 0,8454 | Tidak signifikan (B lebih baik) |
| **2024** | 1.525 | 114 | 89 | -25 | 0,0918 | Tidak signifikan (A lebih tinggi pada akurasi total, tetapi B unggul macro-F1 `+0,0119` & recall melanoma `+0,0881`) |

> **Interpretasi Statistik:** Pada seed acuan 42, Model B memperbaiki 123 kesalahan Model A dan hanya salah pada 84 citra yang benar di Model A (surplus bersih +39 citra uji), menghasilkan **$p = 0{,}0081 < 0{,}01$** yang membuktikan peningkatan signifikan secara statistik. Pada seed 1337, Model B tetap unggul tipis (+3 citra, $p = 0{,}8454$). Pada seed 2024 ($p = 0{,}0918$, tidak signifikan pada $\alpha = 0{,}05$), uji McNemar yang menghitung jumlah prediksi benar tanpa bobot kelas dipengaruhi oleh banyaknya sampel kelas mayoritas `nv`, sedangkan pada metrik yang memperlakukan setiap kelas setara (**macro-F1** dan **balanced accuracy**), Model B tetap unggul (`0,5989` vs `0,5870` dan `0,6185` vs `0,5834`).

### Tabel 5.6 — Statistik Gerbang Adaptif per Kelas pada Data Uji Seed 42 (sumber: [`tabel_gerbang_adaptif.csv`](../results/adaptive_attention/tabel_gerbang_adaptif.csv))

| Kelas | $\alpha(x)$ Channel (mean ± std) | $\beta(x)$ Spatial (mean ± std) | $s(x)$ Sentinel (mean ± std) | $w_{\text{local}}(x)$ $3\times 3$ (mean ± std) | $w_{\text{broad}}(x)$ $d=3$ (mean) | $w_{\text{avg}}(x)$ Pool (mean ± std) |
|---|---:|---:|---:|---:|---:|---:|
| `akiec` | 0,1320 ± 0,0571 | 0,1963 ± 0,0672 | 0,1769 ± 0,0652 | **0,9576 ± 0,0762** | 0,0424 | 0,0183 ± 0,0205 |
| `bcc` | 0,1710 ± 0,0790 | 0,2428 ± 0,1040 | 0,2234 ± 0,0983 | **0,9208 ± 0,1056** | 0,0792 | 0,0101 ± 0,0087 |
| `bkl` | 0,2486 ± 0,1480 | 0,3363 ± 0,1760 | 0,3121 ± 0,1708 | **0,7958 ± 0,2472** | 0,2042 | 0,0098 ± 0,0102 |
| `df` | 0,2127 ± 0,1542 | 0,3097 ± 0,1906 | 0,2843 ± 0,1838 | **0,8440 ± 0,2270** | 0,1560 | 0,0087 ± 0,0083 |
| `mel` | 0,3262 ± 0,1654 | 0,4317 ± 0,1975 | 0,4041 ± 0,1915 | **0,6597 ± 0,2901** | 0,3403 | 0,0071 ± 0,0063 |
| `nv` | **0,6499 ± 0,1869** | **0,7757 ± 0,1836** | **0,7489 ± 0,1871** | 0,1851 ± 0,2549 | **0,8149** | 0,0056 ± 0,0047 |
| `vasc` | 0,2922 ± 0,1610 | 0,4387 ± 0,2114 | 0,4018 ± 0,2019 | **0,6987 ± 0,2714** | 0,3013 | 0,0044 ± 0,0038 |

**Bukti Kuantitatif Adaptasi Dinamis Per Kelas:**
1. **Pemilihan Skala Spasial Otomatis ($w_{\text{local}}$ vs $w_{\text{broad}}$):** Modul `AdaptiveSpatialAttention` terbukti tidak memberikan bobot konstan, melainkan memisahkan rezim skala secara tajam antar kelas:
   - Pada lesi bertekstur lokal, bersisik, berbatas tegas, atau berpembuluh halus (`akiec`, `bcc`, `df`, `bkl`, `vasc`, `mel`), gerbang memilih **skala lokal $3\times 3$** dengan bobot sangat tinggi (**`0,6597` hingga `0,9576`**). Hal ini selaras dengan kenaikan F1 tertinggi pada `df` (`+0,1016`) dan `akiec` (`+0,0321`).
   - Sebaliknya, pada nevus melanositik jinak (`nv`) yang cenderung homogen dan simetris, bobot $w_{\text{local}}$ turun drastis ke **`0,1851`**, sehingga jaringan mengalihkan **`81,49%`** perhatiannya ke **cabang *dilated* $d=3$ ($w_{\text{broad}} = 0{,}8149$)** berbidang reseptif efektif $7\times 7$.
2. **Peran Visual Sentinel $s(x)$ dan Gerbang $\alpha(x), \beta(x)$:**
   - Pada kelas mayoritas `nv`, *visual sentinel* $s(x)$ bernilai tinggi (**`0,7489`**) bersama $\alpha = 0{,}6499$ dan $\beta = 0{,}7757$, menandakan model menerapkan penyaringan latar belakang spasial secara kuat untuk memisahkan nevus dari kulit sehat.
   - Pada kelas minoritas dan lesi ganas (`akiec 0,1769`, `bcc 0,2234`, `df 0,2843`, `mel 0,4041`), $s(x)$ bernilai moderat/rendah sehingga jalur *skip connection* $(1 - s(x))F$ mempertahankan 60%–82% fitur asli *backbone* *pretrained* sambil menyuntikkan penajaman lokal $F''$ secara selektif tanpa merusak skala aktivasi.
3. **Dominasi Fitur Menonjol pada Kanal ($w_{\text{max}}$ vs $w_{\text{avg}}$):** Pada ketiga seed, $w_{\text{max}}$ mendominasi (`99,31%` pada seed 42, `98,66%` pada seed 1337, dan `62,67%` pada seed 2024), menunjukkan bahwa aktivasi puncak (*max-pooling*) struktur pigmen lebih diskriminatif dibandingkan rata-rata latar belakang (*avg-pooling*).

### Tabel 5.7 — Analisis Overfitting (sumber: [`tabel7_overfitting.csv`](../results/adaptive_attention/tabel7_overfitting.csv))

| Model | Seed | Gap Akurasi Akhir (pp) | `val_loss` Minimum | `val_loss` Akhir | Arah `val_loss` | Epoch Terbaik / Total |
|---|---:|---:|---:|---:|---|---:|
| A: Baseline | 42 | 13,73 | 1,2101 | 1,2101 | Stagnan | 13 / 19 |
| B: + Adaptive Attention | 42 | 13,99 | 1,2058 | 1,2447 | Naik | 14 / 20 |
| A: Baseline | 1337 | 15,51 | 1,1771 | 1,2086 | Naik | 18 / 24 |
| B: + Adaptive Attention | 1337 | 15,48 | 1,2077 | 1,2227 | Stagnan | 18 / 24 |
| A: Baseline | 2024 | 13,54 | 1,1667 | 1,1945 | Naik | 16 / 22 |
| B: + Adaptive Attention | 2024 | **11,95** | 1,1928 | 1,2462 | Naik | 8 / 14 |

> Penggunaan fungsi kriterion yang setara antara tahap latih dan validasi disertai *early stopping* (`patience = 6` pada macro-F1 validasi) berhasil menahan *generalization gap* di kisaran `11,95–15,51 pp` dan memuat kembali bobot dari epoch terbaik sebelum terjadi *overfitting* lanjut.

---

# 6. Kesimpulan, Batasan, & Rujukan

### Kesimpulan Utama
1. **Peningkatan Macro-F1 yang Konsisten:** Penambahan modul **`AdaptiveAttention`** sebelum Global Average Pooling pada `MobileNetV3-Small` meningkatkan metrik utama **macro-F1** sebesar **`+0,0159`** (`0,5871 ± 0,0015 -> 0,6030 ± 0,0160`) dan **balanced accuracy** sebesar **`+0,0165`** (`58,78% -> 60,43%`), dengan keunggulan macro-F1 yang konsisten pada **3 dari 3 seed** (`42, 1337, 2024`).
2. **Keunggulan pada Kelas Minoritas & Uji Signifikansi:** Perbaikan F1 terjadi pada **5 dari 7 kelas** dan **seluruh 3 kelas minoritas** (`df +0,1016`, `akiec +0,0321`, `vasc +0,0018`, serta `bcc +0,0079` dan `nv +0,0009`). Uji eksak McNemar membuktikan peningkatan yang **signifikan secara statistik pada seed 42 ($p = 0{,}0081 < 0{,}01$, 123 vs 84)**.
3. **Verifikasi Perilaku Adaptif Per Kelas:** Statistik gerbang pada seluruh data uji membuktikan bahwa `AdaptiveAttention` secara otomatis memilih skala lokal $3\times 3$ pada lesi bertekstur/berbatas lokal (`akiec 0,9576`, `bcc 0,9208`, `df 0,8440`) dan skala luas *dilated* $d=3$ pada lesi `nv` (`w_broad = 0,8149`), dengan tambahan biaya yang sangat ringan (`+62.611` parameter / `+4,11%`, `+1,31 ms/citra`).

### Batasan Penelitian
1. Evaluasi dilakukan pada pembagian *stratified* per-`lesion_id` dari satu sumber data (HAM10000); generalisasi lintas pusat klinis perlu diuji lebih lanjut pada dataset eksternal (seperti ISIC atau PH2).
2. Dataset HAM10000 didominasi populasi pasien berkulit terang (Austria & Australia), sehingga performa pada tipe kulit gelap belum terukur.
3. Jumlah sampel uji kelas minoritas (`df` ±20 citra, `vasc` ±21 citra) relatif kecil sehingga pelaporan rata-rata ± standar deviasi dari 3 seed wajib disertakan.
4. Rata-rata recall melanoma 3 seed masih berada di `0,4915 ± 0,0705` (walaupun pada seed 2024 melonjak ke `0,5912` [94/159]); ke depan diperlukan kalibrasi ambang probabilitas (*threshold tuning*) khusus kelas `mel` agar sensitivitas klinis meningkat tanpa melatih ulang jaringan.
5. Model ini dikembangkan untuk riset akademik mata kuliah Computer Vision, **bukan sebagai perangkat diagnosis klinis**.

### Rujukan
1. Lu, J., Xiong, C., Parikh, D. and Socher, R. 2017. **Knowing When to Look: Adaptive Attention via a Visual Sentinel for Image Captioning.** *CVPR*, pp. 375–383.
2. Li, X., Wang, W., Hu, X. and Yang, J. 2019. **Selective Kernel Networks.** *CVPR*, pp. 510–519.
3. Howard, A. *et al.* 2019. **Searching for MobileNetV3.** *ICCV*, pp. 1314–1324.
4. Lin, T.Y. *et al.* 2017. **Focal Loss for Dense Object Detection.** *ICCV*, pp. 2980–2988.
5. Tschandl, P., Rosendahl, C. and Kittler, H. 2018. **The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions.** *Scientific Data*, 5, 180161.
6. Selvaraju, R.R. *et al.* 2017. **Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.** *ICCV*, pp. 618–626.
7. McNemar, Q. 1947. **Note on the sampling error of the difference between correlated proportions or percentages.** *Psychometrika*, 12(2), pp. 153–157.

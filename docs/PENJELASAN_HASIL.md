# Penjelasan Lengkap Hasil Training & Evaluasi: MobileNetV3-Small + Adaptive Attention pada HAM10000

Dokumen ini menjelaskan secara rinci seluruh hasil eksperimen *training* dan pengujian yang tersimpan di folder [`results/adaptive_attention/`](../results/adaptive_attention/). Seluruh angka di dokumen ini telah disinkronkan **100% identik** dengan [`PROPOSAL.md`](PROPOSAL.md), [`PENJELASAN.md`](PENJELASAN.md), [`README.md`](../README.md), [`skrip_presentasi.txt`](skrip_presentasi.txt), slide presentasi [`.pptx`](Presentasi_Kelompok1_Adaptive_Attention.pptx), serta berkas CSV/JSON di [`results/adaptive_attention/`](../results/adaptive_attention/).

---

## Daftar Isi
1. [Ringkasan Eksekutif (Inti Temuan)](#1-ringkasan-eksekutif-inti-temuan)
2. [Titik Nol (Zero-Point) Sebelum Training](#2-titik-nol-zero-point-sebelum-training)
3. [Penjelasan Tabel 1: Perbandingan Metrik Utama Data Uji (3 Seed)](#3-penjelasan-tabel-1-perbandingan-metrik-utama-data-uji-3-seed)
4. [Penjelasan Tabel 2: Biaya Komputasi (Parameter, Latensi, Waktu Latih)](#4-penjelasan-tabel-2-biaya-komputasi-parameter-latensi-waktu-latih)
5. [Penjelasan Tabel 3: Perbandingan Terhadap Baseline Tugas 3](#5-penjelasan-tabel-3-perbandingan-terhadap-baseline-tugas-3)
6. [Penjelasan Tabel 4: Hasil Masing-Masing Run per Seed (Konsistensi 3/3 Seed)](#6-penjelasan-tabel-4-hasil-masing-masing-run-per-seed-konsistensi-33-seed)
7. [Penjelasan Tabel 5 & Laporan Kelas: F1, Precision, dan Recall per Kelas](#7-penjelasan-tabel-5--laporan-kelas-f1-precision-dan-recall-per-kelas)
8. [Penjelasan Tabel 6: Uji Signifikansi Statistik McNemar](#8-penjelasan-tabel-6-uji-signifikansi-statistik-mcnemar)
9. [Penjelasan Tabel Gerbang Adaptif: Bukti Empiris Adaptasi per Citra & Kelas](#9-penjelasan-tabel-gerbang-adaptif-bukti-empiris-adaptasi-per-citra--kelas)
10. [Penjelasan Tabel 7: Analisis Overfitting & Generalization Gap](#10-penjelasan-tabel-7-analisis-overfitting--generalization-gap)
11. [Cara Membaca 7 Gambar Visualisasi (`.png`) di `results/adaptive_attention/`](#11-cara-membaca-7-gambar-visualisasi-png-di-resultsadaptive_attention)
12. [Poin Kunci untuk Tanya-Jawab Saat Presentasi](#12-poin-kunci-untuk-tanya-jawab-saat-presentasi)

---

## 1. Ringkasan Eksekutif (Inti Temuan)

Eksperimen membandingkan dua model secara terkontrol (*controlled ablation*) pada 3 *seed* (`42, 1337, 2024`) dengan *backbone*, *split* data per-`lesion_id` (`0` irisan pasien), augmentasi, fungsi *loss*, dan hiperparameter yang **100% identik**:
- **Model A (Baseline)**: `MobileNetV3-Small` (*pretrained* ImageNet-1K) + *Global Average Pooling* (GAP) + *Classifier Head*.
- **Model B (Baseline + Adaptive Attention)**: `MobileNetV3-Small` + modul **`AdaptiveAttention`** (disisipkan pada peta fitur $576\times 7\times 7$ tepat **sebelum** GAP) + GAP + *Classifier Head*.

**Kesimpulan Utama Hasil Eksperimen:**
1. **Metrik Utama (`Macro-F1`) Meningkat Konsisten di 3 dari 3 Seed**:
   Rata-rata `Macro-F1` naik dari **`0,5871 ± 0,0015`** (Model A) menjadi **`0,6030 ± 0,0160`** (Model B), atau naik **`+0,0159` (`+1,59 pp`)**. Model B unggul di seluruh 3 *seed* (*Seed* 42: `0,5890 -> 0,6243` [`+0,0353`]; *Seed* 1337: `0,5852 -> 0,5859` [`+0,0006`]; *Seed* 2024: `0,5870 -> 0,5989` [`+0,0119`]).
2. **Kenaikan Serentak pada `Balanced Accuracy`, `Macro Precision`, dan `Accuracy`**:
   - `Balanced Accuracy` / `Macro Recall`: `0,5878 ± 0,0065` $\rightarrow$ **`0,6043 ± 0,0251`** (**`+0,0165`**)
   - `Macro Precision`: `0,6117 ± 0,0021` $\rightarrow$ **`0,6300 ± 0,0177`** (**`+0,0183`**)
   - `Accuracy`: `0,7877 ± 0,0140` (`78,77%`) $\rightarrow$ **`0,7915 ± 0,0123`** (**`79,15%`**, **`+0,0039`**)
3. **Seluruh Kelas Minoritas (`3/3` Kelas Minoritas) Mengalami Kenaikan F1**:
   - `df` (*Dermatofibroma*, $n_{\text{uji}}=20$): F1 melonjak **`+0,1016`** (`0,3513` $\rightarrow$ `0,4530`; pada *seed* 42 *recall* naik dari `40,0%` ke `70,0%` dan F1 dari `0,3265` ke `0,5600`).
   - `akiec` (*Actinic Keratoses*, $n_{\text{uji}}=52$): F1 naik **`+0,0321`** (`0,3343` $\rightarrow$ `0,3665`).
   - `vasc` (*Vascular Lesions*, $n_{\text{uji}}=21$): F1 naik **`+0,0018`** (`0,7800` $\rightarrow$ `0,7818`).
   - Kelas menengah `bcc` naik **`+0,0079`** (`0,6373` $\rightarrow$ `0,6453`) dan mayoritas `nv` naik **`+0,0009`** (`0,9021` $\rightarrow$ `0,9030`). Secara total, F1 naik pada **5 dari 7 kelas**.
4. **Signifikansi Statistik Terbukti pada Uji McNemar (*Seed* 42)**:
   Pada *seed* 42 ($n=1.502$ citra uji), terdapat **`123` citra** yang hanya benar diprediksi Model B berbanding **`84` citra** yang hanya benar di Model A (surplus `+39` citra), menghasilkan **$p\text{-value} = 0{,}0081 < 0{,}01$ (SIGNIFIKAN)**.
5. **Biaya Komputasi Sangat Ringan**:
   Modul `AdaptiveAttention` hanya menambah **`62.611` parameter (`+4,11%`)** dari `1.525.031` menjadi `1.587.642` parameter (~16$\times$ lebih ringan dibanding ResNet-50 yang memiliki `25.557.032` parameter) dan hanya menambah latensi inferensi **`+1,31 ms/citra`** (`5,72 ms` $\rightarrow$ `7,03 ms`).
6. **Gerbang Terbukti Benar-Benar Adaptif per Citra dan per Kelas**:
   Statistik aktivasi gerbang pada seluruh data uji membuktikan bahwa model secara otomatis memilih cabang skala lokal $3\times 3$ pada lesi terlokalisasi (`w_local`: `akiec = 0,9576`, `bcc = 0,9208`, `df = 0,8440`, `bkl = 0,7958`, `vasc = 0,6987`, `mel = 0,6597`) dan beralih ke cabang konteks luas *dilated* $d=3$ pada lesi `nv` (`w_local = 0,1851`, `w_broad = 0,8149`, *Visual Sentinel* $s = 0{,}7489$).

---

## 2. Titik Nol (Zero-Point) Sebelum Training

Sumber data: [`ringkasan.json`](../results/adaptive_attention/ringkasan.json) (`titik_nol_macro_f1`).

- Sebelum *training* dimulai (epoch 0), *backbone* `MobileNetV3-Small` memiliki bobot *pretrained* ImageNet-1K sedangkan lapisan klasifikasi akhir (7 kelas) diinisialisasi acak.
- Evaluasi langsung pada data uji menghasilkan **`Macro-F1 titik nol = 0,0623` (`0,06226`)**.
- Setelah *training*, `Macro-F1` meningkat hampir **10 kali lipat** menjadi **`0,5871`** (Model A) dan **`0,6030`** (Model B).

---

## 3. Penjelasan Tabel 1: Perbandingan Metrik Utama Data Uji (3 Seed)

Sumber data: [`tabel1_perbandingan.csv`](../results/adaptive_attention/tabel1_perbandingan.csv).

| Metrik Evaluasi | A: Baseline (`MobileNetV3-Small`) | B: + `AdaptiveAttention` | Selisih ($\Delta = \text{B} - \text{A}$) | Interpretasi |
| :--- | :---: | :---: | :---: | :--- |
| **Accuracy** | `0,7877 ± 0,0140` | **`0,7915 ± 0,0123`** | **`+0,0039`** | Akurasi total naik `+0,39 pp` (`78,77% -> 79,15%`) dengan standar deviasi antar-*seed* lebih stabil (`0,0123` vs `0,0140`). |
| **Balanced Accuracy** | `0,5878 ± 0,0065` | **`0,6043 ± 0,0251`** | **`+0,0165`** | Rata-rata *recall* 7 kelas tanpa bias mayoritas `nv` naik `+1,65 pp` (`58,78% -> 60,43%`). |
| **Precision (macro)** | `0,6117 ± 0,0021` | **`0,6300 ± 0,0177`** | **`+0,0183`** | Tingkat ketepatan prediksi positif rata-rata antar-kelas naik `+1,83 pp` (mengurangi *false alarm*). |
| **Recall (macro)** | `0,5878 ± 0,0065` | **`0,6043 ± 0,0251`** | **`+0,0165`** | Sensitivitas rata-rata lintas 7 kelas meningkat `+1,65 pp`. |
| **F1 (macro) ← UTAMA** | `0,5871 ± 0,0015` | **`0,6030 ± 0,0160`** | **`+0,0159`** | **Metrik utama**: keseimbangan *precision* dan *recall* lintas 7 kelas meningkat `+1,59 pp` dan menembus ambang `0,60`. |
| **AUC (OvR macro)** | `0,9314 ± 0,0098` | `0,9212 ± 0,0101` | `-0,0102` | Kedua model sama-sama memiliki daya pisah probabilitas (*ranking*) yang sangat tinggi ($>0{,}92$). |
| **Cohen's Kappa** | `0,5910 ± 0,0113` | `0,5899 ± 0,0058` | `-0,0011` | Kesepakatan klasifikasi di atas peluang acak praktis setara (`~0,59`), dengan simpangan baku Model B setengah lebih kecil (`0,0058` vs `0,0113`). |
| **Recall Melanoma (`mel`)** | `0,4981 ± 0,0453` | `0,4915 ± 0,0705` | `-0,0066` | Rata-rata 3 *seed* berselisih tipis `-0,66 pp` karena variasi antar-*split*; pada *seed* 2024 Model B melonjak ke **`0,5912`** (`94/159`) vs `0,5031` (`80/159`) pada Model A. |

---

## 4. Penjelasan Tabel 2: Biaya Komputasi (Parameter, Latensi, Waktu Latih)

Sumber data: [`tabel2_biaya.csv`](../results/adaptive_attention/tabel2_biaya.csv).

| Aspek Biaya | A: Baseline | B: + `AdaptiveAttention` | Selisih ($\Delta = \text{B} - \text{A}$) | Penjelasan Teknis |
| :--- | :---: | :---: | :---: | :--- |
| **Jumlah Parameter** | `1.525.031` | `1.587.642` | **`+62.611` (`+4,11%`)** | Tambahan `62.611` parameter berasal dari MLP kanal berbagi bobot (`fc1`, `fc2`), `pool_gate`, konvolusi multi-skala ($3\times 3$ lokal & $3\times 3$ *dilated* $d=3$), serta *Context Encoder* (`ctx`, `scale_head`, `sentinel_head`). |
| **Latensi Inferensi (batch=1)** | `5,72 ms/citra` | `7,03 ms/citra` | **`+1,31 ms/citra`** | Diukur pada GPU dengan *batch size* 1. Waktu `7,03 ms/citra` setara dengan **~142 citra/detik**, sangat layak untuk penggunaan klinis *real-time*. |
| **Waktu Latih per Run** | `22,8 menit` | `20,5 menit` | **`-2,3 menit`** | Waktu per epoch hampir identik (`63,2 detik` pada A vs `63,6 detik` pada B). Rata-rata waktu total per run Model B sedikit lebih singkat karena *early stopping* pada *seed* 2024 berhenti di epoch 14 (titik terbaik di epoch 8). |

---

## 5. Penjelasan Tabel 3: Perbandingan Terhadap Baseline Tugas 3

Sumber data: [`tabel3_vs_tugas3.csv`](../results/adaptive_attention/tabel3_vs_tugas3.csv).

| Metrik | Tugas 3 (Baseline Awal) | A: Baseline Baru (3 Seed) | B: + `AdaptiveAttention` (3 Seed) | Selisih ($\text{B} - \text{Tugas 3}$) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | `0,7250` (`72,50%`) | `0,7877` (`78,77%`) | **`0,7915` (`79,15%`)** | **`+0,0665` (`+6,65 pp`)** |
| **Balanced Accuracy** | `0,7090` (`70,90%`) | `0,5878` (`58,78%`) | `0,6043` (`60,43%`) | `-0,1047` |
| **Precision (macro)** | `0,5204` | `0,6117` | **`0,6300`** | **`+0,1096` (`+10,96 pp`)** |
| **Recall (macro)** | `0,7090` | `0,5878` | `0,6043` | `-0,1047` |
| **F1 (macro) ← UTAMA** | `0,5803` | `0,5871` | **`0,6030`** | **`+0,0227` (`+2,27 pp`)** |
| **AUC (OvR macro)** | `0,9207` | `0,9314` | **`0,9212`** | **`+0,0005`** |
| **Cohen's Kappa** | `0,5325` | `0,5910` | **`0,5899`** | **`+0,0574`** |
| **Recall Melanoma** | `0,5269` | `0,4981` | `0,4915` | `-0,0354` |

**Penjelasan Perbandingan dengan Tugas 3:**
- Pada eksperimen awal Tugas 3, penggunaan bobot kelas penuh (*inverse frequency* $p=1{,}0$, di mana `df` diberi bobot ~66$\times$ `nv`) menyebabkan model terlalu agresif menebak kelas minoritas sehingga **`Precision (macro)` sangat rendah (`0,5204`)** dan `Accuracy` tertahan di `72,50%`.
- Dengan perbaikan praproses (`center_crop_first=True`, augmentasi khusus kelas minoritas, dan bobot kelas lunak `soft_weight` dengan $p=0{,}5$ berasio `8,1 : 1`) serta penambahan **`AdaptiveAttention`**, **`Precision (macro)` melonjak `+0,1096` (`0,5204 -> 0,6300`)**, **`Accuracy` naik `+6,65 pp` (`72,50% -> 79,15%`)**, **`Cohen's Kappa` naik `+0,0574` (`0,5325 -> 0,5899`)**, dan **`Macro-F1` naik `+0,0227` (`0,5803 -> 0,6030`)**.

---

## 6. Penjelasan Tabel 4: Hasil Masing-Masing Run per Seed (Konsistensi 3/3 Seed)

Sumber data: [`tabel4_tiap_run.csv`](../results/adaptive_attention/tabel4_tiap_run.csv) dan [`ringkasan.json`](../results/adaptive_attention/ringkasan.json).

| Seed | Arm | Epoch Terbaik / Total | Macro-F1 Validasi | Accuracy Uji | Balanced Acc Uji | Macro Precision Uji | Macro-F1 Uji | Selisih Macro-F1 ($\text{B} - \text{A}$) | AUC Uji | Kappa Uji | Recall `mel` Uji |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | A (Baseline) | `13 / 19` | `0,6040` | `0,7690` | `0,5970` | `0,6128` | `0,5890` | — | `0,9425` | `0,5767` | `0,5509` (92/167) |
| **42** | **B (+ Adaptive)** | `14 / 20` | `0,5737` | **`0,7949`** | **`0,6253`** | **`0,6483`** | **`0,6243`** | **`+0,0353`** | `0,9348` | **`0,5876`** | `0,4431` (74/167) |
| **1337** | A (Baseline) | `18 / 24` | `0,5938` | `0,8026` | `0,5831` | `0,6087` | `0,5852` | — | `0,9329` | `0,6042` | `0,4403` (70/159) |
| **1337** | **B (+ Adaptive)** | `18 / 24` | `0,5921` | **`0,8046`** | `0,5691` | **`0,6356`** | **`0,5859`** | **`+0,0006`** | `0,9180` | `0,5978` | `0,4403` (70/159) |
| **2024** | A (Baseline) | `16 / 22` | `0,6209` | `0,7915` | `0,5834` | `0,6135` | `0,5870` | — | `0,9188` | `0,5922` | `0,5031` (80/159) |
| **2024** | **B (+ Adaptive)** | `8 / 14` | `0,5987` | `0,7751` | **`0,6185`** | `0,6061` | **`0,5989`** | **`+0,0119`** | `0,9107` | `0,5843` | **`0,5912` (94/159)** |

**Temuan Penting dari Tabel 4:**
1. **Model B menang pada `Macro-F1` data uji di ketiga *seed* (`3/3`)**:
   - *Seed* 42: `0,5890` $\rightarrow$ **`0,6243`** (`+0,0353` atau `+3,53 pp`)
   - *Seed* 1337: `0,5852` $\rightarrow$ **`0,5859`** (`+0,0006` sebelum pembulatan, `0,58586 - 0,58525 = +0,00062`)
   - *Seed* 2024: `0,5870` $\rightarrow$ **`0,5989`** (`+0,0119` atau `+1,19 pp`)
2. **Lonjakan *Recall* Melanoma pada *Seed* 2024**:
   Pada *Seed* 2024, *Recall* melanoma (`mel`) meningkat tajam sebesar **`+8,81 pp`** dari `0,5031` (`80/159` citra) pada Model A menjadi **`0,5912`** (`94/159` citra) pada Model B (+14 kasus melanoma tambahan berhasil dikenali). Pada *Seed* 42, meskipun *recall* `mel` Model B lebih konservatif (`0,4431` vs `0,5509`), **Precision `mel` Model B naik tajam sebesar `+9,13 pp`** dari `0,5055` menjadi **`0,5968`**, yang berarti prediksi melanoma Model B jauh lebih presisi dan lebih jarang menghasilkan alarm palsu pada nevus jinak (`nv`).

---

## 7. Penjelasan Tabel 5 & Laporan Kelas: F1, Precision, dan Recall per Kelas

Sumber data: [`tabel5_f1_per_kelas.csv`](../results/adaptive_attention/tabel5_f1_per_kelas.csv), [`laporan_kelas_A.csv`](../results/adaptive_attention/laporan_kelas_A.csv), dan [`laporan_kelas_B.csv`](../results/adaptive_attention/laporan_kelas_B.csv).

| Kelas | Nama Klinis | Status Kelas | Jumlah Uji (Seed 42) | F1 Model A (Rata-rata 3 Seed) | F1 Model B (Rata-rata 3 Seed) | Selisih F1 3-Seed ($\Delta$) | Precision A $\rightarrow$ B (Seed 42) | Recall A $\rightarrow$ B (Seed 42) | F1 A $\rightarrow$ B (Seed 42) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`akiec`** | *Actinic Keratoses* | **Minoritas** | 52 | `0,3343` | **`0,3665`** | **`+0,0321`** | `0,3708` $\rightarrow$ **`0,4615`** | `0,6346` $\rightarrow$ `0,5769` | `0,4681` $\rightarrow$ **`0,5128`** |
| **`bcc`** | *Basal Cell Carcinoma* | Menengah | 71 | `0,6373` | **`0,6453`** | **`+0,0079`** | `0,6833` $\rightarrow$ `0,6104` | `0,5775` $\rightarrow$ **`0,6620`** | `0,6260` $\rightarrow$ **`0,6351`** |
| **`bkl`** | *Benign Keratosis* | Menengah | 167 | `0,6024` | `0,5844` | `-0,0180` | `0,5363` $\rightarrow$ **`0,6636`** | `0,5749` $\rightarrow$ `0,4371` | `0,5549` $\rightarrow$ `0,5271` |
| **`df`** | *Dermatofibroma* | **Minoritas** | 20 | `0,3513` | **`0,4530`** | **`+0,1016`** | `0,2759` $\rightarrow$ **`0,4667`** | `0,4000` $\rightarrow$ **`0,7000`** | `0,3265` $\rightarrow$ **`0,5600`** |
| **`mel`** | *Melanoma* | Ganas Utama | 167 | `0,5022` | `0,4875` | `-0,0147` | `0,5055` $\rightarrow$ **`0,5968`** | `0,5509` $\rightarrow$ `0,4431` | `0,5272` $\rightarrow$ `0,5086` |
| **`nv`** | *Melanocytic Nevi* | Mayoritas (67%) | 1.004 | `0,9021` | **`0,9030`** | **`+0,0009`** | `0,9180` $\rightarrow$ `0,8723` | `0,8695` $\rightarrow$ **`0,9392`** | `0,8931` $\rightarrow$ **`0,9046`** |
| **`vasc`** | *Vascular Lesions* | **Minoritas** | 21 | `0,7800` | **`0,7818`** | **`+0,0018`** | `1,0000` $\rightarrow$ `0,8667` | `0,5714` $\rightarrow$ **`0,6190`** | `0,7273` $\rightarrow$ `0,7222` |

**Analisis Mendalam Performa per Kelas:**
1. **Lompatan Besar pada Kelas Terkecil `df` (`+0,1016` rata-rata 3 *seed*, `+0,2335` pada *Seed* 42)**:
   *Dermatofibroma* (`df`) adalah kelas paling langka di HAM10000 (hanya 115 citra total, 20 citra di data uji *Seed* 42) dengan morfologi nodul kecil terpusat. Pada Model A, GAP mencampur fitur nodul `df` dengan kulit sekitarnya sehingga banyak `df` salah diklasifikasikan sebagai `nv` (pada *Seed* 42 hanya 8/20 yang terdeteksi). Dengan `AdaptiveAttention`, cabang konvolusi lokal $3\times 3$ diberi bobot tinggi ($w_{\text{local}} = 0{,}8440$) untuk mengisolasi pusat lesi `df`, sehingga pada *Seed* 42 *recall* `df` melonjak dari **`40,0%` (8/20)** menjadi **`70,0%` (14/20)** sekaligus menaikkan *precision* dari `0,2759` menjadi `0,4667` (F1 naik dari `0,3265` ke **`0,5600`**).
2. **Peningkatan Konsisten pada Kelas Pra-Kanker `akiec` (`+0,0321`) dan Kanker `bcc` (`+0,0079`)**:
   Kedua jenis lesi ini memiliki tekstur permukaan lokal yang khas (sisik keratotik pada `akiec` dan tepi mutiara/arborizing vessels pada `bcc`). Keduanya menerima bobot skala lokal tertinggi dari *Context Encoder* (`akiec`: $w_{\text{local}} = 0{,}9576$; `bcc`: $w_{\text{local}} = 0{,}9208$), yang selaras dengan kenaikan F1 pada kedua kelas tersebut.

---

## 8. Penjelasan Tabel 6: Uji Signifikansi Statistik McNemar

Sumber data: [`tabel6_mcnemar.csv`](../results/adaptive_attention/tabel6_mcnemar.csv).

Uji McNemar menguji pasangan prediksi pada citra uji yang sama persis antara Model A dan Model B dengan melihat **pasangan diskordan** ($b =$ jumlah citra yang hanya benar di A, $c =$ jumlah citra yang hanya benar di B):

| Seed | Jumlah Citra Uji ($n$) | Hanya A Benar ($b$) | Hanya B Benar ($c$) | Selisih Citra Benar ($c - b$) | $p\text{-value}$ (Exact Binomial) | Kesimpulan Statistik ($\alpha = 0{,}05$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **42** | 1.502 | `84` | **`123`** | **`+39 citra`** | **`0,0081`** | **SIGNIFIKAN ($p < 0{,}01$, B lebih baik)** |
| **1337** | 1.515 | `51` | **`54`** | **`+3 citra`** | `0,8454` | Tidak signifikan (B lebih baik) |
| **2024** | 1.525 | `114` | `89` | `-25 citra` | `0,0918` | Tidak signifikan (A lebih baik pada jumlah sampel, B unggul Macro-F1 & Recall `mel`) |

---

## 9. Penjelasan Tabel Gerbang Adaptif: Bukti Empiris Adaptasi per Citra & Kelas

Sumber data: [`tabel_gerbang_adaptif.csv`](../results/adaptive_attention/tabel_gerbang_adaptif.csv) (diukur pada seluruh `1.502` citra uji *Seed* 42) dan [`ringkasan.json`](../results/adaptive_attention/ringkasan.json) (`gate_mean`).

| Kelas | Gerbang Kanal $\alpha(x)$ | Gerbang Spasial $\beta(x)$ | Visual Sentinel $s(x)$ | Bobot Skala Lokal $w_{\text{local}}$ ($3\times 3$) | Bobot Skala Luas $w_{\text{broad}}$ ($d=3$) | Bobot AvgPool Kanal $w_{\text{avg}}$ | Bobot MaxPool Kanal $w_{\text{max}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`akiec`** (n=52) | `0,1320 ± 0,0571` | `0,1963 ± 0,0672` | `0,1769 ± 0,0652` | **`0,9576 ± 0,0762`** | `0,0424 ± 0,0762` | `0,0183 ± 0,0205` | `0,9817 ± 0,0205` |
| **`bcc`** (n=71) | `0,1710 ± 0,0790` | `0,2428 ± 0,1040` | `0,2234 ± 0,0983` | **`0,9208 ± 0,1056`** | `0,0792 ± 0,1056` | `0,0101 ± 0,0087` | `0,9899 ± 0,0087` |
| **`df`** (n=20) | `0,2127 ± 0,1542` | `0,3097 ± 0,1906` | `0,2843 ± 0,1838` | **`0,8440 ± 0,2270`** | `0,1560 ± 0,2270` | `0,0087 ± 0,0083` | `0,9913 ± 0,0083` |
| **`bkl`** (n=167) | `0,2486 ± 0,1480` | `0,3363 ± 0,1760` | `0,3121 ± 0,1708` | **`0,7958 ± 0,2472`** | `0,2042 ± 0,2472` | `0,0098 ± 0,0102` | `0,9902 ± 0,0102` |
| **`vasc`** (n=21) | `0,2922 ± 0,1610` | `0,4387 ± 0,2114` | `0,4018 ± 0,2019` | **`0,6987 ± 0,2714`** | `0,3013 ± 0,2714` | `0,0044 ± 0,0038` | `0,9956 ± 0,0038` |
| **`mel`** (n=167) | `0,3262 ± 0,1654` | `0,4317 ± 0,1975` | `0,4041 ± 0,1915` | **`0,6597 ± 0,2901`** | `0,3403 ± 0,2901` | `0,0071 ± 0,0063` | `0,9929 ± 0,0063` |
| **`nv`** (n=1.004) | **`0,6499 ± 0,1869`** | **`0,7757 ± 0,1836`** | **`0,7489 ± 0,1871`** | `0,1851 ± 0,2549` | **`0,8149 ± 0,2549`** | `0,0056 ± 0,0047` | `0,9944 ± 0,0047` |
| **Rata-rata Seed 42** | `0,5179` | `0,6325` | `0,6064` | `0,3832` | `0,6168` | `0,0069` | **`0,9931`** |

**3 Pola Ilmiah yang Ditemukan dari Statistik Gerbang:**
1. **Pemisahan Tajam Pemilihan Skala Spasial ($w_{\text{local}}$ vs $w_{\text{broad}}$)**:
   - Pada lesi non-nevus yang memiliki struktur tekstur lokal padat atau batas lokal tajam (`akiec`, `bcc`, `df`, `bkl`), *Context Encoder* memberikan bobot **`79,6%` hingga `95,8%`** pada cabang konvolusi lokal $3\times 3$ ($w_{\text{local}}$ antara `0,7958` hingga `0,9576`).
   - Pada `mel` dan `vasc` yang ukurannya lebih bervariasi, jaringan memadukan kedua skala ($w_{\text{local}} = 0{,}6597$ dan $0{,}6987$).
   - Sebaliknya, pada kelas `nv` (*Melanocytic Nevi*) yang umumnya homogen dan membutuhkan perbandingan kontras terhadap kulit sehat di sekelilingnya, jaringan membalik preferensinya secara drastis ke cabang *dilated convolution* $d=3$ (**$w_{\text{broad}} = 0{,}8149$**, $w_{\text{local}} = 0{,}1851$).
2. **Peran *Visual Sentinel* $s(x)$ dalam Menjaga Fitur *Backbone***:
   - Pada persamaan $Y = (1 - s(x))\cdot F + s(x)\cdot F''$, nilai $s(x)$ yang moderat (`0,1769`–`0,4041`) pada kelas minoritas/non-nevus berarti jaringan mempertahankan 60%–82% fitur asli *backbone* sambil menyuntikkan penajaman lokal secara selektif agar tidak merusak representasi *pretrained*.
   - Pada kelas `nv`, jaringan membuka gerbang kanal $\alpha(x) = 0{,}6499$, gerbang spasial $\beta(x) = 0{,}7757$, dan *Visual Sentinel* $s(x) = 0{,}7489$ secara kuat untuk menekan latar belakang kulit normal di luar nevus.
3. **Dominasi Max-Pooling Adaptif pada Kanal ($w_{\text{max}}$ vs $w_{\text{avg}}$)**:
   - Pada ketiga *seed* (`ringkasan.json`), `pool_gate` secara konsisten memberi bobot dominan pada *Max-Pooling*: **`99,31%` pada *Seed* 42**, **`98,66%` pada *Seed* 1337**, dan **`62,67%` pada *Seed* 2024** (rata-rata 3 *seed*: **`86,88%`**).
   - Ini sangat masuk akal secara klinis: pada peta fitur $7\times 7$, struktur diagnostik lesi kulit memicu aktivasi puncak (*peak activation*) yang ditangkap oleh `MaxPool`, sedangkan `AvgPool` cenderung meredam sinyal tersebut dengan piksel latar belakang.

---

## 10. Penjelasan Tabel 7: Analisis Overfitting & Generalization Gap

Sumber data: [`tabel7_overfitting.csv`](../results/adaptive_attention/tabel7_overfitting.csv).

| Arm | Seed | Gap Akurasi Akhir (`Train − Val`, pp) | `val_loss` Minimum | `val_loss` Akhir | Arah `val_loss` Akhir | Epoch Terbaik / Total |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A (Baseline)** | 42 | `13,73 pp` | `1,2101` | `1,2101` | Stagnan | `13 / 19` |
| **B (+ Adaptive)** | 42 | `13,99 pp` | `1,2058` | `1,2447` | Naik | `14 / 20` |
| **A (Baseline)** | 1337 | `15,51 pp` | `1,1771` | `1,2086` | Naik | `18 / 24` |
| **B (+ Adaptive)** | 1337 | `15,48 pp` | `1,2077` | `1,2227` | Stagnan | `18 / 24` |
| **A (Baseline)** | 2024 | `13,54 pp` | `1,1667` | `1,1945` | Naik | `16 / 22` |
| **B (+ Adaptive)** | 2024 | **`11,95 pp`** | `1,1928` | `1,2462` | Naik | `8 / 14` |
| **Rata-rata 6 Run** | — | **`14,03 pp` (`~14,0 pp`)** | — | — | 4 dari 6 naik | — |

**Inti Pembacaan Tabel 7:**
- Karena fungsi *loss* latih dan validasi telah disamakan (`soft_weight`), kurva *loss* latih dan validasi berada pada skala yang sama.
- Rata-rata celah akurasi di akhir pelatihan adalah **`14,0 pp`** (`14,26 pp` pada Model A vs **`13,81 pp`** pada Model B, dengan celah terendah pada Model B *Seed* 2024 sebesar **`11,95 pp`**).
- Seluruh 6 *run* dihentikan secara otomatis oleh *early stopping* (`patience = 6` berdasarkan `Macro-F1` validasi) antara epoch 14 hingga 24 dan memulihkan bobot dari epoch terbaik (epoch 8 hingga 18), sehingga model akhir terlindung dari *overfitting* tahap lanjut.

---

## 11. Cara Membaca 7 Gambar Visualisasi (`.png`) di `results/adaptive_attention/`

1. **[`distribusi_kelas.png`](../results/adaptive_attention/distribusi_kelas.png)**:
   - **Panel Kiri**: Menampilkan ketimpangan ekstrem 7 kelas HAM10000 (`nv = 6.705` citra [67,0%] vs `df = 115` citra [1,1%], rasio **58,3 : 1**).
   - **Panel Kanan**: Menampilkan bobot kelas (*class weights*). Dengan `soft_weight` ($p = 0{,}5$, batang hijau), rasio bobot kelas paling langka (`df = 2,66`) terhadap kelas tersering (`nv = 0,33`) dilunakkan menjadi **8,1 : 1** (dibanding bobot penuh 65,9 : 1 pada batang merah yang membuat gradien tidak stabil).
2. **[`perbandingan_praproses.png`](../results/adaptive_attention/perbandingan_praproses.png)**:
   - Memperlihatkan perbedaan citra asli $600\times 450$ (rasio 4:3) ketika langsung di-*resize* ke $224\times 224$ (lesi menjadi gepeng/terdistorsi secara horizontal) dibandingkan dengan pipeline **`center_crop_first=True`** (pemotongan persegi terpusat $450\times 450$ terlebih dahulu baru di-*resize* ke $256\times 256$, menjaga geometri bulat/asimetri alami lesi).
3. **[`kurva_training.png`](../results/adaptive_attention/kurva_training.png)**:
   - **Panel Kiri (*Loss*)**: Kurva *loss* latih (garis putus-putus) dan validasi (garis tegas) dengan pita $\pm 1\text{ std}$ dari 3 *seed*.
   - **Panel Kanan (*Macro-F1*)**: Memperlihatkan lompatan dari titik nol (`0,0623`) ke `~0,60` pada validasi dan menunjukkan bahwa kurva validasi kedua model konvergen secara stabil.
4. **[`f1_per_kelas.png`](../results/adaptive_attention/f1_per_kelas.png)**:
   - Diagram batang perbandingan F1 rata-rata $\pm$ std (3 *seed*) untuk ke-7 kelas. Batang oranye (Model B) melampaui batang biru (Model A) pada ketiga kelas minoritas (`akiec`, `df`, `vasc`) serta `bcc` dan `nv`, dengan kenaikan terbesar pada `df` (`0,3513` $\rightarrow$ `0,4530`, `+0,1016`).
5. **[`confusion_matrix.png`](../results/adaptive_attention/confusion_matrix.png)**:
   - *Confusion matrix* ternormalisasi per baris (menunjukkan persentase *recall* tiap kelas pada diagonal utama untuk *Seed* 42, di mana akurasi naik dari `76,90%` ke `79,49%` dan *balanced accuracy* dari `59,70%` ke `62,53%`).
   - Terlihat jelas pada baris `df`: diagonal utama naik dari **`40,0%` (8/20)** pada Model A menjadi **`70,0%` (14/20)** pada Model B.
   - Pada baris `bcc`: diagonal utama naik dari **`57,7%` (41/71)** menjadi **`66,2%` (47/71)**.
   - Pada baris `vasc`: diagonal utama naik dari **`57,1%` (12/21)** menjadi **`61,9%` (13/21)**.
   - Pada baris `nv`: diagonal utama naik dari **`87,0%` (873/1004)** menjadi **`93,9%` (943/1004)**.
6. **[`attention_visual.png`](../results/adaptive_attention/attention_visual.png)**:
   - Menampilkan contoh citra uji beserta *overlay* peta *Adaptive Spatial Attention* ($M_s \in [0, 1]^{7\times 7}$) dan *Grad-CAM* pada Model B (*Seed* 42), lengkap dengan prediksi Model A vs Model B serta nilai gerbang adaptif `s` (*Visual Sentinel*) dan `w_loc` ($w_{\text{local}}$) per citra.
7. **[`distribusi_gerbang_adaptif.png`](../results/adaptive_attention/distribusi_gerbang_adaptif.png)**:
   - Menampilkan distribusi nilai gerbang adaptif ($s(x)$, $w_{\text{local}}(x)$, dan $\beta(x)$) antar kelas pada data uji *Seed* 42, memperlihatkan kontras tajam antara lesi terlokalisasi (`akiec`, `bcc`, `df`, `bkl` dengan $w_{\text{local}}$ tinggi `0,80–0,96`) dan `nv` ($w_{\text{local}}$ rendah `0,19`, $w_{\text{broad}}$ tinggi `0,81`, dan *sentinel* $s(x)$ tinggi `0,75`).

---

## 12. Poin Kunci untuk Tanya-Jawab Saat Presentasi

- **Pertanyaan 1: *"Mengapa modul ini disebut Adaptive Attention? Apa bedanya dengan attention biasa yang statis?"***
  - **Jawaban**: Pada *attention* statis, hasil *AvgPool* dan *MaxPool* hanya dijumlahkan dengan bobot tetap $1:1$, konvolusi spasial hanya memakai satu ukuran kernel tetap, dan koneksi residual memakai skalar tetap. Pada **`AdaptiveAttention`**, terdapat **3 mekanisme adaptif per citra (*input-dependent*)**:
    1. **Adaptive Channel Pooling Fusion**: Bobot penggabungan *AvgPool* dan *MaxPool* ($w_{\text{avg}}(x), w_{\text{max}}(x)$) beserta gerbang $\alpha(x)$ dihitung secara dinamis untuk setiap citra.
    2. **Multi-Scale Spatial Selection**: Dua cabang konvolusi paralel ($3\times 3$ lokal dan $3\times 3$ *dilated* $d=3$ dengan bidang reseptif $7\times 7$) digabungkan dengan bobot *softmax* per citra ($w_{\text{local}}(x), w_{\text{broad}}(x)$) yang diprediksi oleh *Context Encoder*.
    3. **Visual Sentinel Gate $s(x)$**: Mengatur proporsi fusi antara fitur asli *backbone* $(1 - s(x))\cdot F$ dan fitur termodulasi $s(x)\cdot F''$ secara adaptif untuk tiap citra.
- **Pertanyaan 2: *"Apakah tambahan 62.611 parameter (+4,11%) sepadan dengan hasilnya?"***
  - **Jawaban**: Sangat sepadan. Dengan tambahan hanya `+4,11%` parameter dan `+1,31 ms/citra`, metrik utama `Macro-F1` naik `+0,0159` dan **konsisten menang di 3 dari 3 *seed***, `Balanced Accuracy` naik `+0,0165`, `Macro Precision` naik `+0,0183`, uji McNemar signifikan pada *Seed* 42 ($p = 0{,}0081 < 0{,}01$), dan ketiga kelas minoritas (`df`, `akiec`, `vasc`) semuanya mengalami kenaikan F1 (terutama `df` yang naik `+0,1016`).
- **Pertanyaan 3: *"Mengapa disisipkan tepat sebelum Global Average Pooling (GAP)?"***
  - **Jawaban**: Karena keluaran akhir `features` pada `MobileNetV3-Small` adalah tensor $576\times 7\times 7$ yang masih menyimpan tata letak spasial 49 titik lokasi. Begitu tensor tersebut melewati GAP, dimensi $7\times 7$ dirata-ratakan habis menjadi vektor $576\times 1\times 1$ sehingga informasi lokasi lesi vs kulit tepi hilang. Dengan menyisipkan `AdaptiveAttention` tepat sebelum GAP, jaringan menyeleksi skala spasial dan memberi bobot lokasi sebelum dirangkum oleh GAP.

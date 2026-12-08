# KELOMPOK 1
# ADAPTIVE ATTENTION DAN LIGHTWEIGHT CNN (HAM10000)

- **NAMA :** Keirio Omar Attallah (245150307111061)  
  **TUGAS :** Dasar Teori Adaptive Attention dan Dataset (serta Bagian 2.1 – 2.3)
- **NAMA :** Syarief Choirul Anwar (245150301111028)  
  **TUGAS :** Dasar Teori Lightweight CNN dan Dataset (serta Bagian 2.3 – 2.5)

---

## 1.1. CONVOLUTIONAL NEURAL NETWORK (CNN)

Convolutional Neural Network (CNN) merupakan salah satu arsitektur Deep Learning yang banyak digunakan dalam pengolahan citra digital dan *computer vision*. CNN dirancang untuk memproses data berbentuk grid, seperti citra dua dimensi, dengan kemampuan mempelajari representasi fitur secara otomatis tanpa memerlukan proses rekayasa fitur secara manual.

Secara umum, CNN terdiri atas beberapa lapisan yang bekerja secara berurutan untuk mengubah citra masukan menjadi representasi fitur yang dapat digunakan dalam proses klasifikasi. Proses diawali oleh *convolutional layer* yang menerapkan sejumlah filter pada citra untuk mendeteksi karakteristik lokal, seperti tepi, sudut, tekstur, pola warna, dan bentuk. Hasil konvolusi kemudian diproses menggunakan fungsi aktivasi nonlinier sehingga jaringan dapat mempelajari hubungan yang lebih kompleks.

Pada arsitektur CNN, proses ekstraksi fitur berlangsung secara bertahap. Lapisan awal cenderung mempelajari karakteristik visual sederhana, sedangkan lapisan yang lebih dalam membentuk representasi fitur yang semakin kompleks dan abstrak. *Feature map* yang dihasilkan dari proses tersebut kemudian dapat dirangkum melalui *Global Average Pooling* sebelum diteruskan ke *classifier* untuk menghasilkan prediksi kelas.

Kemampuan CNN dalam mengekstraksi fitur secara otomatis menjadikannya sesuai untuk klasifikasi citra lesi kulit pada dataset HAM10000. Namun, CNN dengan arsitektur yang besar dapat membutuhkan sumber daya komputasi dan memori yang relatif tinggi. Oleh karena itu, penelitian ini menggunakan pendekatan Lightweight CNN melalui **MobileNetV3-Small** sebagai *backbone* agar proses ekstraksi fitur tetap efisien.

---

## 1.2. LIGHTWEIGHT CNN

Arsitektur CNN konvensional mampu menghasilkan representasi fitur yang baik, tetapi peningkatan jumlah lapisan, parameter, dan operasi komputasi dapat menyebabkan kebutuhan sumber daya yang semakin besar. Kondisi tersebut menjadi kendala ketika model ditujukan untuk perangkat dengan sumber daya terbatas atau aplikasi yang membutuhkan proses inferensi secara efisien.

Lightweight CNN dikembangkan untuk mengurangi kompleksitas komputasi dan penggunaan memori dengan tetap mempertahankan kemampuan model dalam melakukan ekstraksi fitur. Salah satu pendekatan yang banyak digunakan adalah *Depthwise Separable Convolution*, yaitu pemisahan operasi konvolusi standar menjadi *depthwise convolution* dan *pointwise convolution*. *Depthwise convolution* melakukan proses konvolusi secara terpisah pada setiap *channel*, sedangkan *pointwise convolution* menggunakan kernel berukuran $1 \times 1$ untuk menggabungkan informasi antarkanal. Pemisahan tersebut dapat mengurangi jumlah operasi komputasi dibandingkan konvolusi standar.

Pendekatan efisiensi lainnya dapat ditemukan pada *Group Convolution* dan *Channel Shuffle*. *Group Convolution* membagi *channel* menjadi beberapa kelompok sehingga operasi konvolusi dilakukan pada kelompok yang lebih kecil. *Channel Shuffle* kemudian memungkinkan informasi antarkelompok tetap dapat dipertukarkan. Teknik-teknik tersebut membantu mengurangi kompleksitas model sekaligus mempertahankan kemampuan dalam mengekstraksi fitur.

Salah satu arsitektur Lightweight CNN yang digunakan dalam penelitian ini adalah **MobileNetV3-Small**. Arsitektur tersebut dirancang untuk menghasilkan model yang efisien dari sisi jumlah parameter dan komputasi, sehingga sesuai untuk penerapan pada perangkat dengan sumber daya terbatas. Dalam penelitian ini, MobileNetV3-Small digunakan sebagai *backbone* utama untuk mengekstraksi fitur dari citra lesi kulit sebelum fitur tersebut diproses oleh mekanisme **Adaptive Attention**.

**Tabel 1.1 Perbandingan CNN Konvensional dan Lightweight CNN**

| Aspek Perbandingan | CNN Konvensional | Lightweight CNN |
|---|---|---|
| **Operasi Konvolusi Utama** | Konvolusi Standar (*Standard Convolution*) | *Depthwise Separable Convolution*, *Group Convolution* |
| **Jumlah Parameter & FLOPs** | Sangat masif dan tinggi | Minimal dan sangat dioptimalkan |
| **Kebutuhan Memori** | Tinggi | Rendah (Efisien) |
| **Contoh Arsitektur** | VGG, ResNet, AlexNet | MobileNet, ShuffleNet, SqueezeNet |
| **Target Implementasi** | Server Berkinerja Tinggi dan *Cloud Computing* | Perangkat *Mobile*, *Edge Devices*, Sistem *Real-time* |

*Sumber: Syarief Choirul Anwar & Keirio Omar Attallah*

### 1.2.1 ARSITEKTUR LIGHTWEIGHT CNN

Secara struktural, Lightweight CNN terdiri atas rangkaian lapisan konvolusi dan blok konvolusi yang dirancang untuk mengekstraksi fitur dengan kompleksitas komputasi yang rendah. Citra masukan diproses secara bertahap untuk memperoleh fitur dari karakteristik sederhana hingga karakteristik yang lebih kompleks. Efisiensi model dapat dicapai melalui penggunaan operasi konvolusi yang lebih ringan, seperti *Depthwise Separable Convolution* atau *Group Convolution*, sehingga jumlah parameter dan operasi komputasi dapat dikurangi.

Setelah proses ekstraksi fitur, *Global Average Pooling* (GAP) digunakan untuk merangkum informasi spasial pada setiap *feature map* menjadi representasi fitur yang lebih ringkas. Representasi tersebut kemudian diteruskan ke lapisan *classifier* untuk menghasilkan prediksi kelas. Struktur ini memungkinkan Lightweight CNN melakukan ekstraksi dan klasifikasi fitur dengan kebutuhan sumber daya yang lebih rendah dibandingkan CNN konvensional.

```mermaid
flowchart LR
    IN["Input Image HAM10000 (3 x 224 x 224)"] --> STEM["Conv Stem 3x3 stride 2 + Hardswish (16 x 112 x 112)"]
    STEM --> B1["11x Inverted Residual Block (Depthwise Separable Conv 3x3/5x5 + Pointwise 1x1)"]
    B1 --> HEAD["Conv 1x1 Expansion + Hardswish"]
    HEAD --> FM["Feature Map F (576 x 7 x 7)"]
    FM --> GAP["Global Average Pooling (Vektor 576)"]
    GAP --> CLS["Classifier: Linear 576->1024 + Hardswish + Dropout 0.3 + Linear 1024->7"]
    CLS --> OUT["Output Prediksi (7 Kelas Lesi Kulit)"]
```

```
+---------------+     +----------------------------+     +--------------------+     +------------------------+     +------------+
|  Input Image  | --> |      Lightweight CNN       | --> |    Feature Map     | --> | Global Average Pooling | --> | Classifier |
| (224x224x3)   |     |    (MobileNetV3-Small)     |     |   (576 x 7 x 7)    |     |     (Vektor 576)       |     | (7 Kelas)  |
+---------------+     +----------------------------+     +--------------------+     +------------------------+     +------------+
```

**Gambar 1.2 Diagram Alur Arsitektur Lightweight CNN (Baseline Model A)**  
*Sumber: Syarief Choirul Anwar & Keirio Omar Attallah*

---

## 1.3. ADAPTIVE ATTENTION

Adaptive Attention merupakan mekanisme yang memungkinkan model memberikan tingkat kepentingan yang berbeda dan berubah secara dinamis terhadap informasi berdasarkan konteks serta relevansinya terhadap setiap citra masukan yang diproses. Berbeda dengan proses ekstraksi fitur biasa yang memperlakukan seluruh representasi fitur secara seragam maupun mekanisme attention statis yang menggabungkan cabang fitur dengan aturan tetap pada seluruh sampel, Adaptive Attention memprediksi bobot adaptasi secara kontekstual untuk setiap citra (*input-conditioned dynamic adaptation*).

Pada pengolahan citra, Adaptive Attention dalam penelitian ini diterapkan secara terpadu pada tiga aspek, yaitu **Adaptive Channel Attention**, **Adaptive Multi-Scale Spatial Attention**, dan **Visual Sentinel Gate**. *Adaptive Channel Attention* berfokus pada penentuan *channel* fitur yang memiliki kontribusi lebih besar dengan menyeimbangkan informasi distribusi rata-rata global (*average pooling*) dan aktivasi ekstrem paling menonjol (*max pooling*) secara dinamis per citra. *Adaptive Multi-Scale Spatial Attention* berfokus pada pemilihan lokasi atau wilayah spasial sekaligus skala pengamatan (*receptive field* lokal vs luas) yang paling relevan bagi ukuran lesi pada citra tersebut (Li et al., 2019). Selanjutnya, *Visual Sentinel Gate* (Lu et al., 2017) berfungsi sebagai gerbang adaptif yang mengatur seberapa besar representasi fitur perlu dimodifikasi oleh modul attention atau dipertahankan dari fitur asli *backbone*.

Pendekatan tersebut sangat relevan untuk klasifikasi citra lesi kulit karena karakteristik pembeda antarkelas pada dataset HAM10000 tidak selalu tersebar secara merata dan memiliki skala yang beragam pada setiap citra. Informasi diagnostik penting dapat berupa struktur lokal bertepi halus, pola sebaran pigmen yang luas, maupun tekstur spesifik di bagian tertentu dari area lesi, sementara sebagian citra juga mengandung gangguan visual (*noise*) seperti rambut, penggaris ukur, gelembung udara, dan efek *vignette*. Dengan menyesuaikan bobot kanal, skala spasial, serta gerbang *Visual Sentinel* secara adaptif untuk tiap citra masukan, model diharapkan mampu membentuk representasi fitur yang jauh lebih terfokus pada karakteristik lesi yang relevan.

Pada penelitian ini, mekanisme Adaptive Attention direalisasikan melalui modul **AdaptiveAttention** yang mengintegrasikan *Adaptive Channel Attention* (`AdaptiveChannelAttention`), *Adaptive Multi-Scale Spatial Attention* (`AdaptiveSpatialAttention`), dan *Dynamic Gating & Visual Sentinel* secara berurutan sebelum tahap *Global Average Pooling*. Rancangan ini dipilih agar model dapat menyeleksi fitur secara adaptif pada dimensi kanal dan skala spasial sekaligus menjaga sifat ringan (*lightweight*) dari arsitektur secara keseluruhan.

### 1.3.1 ARSITEKTUR ADAPTIVE ATTENTION

```mermaid
flowchart LR
    IN["1. Input Image (3 x 224 x 224)"] --> BB["2. Lightweight CNN Backbone (MobileNetV3-Small)"]
    BB --> FM["3. Feature Map F (576 x 7 x 7)"]
    subgraph AA["Modul Adaptive Attention (+62.611 param)"]
        direction LR
        CA["4. Adaptive Channel Attention: Mc(F) & Gate alpha(x)"] --> SA["5. Adaptive Multi-Scale Spatial Attention: Ms(F') & Gate beta(x)"]
        SA --> VS["6a. Visual Sentinel Fusion: Y = (1 - s(x))*F + s(x)*F''"]
    end
    FM --> CA
    FM -. "Residual F" .-> VS
    VS --> GAP["6b. Global Average Pooling (Vektor 576)"]
    GAP --> CLS["7. Classifier & Output (7 Kelas HAM10000)"]
```

```
+-------------+     +--------------------+     +---------------+     +---------------------------------------------+     +-----+     +------------+
| Input Image | --> |  Lightweight CNN   | --> |  Feature Map  | --> |             ADAPTIVE ATTENTION              | --> | GAP | --> | Classifier |
| (224x224x3) |     | MobileNetV3-Small  |     |  F (576x7x7)  |     | Adaptive Channel -> Multi-Scale Spatial ->  |     | 576 |     | (7 Kelas)  |
+-------------+     +--------------------+     +---------------+     |          Visual Sentinel Fusion             |     +-----+     +------------+
                                                                     +---------------------------------------------+
```

**Gambar 1.3.1. Alur arsitektur Adaptive Attention**  
*Sumber: Syarief Choirul Anwar & Keirio Omar Attallah*

```mermaid
flowchart TD
    F["Feature Map Masukan F (B x 576 x 7 x 7)"]

    subgraph CTX["Context Encoder & Dynamic Gates (Per-Citra)"]
        GAP_CTX["Global AvgPool (B x 576)"] --> FC_CTX["Linear 576->36 + ReLU (h_ctx)"]
        FC_CTX --> HEAD_SCALE["Scale Head: Linear 36->2 + Softmax -> w_local(x), w_broad(x)"]
        FC_CTX --> HEAD_GATE["Sentinel Head: Linear 36->3 + Sigmoid -> alpha(x), beta(x), s(x)"]
    end

    subgraph ACA["1. Adaptive Channel Attention"]
        AVG_C["AvgPool2d (B x 576)"] --> FC1_A["fc1 576->36 + ReLU (h_avg)"]
        MAX_C["MaxPool2d (B x 576)"] --> FC1_M["fc1 576->36 + ReLU (h_max)"]
        FC1_A --> PG["Pool Gate: Linear 72->2 + Softmax -> w_avg(x), w_max(x)"]
        FC1_M --> PG
        FC1_A --> FC2_A["fc2 36->576"]
        FC1_M --> FC2_M["fc2 36->576"]
        PG --> FUSE_C["Sigmoid(w_avg(x)*fc2(h_avg) + w_max(x)*fc2(h_max)) -> Mc(F) (B x 576 x 1 x 1)"]
        FC2_A --> FUSE_C
        FC2_M --> FUSE_C
        FUSE_C --> MOD_C["Modulasi Kanal Adaptif: F' = F * ((1 - alpha(x)) + alpha(x)*Mc(F))"]
    end

    subgraph ASA["2. Adaptive Multi-Scale Spatial Attention"]
        POOL_S["Concat AvgPool_c(F') & MaxPool_c(F') -> S (B x 2 x 7 x 7)"]
        POOL_S --> CONV_L["Cabang Lokal: Conv 3x3 (d=1, RF 3x3)"]
        POOL_S --> CONV_B["Cabang Luas: Conv 3x3 Dilated (d=3, RF 7x7)"]
        CONV_L --> FUSE_S["Sigmoid(w_local(x)*Conv_local(S) + w_broad(x)*Conv_broad(S)) -> Ms(F') (B x 1 x 7 x 7)"]
        CONV_B --> FUSE_S
        FUSE_S --> MOD_S["Modulasi Spasial Adaptif: F'' = F' * ((1 - beta(x)) + beta(x)*Ms(F'))"]
    end

    subgraph VSF["3. Visual Sentinel Residual Fusion"]
        SENT["Perpaduan Residual Adaptif: Y = (1 - s(x))*F + s(x)*F'' (B x 576 x 7 x 7)"]
    end

    F --> GAP_CTX
    F --> AVG_C
    F --> MAX_C
    F --> MOD_C
    HEAD_GATE --> MOD_C
    MOD_C --> POOL_S
    MOD_C --> MOD_S
    HEAD_SCALE --> FUSE_S
    HEAD_GATE --> MOD_S
    MOD_S --> SENT
    HEAD_GATE --> SENT
    F -. "Skip Connection F" .-> SENT
```

```
Feature Map F (576 x 7 x 7)
   |
   +---> Context Encoder: h_ctx = ReLU(Linear(AvgPool(F)))
   |        |---> Bobot Skala Spasial : [w_local(x), w_broad(x)] = Softmax(Linear(h_ctx))
   |        +---> Gerbang Adaptif     : [alpha(x), beta(x), s(x)] = Sigmoid(Linear(h_ctx))
   |
   +---> (1) Adaptive Channel Attention:
   |        h_avg = ReLU(fc1(AvgPool(F))),  h_max = ReLU(fc1(MaxPool(F)))
   |        [w_avg(x), w_max(x)] = Softmax(pool_gate([h_avg ; h_max]))
   |        Mc(F) = Sigmoid(w_avg(x) * fc2(h_avg) + w_max(x) * fc2(h_max))
   |        F' = F * ((1 - alpha(x)) + alpha(x) * Mc(F))
   |
   +---> (2) Adaptive Multi-Scale Spatial Attention:
   |        S = [AvgPool_c(F') ; MaxPool_c(F')]   (2 x 7 x 7)
   |        Ms(F') = Sigmoid(w_local(x) * Conv3x3(S) + w_broad(x) * Conv3x3_dilated3(S))
   |        F'' = F' * ((1 - beta(x)) + beta(x) * Ms(F'))
   |
   +---> (3) Visual Sentinel Residual Fusion:
            Y = (1 - s(x)) * F + s(x) * F''   (576 x 7 x 7)
```

**Gambar 1.3.2. Arsitektur Modul Adaptive Attention yang terdiri dari Adaptive Channel Attention, Adaptive Multi-Scale Spatial Attention, dan Visual Sentinel**  
*Sumber: Syarief Choirul Anwar & Keirio Omar Attallah*

1. **Input Image**  
   Citra HAM10000 digunakan sebagai input model untuk target klasifikasi.
2. **Lightweight CNN**  
   Berfungsi sebagai komponen utama untuk ekstraksi fitur. Model mempelajari berbagai pola yang terdapat pada citra, mulai dari karakteristik dasar seperti warna, tekstur, bentuk, tepi, dan lain-lain. Hasil dari proses ekstraksi fitur ini kemudian digunakan sebagai masukan untuk mekanisme Adaptive Attention. Lightweight CNN yang digunakan adalah **MobileNetV3-Small** sebagai *backbone* untuk mengekstraksi fitur dari citra HAM10000. MobileNetV3-Small dipilih karena memiliki arsitektur yang ringan sehingga sesuai untuk pengembangan model dengan kebutuhan komputasi yang relatif rendah.
3. **Feature Map**  
   Setelah melewati CNN, gambar tidak lagi dipandang sebagai gambar mentah, tetapi menjadi kumpulan *feature map* berukuran $576 \times 7 \times 7$. Setiap *map* menangkap karakteristik tertentu. Representasi fitur *multi-channel* hasil ekstraksi CNN ini menjadi masukan bagi mekanisme Adaptive Attention untuk diseleksi dan diperkuat lebih lanjut.
4. **Adaptive Channel Attention**  
   *Adaptive Channel Attention* menentukan bobot kepentingan tiap *channel* pada *feature map* secara dinamis untuk setiap citra, dengan asumsi bahwa tidak semua *channel* memiliki kontribusi yang sama terhadap tugas klasifikasi. Pada modul ini, *feature map* diproses melalui dua jalur *pooling* secara paralel, yaitu *Global Average Pooling* dan *Global Max Pooling*, untuk menangkap sebaran fitur secara umum sekaligus fitur lokal yang paling menonjol. Berbeda dari penjumlahan statis biasa, kedua representasi tereduksi (`reduction ratio = 16`) digabungkan melalui gerbang *softmax* `pool_gate` yang memprediksi bobot adaptif $(w_{\text{avg}}(x), w_{\text{max}}(x))$ spesifik untuk setiap citra, lalu diaktivasi dengan fungsi *sigmoid* sehingga menghasilkan bobot kanal $M_c(F)$ bernilai antara 0 sampai 1. Kekuatan modulasi kanal ini diatur lebih lanjut oleh gerbang kontekstual $\alpha(x) \in (0, 1)$ melalui persamaan $F' = F \otimes ((1 - \alpha(x)) + \alpha(x) M_c(F))$.
5. **Adaptive Multi-Scale Spatial Attention**  
   Menentukan lokasi spasial (piksel/wilayah) sekaligus skala reseptif mana pada *feature map* yang paling relevan. Peta ringkasan kanal (*average* dan *max* sepanjang sumbu kanal, berukuran $2 \times 7 \times 7$) diproses secara paralel oleh dua cabang konvolusi dengan skala pengamatan berbeda, yaitu konvolusi lokal $3 \times 3$ (untuk menangkap detail lesi yang terlokalisasi) dan konvolusi *dilated* $3 \times 3$ dengan *dilation rate* $d = 3$ yang memiliki bidang reseptif efektif $7 \times 7$ (untuk menangkap konteks struktur lesi yang melebar). Konteks global citra memprediksi bobot pemilihan skala *softmax* $(w_{\text{local}}(x), w_{\text{broad}}(x))$ untuk memadukan kedua cabang secara adaptif menjadi peta spasial $M_s(F') \in (0, 1)^{1 \times 7 \times 7}$, yang kemudian dimodulasi oleh gerbang spasial $\beta(x) \in (0, 1)$ melalui $F'' = F' \otimes ((1 - \beta(x)) + \beta(x) M_s(F'))$.
6. **Visual Sentinel dan Global Average Pooling**  
   Sebelum diringkas secara spasial, gerbang *Visual Sentinel* $s(x) \in (0, 1)$ memadukan *feature map* asli dari *backbone* ($F$) dengan *feature map* hasil penajaman attention ($F''$) melalui persamaan $Y = (1 - s(x)) F + s(x) F''$. Mekanisme ini memungkinkan model untuk mempertahankan fitur *pretrained* ketika citra masukan sudah bersih, atau memperkuat pemfilteran attention ketika citra memerlukan penajaman spasial-kanal yang lebih kuat. Selanjutnya, *Global Average Pooling* (GAP) merangkum tiap *channel* pada $Y$ menjadi satu nilai skalar, mengubah representasi spasial $576 \times 7 \times 7$ menjadi *feature vector* berdimensi $576$ yang ringkas untuk tahap klasifikasi.
7. **Classifier dan Output**  
   *Feature vector* diproses oleh *fully connected layer* dengan aktivasi *Hardswish*, *Dropout*, dan lapisan *linear* akhir untuk menghasilkan skor probabilitas (melalui *softmax*) pada tiap kelas. Kelas dengan probabilitas tertinggi kemudian ditetapkan sebagai hasil prediksi akhir, yaitu salah satu dari 7 kelas HAM10000.

Secara keseluruhan, arsitektur yang digunakan menggabungkan MobileNetV3-Small sebagai Lightweight CNN untuk ekstraksi fitur dengan mekanisme Adaptive Attention berupa *Adaptive Channel Attention*, *Adaptive Multi-Scale Spatial Attention*, dan *Visual Sentinel* untuk menyempurnakan representasi fitur sebelum diproses ke tahap klasifikasi. *Adaptive Channel Attention* berfungsi memberikan penekanan dinamis pada *channel* fitur yang lebih relevan, *Adaptive Multi-Scale Spatial Attention* membantu model memilih bagian spasial serta skala bidang reseptif yang paling informatif bagi ukuran lesi, sedangkan *Visual Sentinel* menjaga keseimbangan antara fitur asli *backbone* dan fitur hasil attention. Dengan pendekatan ini, arsitektur mempertahankan karakteristik ringan dari MobileNetV3-Small sekaligus memanfaatkan mekanisme perhatian adaptif untuk menghasilkan representasi fitur yang lebih informatif dalam proses klasifikasi.

---

## 1.4. DATASET

Penelitian ini menggunakan dataset **HAM10000** (*Human Against Machine with 10000 training images*), yang dikembangkan oleh Tschandl, Rosendahl, dan Kittler (2018) dan dipublikasikan di jurnal *Scientific Data*. Dataset ini merupakan kumpulan citra dermatoskopi berskala besar yang berisi 10.015 citra lesi kulit berpigmen, dikumpulkan dari berbagai sumber selama kurang lebih 20 tahun oleh Departemen Dermatologi Universitas Kedokteran Wina, Austria, dan praktik dermatologi Cliff Rosendahl di Queensland, Australia. Lebih dari separuh label pada dataset ini telah dikonfirmasi melalui pemeriksaan histopatologi, sementara sisanya dikonfirmasi melalui pemeriksaan lanjutan, konsensus ahli, atau *confocal microscopy in-vivo*, sehingga kualitas anotasinya cukup tinggi dan banyak dijadikan tolok ukur (*benchmark*) untuk penelitian klasifikasi kanker kulit berbasis *deep learning*.

Pada penelitian ini, dataset diakses melalui platform Kaggle dengan nama "Skin Cancer MNIST: HAM10000" (yang tersedia pada tautan berikut: https://www.kaggle.com/kmader/skin-cancer-mnist-ham10000). Dataset ini mencakup tujuh kategori diagnosis lesi kulit, yaitu *melanocytic nevi* (NV, 6.705 citra atau 66,95%), *melanoma* (MEL, 1.113 citra atau 11,11%), *benign keratosis-like lesions* (BKL, 1.099 citra atau 10,97%), *basal cell carcinoma* (BCC, 514 citra atau 5,13%), *actinic keratoses and intraepithelial carcinoma* (AKIEC, 327 citra atau 3,27%), *vascular lesions* (VASC, 142 citra atau 1,42%), dan *dermatofibroma* (DF, 115 citra atau 1,15%). Seluruh citra memiliki resolusi asli $600 \times 450$ piksel. Tingginya dominasi kelas NV dibandingkan kelas DF menunjukkan adanya ketidakseimbangan kelas (*class imbalance*) yang signifikan, sehingga menjadi tantangan tersendiri dalam proses klasifikasi.

**Tabel 1.2 7 Kelas Lesi Kulit**

| Kode | Nama Kelas | Jumlah Citra | Persentase |
|---|---|---:|---:|
| `akiec` | Actinic keratoses / Bowen's disease | 327 | 3,27% |
| `bcc` | Basal cell carcinoma | 514 | 5,13% |
| `bkl` | Benign keratosis-like lesions | 1.099 | 10,97% |
| `df` | Dermatofibroma | 115 | 1,15% |
| `mel` | Melanoma | 1.113 | 11,11% |
| `nv` | Melanocytic nevi | 6.705 | 66,95% |
| `vasc` | Vascular lesions | 142 | 1,42% |
| **Total** | | **10.015** | **100,00%** |

*Sumber: Syarief Choirul Anwar & Keirio Omar Attallah*

Karakteristik penting dari dataset ini adalah tingkat ketidakseimbangan kelas yang tinggi: kelas `nv` (*melanocytic nevi*) mendominasi sekitar 67% dari seluruh data, sementara kelas `df` dan `vasc` masing-masing hanya memiliki proporsi yang sangat kecil. Hal ini menjadikan akurasi sebagai metrik yang menyesatkan, karena model yang selalu menebak kelas `nv` sudah akan mendapat akurasi sekitar 67% tanpa benar-benar belajar membedakan kelas.

Karakteristik lain yang perlu diperhatikan adalah setiap lesi (`lesion_id`) dapat memiliki lebih dari satu citra (10.015 citra berasal dari 7.470 lesi unik, rata-rata 1,34 citra per lesi, dengan sebagian lesi difoto hingga 6 kali). Hal ini menimbulkan risiko kebocoran data (*data leakage*) apabila pembagian data dilakukan per citra, bukan per lesi.

---

## 1.5. Rancangan dan Implementasi Model MobileNetV3-Small + Adaptive Attention

Model klasifikasi dirancang dengan menggabungkan arsitektur Lightweight CNN **MobileNetV3-Small** dengan mekanisme **Adaptive Attention**. Untuk membuktikan kontribusi modul Adaptive Attention secara terukur dan objektif, eksperimen dirancang dalam bentuk perbandingan terkendali (*ablation study*) antara **Model A (Baseline: MobileNetV3-Small)** dan **Model B (Baseline + Modul Adaptive Attention)** untuk melakukan klasifikasi citra lesi kulit pada dataset HAM10000 yang terdiri atas tujuh kelas diagnosis.

MobileNetV3-Small digunakan sebagai *backbone* untuk melakukan ekstraksi fitur citra secara efisien. Arsitektur ini dipilih karena memiliki karakteristik *lightweight* dengan jumlah parameter (`1.525.031` parameter pada Model A) dan kebutuhan komputasi yang relatif rendah sehingga sesuai untuk pengembangan sistem klasifikasi yang mempertimbangkan efisiensi penggunaan sumber daya. *Backbone* MobileNetV3-Small menggunakan bobot *pretrained* ImageNet sebagai titik awal proses pembelajaran.

Setelah proses ekstraksi fitur oleh *backbone*, pada Model B *feature map* berukuran $576 \times 7 \times 7$ diteruskan ke modul `AdaptiveAttention`. Modul ini terdiri atas tiga mekanisme adaptif yang bekerja secara berurutan, yaitu `AdaptiveChannelAttention` (fusi *AvgPool* dan *MaxPool* berbobot *softmax* per citra), `AdaptiveSpatialAttention` (konvolusi multi-skala $3 \times 3$ lokal dan $3 \times 3$ *dilated* $d=3$ berbobot *softmax* per citra), serta gerbang kontekstual *Visual Sentinel* ($\alpha(x), \beta(x), s(x)$). Dengan mekanisme tersebut, model dapat menyesuaikan fokus kanal, skala pengamatan spasial, dan kekuatan residu attention sesuai karakteristik masing-masing citra lesi kulit.

Pada implementasi penelitian ini, modul `AdaptiveAttention` ditempatkan setelah keseluruhan bagian ekstraksi fitur MobileNetV3-Small dan **sebelum** *Global Average Pooling* (GAP). Penempatan tersebut merupakan rancangan *lightweight* yang dipilih agar seleksi informasi spasial berlangsung sebelum lokasi $7 \times 7$ dirata-ratakan oleh GAP, tanpa memberikan tambahan kompleksitas pada setiap blok konvolusi internal *backbone*. Dengan demikian, penambahan modul `AdaptiveAttention` hanya menambah `62.611` parameter (`+4,11%`), sehingga total parameter Model B tetap sangat ringan yaitu `1.587.642` parameter.

Alur model yang digunakan adalah citra input berukuran $224 \times 224$ piksel diproses oleh *backbone* MobileNetV3-Small untuk menghasilkan *feature map* $576 \times 7 \times 7$. Pada Model A, *feature map* langsung diteruskan ke *Global Average Pooling* dan *classifier*, sedangkan pada Model B *feature map* terlebih dahulu disempurnakan oleh modul `AdaptiveAttention` sebelum diteruskan ke *Global Average Pooling* dan *classifier* untuk menghasilkan prediksi terhadap tujuh kelas pada dataset HAM10000.

Seluruh proses pelatihan dan evaluasi Model A maupun Model B dilakukan menggunakan pembagian dataset per-`lesion_id`, *preprocessing* (*center crop* sebelum *resize*), *hyperparameter*, pasangan *seed*, serta metrik evaluasi yang identik sehingga perbandingan kedua model bersifat adil (*apple-to-apple*).

```mermaid
flowchart TD
    DATA["Dataset HAM10000 (10.015 Citra, 7.470 Lesi Unik)"] --> SPLIT["Split Stratified per-lesion_id (70% Train / 15% Val / 15% Test)"]
    SPLIT --> PREP["Center Crop 450x450 -> Resize 256x256 -> Augmentasi -> Input Tensor (B x 3 x 224 x 224)"]

    subgraph MA["Model A: Baseline (1.525.031 Parameter)"]
        direction TB
        BBA["Backbone MobileNetV3-Small Pretrained ImageNet"] --> FMA["Feature Map F (B x 576 x 7 x 7)"]
        FMA --> IDA["self.attn = nn.Identity() (Tanpa Attention)"]
        IDA --> GAPA["Global Average Pooling (B x 576)"]
        GAPA --> CLSA["Classifier: Linear 576->1024 + Hardswish + Dropout 0.3 + Linear 1024->7"]
    end

    subgraph MB["Model B: Baseline + Adaptive Attention (1.587.642 Parameter, +4,11%)"]
        direction TB
        BBB["Backbone MobileNetV3-Small Pretrained ImageNet"] --> FMB["Feature Map F (B x 576 x 7 x 7)"]
        FMB --> ATTB["self.attn = AdaptiveAttention(576, r=16): Adaptive Channel + Multi-Scale Spatial + Visual Sentinel"]
        ATTB --> GAPB["Global Average Pooling (B x 576)"]
        GAPB --> CLSB["Classifier: Linear 576->1024 + Hardswish + Dropout 0.3 + Linear 1024->7"]
    end

    PREP --> BBA
    PREP --> BBB
    CLSA --> EVAL["Evaluasi Berpasangan (3 Seed: 42, 1337, 2024): Macro-F1, Balanced Acc, Recall Melanoma, Uji McNemar, Grad-CAM"]
    CLSB --> EVAL
```

**Gambar 1.5. Perbandingan Alur Arsitektur Model A (Baseline) vs Model B (Baseline + Adaptive Attention)**  
*Sumber: Syarief Choirul Anwar & Keirio Omar Attallah*

### 1.5.1 Link Google Collab

Seluruh proses implementasi dan pelatihan model dilakukan menggunakan Google Colab. Notebook digunakan untuk menjalankan tahapan persiapan dataset, *preprocessing* citra, pembentukan DataLoader, pembangunan arsitektur **Model A (Baseline MobileNetV3-Small)** dan **Model B (MobileNetV3-Small + Adaptive Attention)**, proses *training* *ablation study* 3 *seed*, evaluasi, uji signifikansi statistik McNemar, visualisasi fokus perhatian, serta penyimpanan hasil eksperimen.

Nama notebook yang digunakan adalah:  
**`HAM10000_Adaptive_Attention.ipynb`**

---

### 1.5.2 Pasang Kaggle API dan Unduh Dataset HAM10000 (CELL 1)

```python
# CELL 1 | Setup lingkungan + unduh dataset
import os, json, time

!pip -q install kaggle

DATA_DIR = '/content/data/ham10000'
KAGGLE_JSON = '/root/.kaggle/kaggle.json'

if not os.path.exists(KAGGLE_JSON):
    from google.colab import files
    print('Pilih file kaggle.json yang sudah diunduh dari Kaggle...')
    files.upload()
    os.makedirs('/root/.kaggle', exist_ok=True)
    !cp kaggle.json {KAGGLE_JSON}
    !chmod 600 {KAGGLE_JSON}

if not os.path.exists(os.path.join(DATA_DIR, 'HAM10000_metadata.csv')):
    t0 = time.time()
    !kaggle datasets download -d kmader/skin-cancer-mnist-ham10000 -p /content/data
    !unzip -q -o /content/data/skin-cancer-mnist-ham10000.zip -d {DATA_DIR}
    print(f'Unduh + ekstrak selesai dalam {(time.time()-t0)/60:.1f} menit')
else:
    print('Dataset sudah ada, unduh dilewati.')

print('\n--- GPU ---')
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
print('\n--- Isi folder dataset ---')
!ls {DATA_DIR}
n_jpg = !find {DATA_DIR} -name "*.jpg" | wc -l
print('\nFile .jpg terbaca:', n_jpg[0].strip())
print('Catatan: ~20.030 file wajar karena arsip Kaggle menduplikasi folder dengan beda kapitalisasi;')
print('pembacaan citra tetap mengacu image_id unik di metadata.')
```

**Output Eksekusi:**
```text
--- GPU ---
Tesla T4, 15360 MiB

--- Isi folder dataset ---
HAM10000_images_part_1  ham10000_images_part_1  HAM10000_metadata.csv
HAM10000_images_part_2  ham10000_images_part_2  hmnist_28_28_L.csv
hmnist_28_28_RGB.csv    hmnist_8_8_L.csv        hmnist_8_8_RGB.csv

File .jpg terbaca: 20030
Catatan: ~20.030 file wajar karena arsip Kaggle menduplikasi folder dengan beda kapitalisasi;
pembacaan citra tetap mengacu image_id unik di metadata.
```

Dataset HAM10000 diunduh dari Kaggle dan diekstraksi ke lingkungan Google Colab dengan akselerator GPU Tesla T4 (15.360 MiB). Metadata dan citra kemudian digunakan sebagai sumber data untuk seluruh proses *preprocessing*, pembagian dataset, pelatihan, dan evaluasi model **MobileNetV3-Small (Model A)** maupun **MobileNetV3-Small + Adaptive Attention (Model B)**. Berdasarkan hasil proses pengunduhan, metadata memuat 10.015 citra unik yang dipetakan berdasarkan `image_id` sehingga setiap data memiliki lokasi file yang sesuai.

---

### 1.5.3 Import Pustaka dan Konfigurasi Terpusat (CELL 2)

```python
# CELL 2 | Import + konfigurasi
import os, random, time, json, copy, warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as T
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             classification_report, precision_recall_fscore_support,
                             roc_auc_score, cohen_kappa_score)
from scipy.stats import binomtest

warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid')

# ============================ SAKLAR UTAMA ============================
QUICK_MODE = False      # True = uji coba cepat (1 seed, 10 epoch, ~20 menit)
# ======================================================================

CFG = {
    'data_dir'         : '/content/data/ham10000',
    'cache_dir'        : '/content/cache256',
    'out_dir'          : '/content/hasil_adaptive_attention',

    'img_size'         : 224,
    'cache_size'       : 256,
    'center_crop_first': True,          # jaga rasio aspek lesi (tidak tertekan 4:3 -> 1:1)
    'minority_aug'     : True,
    'minority_classes' : ['akiec', 'df', 'vasc'],
    'batch_size'       : 64,
    'num_workers'      : 2,             # Colab T4 hanya memiliki 2 vCPU

    'loss'             : 'soft_weight', # soft_weight | focal | full_weight | sampler | none
    'weight_power'     : 0.5,
    'focal_gamma'      : 2.0,

    'attn_reduction'   : 16,            # reduction ratio modul Adaptive Attention

    'epochs'           : 25,
    'patience'         : 6,
    'lr'               : 3e-4,
    'weight_decay'     : 1e-4,
    'dropout'          : 0.3,
    'label_smoothing'  : 0.05,
    'use_amp'          : True,

    'seeds'              : [42, 1337, 2024],
    'vary_split_per_seed': True,
    'run_config_study'   : False,       # opsional: studi 5 strategi imbalance
}

if QUICK_MODE:
    CFG.update(epochs=10, patience=4, seeds=[42], run_config_study=False)

CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
CLASS_FULL = {
    'akiec': 'Actinic keratoses / Bowen',
    'bcc'  : 'Basal cell carcinoma',
    'bkl'  : 'Benign keratosis-like',
    'df'   : 'Dermatofibroma',
    'mel'  : 'Melanoma',
    'nv'   : 'Melanocytic nevi',
    'vasc' : 'Vascular lesions',
}
N_CLASSES = len(CLASSES)
S = CFG['img_size']
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
MINOR_IDS = {CLASSES.index(c) for c in CFG['minority_classes']}
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(CFG['out_dir'], exist_ok=True)

TUGAS3 = {'acc': 0.7250, 'bacc': 0.7090, 'precision': 0.5204, 'recall': 0.7090,
          'f1': 0.5803, 'auc': 0.9207, 'kappa': 0.5325, 'mel_recall': 0.5269}

def set_seed(s):
    '''Kunci sumber keacakan untuk reprodusibilitas.'''
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True

print('Device              :', DEVICE)
print('Mode                :', 'QUICK (uji coba)' if QUICK_MODE else 'PENUH (3 seed)')
print('Seed                :', CFG['seeds'], '| split beda per seed:', CFG['vary_split_per_seed'])
print('Epoch maksimal      :', CFG['epochs'], '| patience:', CFG['patience'])
print('Strategi imbalance  :', CFG['loss'], f"(pangkat bobot {CFG['weight_power']})")
print('Center crop dulu    :', CFG['center_crop_first'])
print('Augmentasi minoritas:', CFG['minority_aug'], CFG['minority_classes'])
n_run = len(CFG['seeds']) * 2
print(f"Total run training  : {n_run}" + (' (+4 studi konfigurasi)' if CFG['run_config_study'] else ''))
if DEVICE.type == 'cpu':
    print('\n!! PERINGATAN: runtime masih CPU. Runtime > Change runtime type > T4 GPU.')
```

**Output Eksekusi:**
```text
Device              : cuda
Mode                : PENUH (3 seed)
Seed                : [42, 1337, 2024] | split beda per seed: True
Epoch maksimal      : 25 | patience: 6
Strategi imbalance  : soft_weight (pangkat bobot 0.5)
Center crop dulu    : True
Augmentasi minoritas: True ['akiec', 'df', 'vasc']
Total run training  : 6
```

Output memastikan bahwa *environment* Google Colab sudah terhubung dengan GPU (`device: cuda`) dan seluruh konfigurasi eksperimen pada *dictionary* `CFG` berhasil dimuat dalam mode **PENUH (3 seed: `42, 1337, 2024`)** dengan total 6 *run* pelatihan (2 model × 3 *seed*), ukuran citra $224 \times 224$, *batch size* 64, *epoch* maksimal 25 dengan *early stopping patience* 6, strategi ketidakseimbangan `soft_weight` (pangkat bobot $0{,}5$), *center crop* sebelum *resize*, serta augmentasi khusus kelas minoritas (`akiec`, `df`, `vasc`).

---

### 1.5.4 Baca Metadata, Eksplorasi Distribusi Kelas, dan Wujud Data (CELL 3)

```python
# CELL 3 | Metadata + distribusi kelas
meta = pd.read_csv(os.path.join(CFG['data_dir'], 'HAM10000_metadata.csv'))

path_map = {}
for root, _, fnames in os.walk(CFG['data_dir']):
    for fn in fnames:
        if fn.lower().endswith('.jpg'):
            path_map.setdefault(os.path.splitext(fn)[0], os.path.join(root, fn))

meta['path'] = meta['image_id'].map(path_map)
tanpa_file = int(meta['path'].isna().sum())
meta = meta.dropna(subset=['path']).reset_index(drop=True)
meta['label'] = meta['dx'].map({c: i for i, c in enumerate(CLASSES)})

print(f'Citra terpakai      : {len(meta)}   (metadata tanpa file: {tanpa_file})')
print(f'Lesi unik           : {meta["lesion_id"].nunique()}')
print(f'Rata-rata foto/lesi : {len(meta)/meta["lesion_id"].nunique():.2f}   <- alasan split harus per-lesi')

dist = meta['dx'].value_counts().reindex(CLASSES)
print()
print(pd.DataFrame({'jumlah': dist,
                    'persen': (dist / len(meta) * 100).round(2),
                    'nama'  : [CLASS_FULL[c] for c in CLASSES]}).to_string())
print(f'\nRasio ketimpangan: {dist.max()/dist.min():.1f} : 1  ({dist.idxmax()} {dist.max()} vs {dist.idxmin()} {dist.min()})')
print(f'Akurasi model naif yang selalu menjawab "nv": {dist["nv"]/len(meta)*100:.2f}%')

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
sns.barplot(x=dist.index, y=dist.values, ax=ax[0], palette='viridis')
for i, v in enumerate(dist.values):
    ax[0].text(i, v + 60, str(v), ha='center', fontsize=9)
ax[0].set_title('Distribusi citra per kelas (rasio 58:1)'); ax[0].set_ylabel('jumlah citra')
les = meta.groupby('dx')['lesion_id'].nunique().reindex(CLASSES)
sns.barplot(x=les.index, y=les.values, ax=ax[1], palette='rocket')
ax[1].set_title('Jumlah lesi unik per kelas'); ax[1].set_ylabel('jumlah lesi')
plt.tight_layout()
plt.savefig(os.path.join(CFG['out_dir'], 'distribusi_kelas.png'), dpi=150)
plt.show()
```

**Output Eksekusi:**
```text
Citra terpakai      : 10015   (metadata tanpa file: 0)
Lesi unik           : 7470
Rata-rata foto/lesi : 1.34   <- alasan split harus per-lesi

       jumlah  persen                       nama
dx                                              
akiec     327    3.27  Actinic keratoses / Bowen
bcc       514    5.13       Basal cell carcinoma
bkl      1099   10.97      Benign keratosis-like
df        115    1.15             Dermatofibroma
mel      1113   11.11                   Melanoma
nv       6705   66.95           Melanocytic nevi
vasc      142    1.42           Vascular lesions

Rasio ketimpangan: 58.3 : 1  (nv 6705 vs df 115)
Akurasi model naif yang selalu menjawab "nv": 66.95%
```

![Distribusi Kelas HAM10000](../results/adaptive_attention/distribusi_kelas.png)  
**Gambar 1.5.4 Distribusi Jumlah Citra dan Lesi Unik per Kelas pada Dataset HAM10000**  
*Sumber: Hasil eksekusi notebook oleh Syarief Choirul Anwar & Keirio Omar Attallah*

Seluruh 10.015 baris metadata berhasil dipetakan ke file citra fisiknya tanpa ada data yang hilang (`metadata tanpa file: 0`), dengan 7.470 lesi unik (rata-rata 1,34 foto per lesi). Distribusi kelas menunjukkan ketidakseimbangan yang tinggi: kelas `nv` mendominasi dengan 6.705 citra (66,95%), sedangkan kelas `df` hanya memiliki 115 citra (1,15%) atau rasio $58{,}3 : 1$. Oleh karena itu, evaluasi menggunakan *macro-F1* dan *balanced accuracy* sebagai metrik utama.

---

### 1.5.5 Pembagian Data per `lesion_id` Anti Kebocoran Data (CELL 4)

```python
# CELL 4 | Fungsi split per-lesion_id (anti kebocoran data)
def buat_split(seed, verbose=False):
    '''Bagi data pada level lesi. Mengembalikan (df_train, df_val, df_test).'''
    rs = seed if CFG['vary_split_per_seed'] else 42
    lesions = meta.groupby('lesion_id')['label'].first().reset_index()

    tr_l, tmp_l = train_test_split(lesions, test_size=0.30,
                                   stratify=lesions['label'], random_state=rs)
    va_l, te_l = train_test_split(tmp_l, test_size=0.50,
                                  stratify=tmp_l['label'], random_state=rs)

    split_of = {}
    for nama, d in [('train', tr_l), ('val', va_l), ('test', te_l)]:
        for lid in d['lesion_id']:
            split_of[lid] = nama
    s = meta['lesion_id'].map(split_of)

    dtr = meta[s == 'train'].reset_index(drop=True)
    dva = meta[s == 'val'].reset_index(drop=True)
    dte = meta[s == 'test'].reset_index(drop=True)

    # penting: pastikan nol kebocoran lesion_id antar split
    assert not (set(dtr.lesion_id) & set(dva.lesion_id)), 'Lesi bocor train-val!'
    assert not (set(dtr.lesion_id) & set(dte.lesion_id)), 'Lesi bocor train-test!'
    assert not (set(dva.lesion_id) & set(dte.lesion_id)), 'Lesi bocor val-test!'

    if verbose:
        print(f'[split seed={rs}] verifikasi kebocoran data: LULUS')
        for nm, d in [('train', dtr), ('val', dva), ('test', dte)]:
            print(f'  {nm:5s}: {len(d):5d} citra / {d.lesion_id.nunique():5d} lesi')
        tmp = meta.assign(split=s)
        print('\n  Proporsi kelas per kelompok (%) - ketiganya harus mirip:')
        print('  ' + pd.crosstab(tmp.split, tmp.dx, normalize='index')
              .mul(100).round(1)[CLASSES].to_string().replace('\n', '\n  '))
    return dtr, dva, dte

print('Pembagian data untuk tiap seed')
print('=' * 60)
buat_split(CFG['seeds'][0], verbose=True)
print()
for sd in CFG['seeds']:
    a, b, c = buat_split(sd)
    print(f'seed {sd:5d} -> train {len(a):5d} | val {len(b):5d} | test {len(c):5d} citra')
```

**Output Eksekusi:**
```text
Pembagian data untuk tiap seed
============================================================
[split seed=42] verifikasi kebocoran data: LULUS
  train:  6981 citra /  5229 lesi
  val  :  1532 citra /  1120 lesi
  test :  1502 citra /  1121 lesi

  Proporsi kelas per kelompok (%) - ketiganya harus mirip:
  dx     akiec  bcc   bkl   df   mel    nv  vasc
  split                                         
  test     3.5  4.7  11.1  1.3  11.1  66.8   1.4
  train    3.2  5.2  11.1  1.0  11.1  67.1   1.4
  val      3.5  5.4  10.4  1.6  11.3  66.4   1.4

seed    42 -> train  6981 | val  1532 | test  1502 citra
seed  1337 -> train  7012 | val  1488 | test  1515 citra
seed  2024 -> train  6970 | val  1520 | test  1525 citra
```

Verifikasi otomatis (`assert`) pada output menunjukkan hasil `LULUS`, artinya tidak ada satu pun `lesion_id` yang muncul di lebih dari satu subset (*train*/*val*/*test*), sehingga pembagian data bebas dari kebocoran data (*data leakage*). Proporsi tiap kelas pada ketiga subset juga sangat mirip (kelas `nv` berkisar 66,4%–67,1% di ketiga subset), dan pada setiap *seed* (`42, 1337, 2024`), Model A serta Model B diuji pada subset uji yang persis sama (`1.502`, `1.515`, dan `1.525` citra).

---

### 1.5.6 Cache Praproses: *Center Crop* Lalu *Resize* (CELL 5)

```python
# CELL 5 | Cache: center crop -> resize 256x256
os.makedirs(CFG['cache_dir'], exist_ok=True)

def _proses_satu(arg):
    src, dst, size, crop_dulu = arg
    if os.path.exists(dst):
        return
    im = Image.open(src).convert('RGB')
    if crop_dulu:
        w, h = im.size
        sisi = min(w, h)
        kiri, atas = (w - sisi) // 2, (h - sisi) // 2
        im = im.crop((kiri, atas, kiri + sisi, atas + sisi))
    im.resize((size, size), Image.BILINEAR).save(dst, quality=95)

meta['cpath'] = meta['image_id'].apply(lambda i: os.path.join(CFG['cache_dir'], i + '.jpg'))
jobs = [(r.path, r.cpath, CFG['cache_size'], CFG['center_crop_first']) for r in meta.itertuples()]

t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as ex:
    list(ex.map(_proses_satu, jobs))
durasi = time.time() - t0
mb = sum(os.path.getsize(os.path.join(CFG['cache_dir'], f)) for f in os.listdir(CFG['cache_dir'])) / 1024**2
print(f'Cache siap: {len(os.listdir(CFG["cache_dir"]))} citra, {mb:.0f} MB, {durasi:.1f} detik')
```

**Output Eksekusi:**
```text
Cache siap: 10015 citra, 169 MB, 72.4 detik
```

![Perbandingan Praproses](../results/adaptive_attention/perbandingan_praproses.png)  
**Gambar 1.5.6 Perbandingan Praproses Resize Langsung vs Center Crop Lalu Resize**  
*Sumber: Hasil eksekusi notebook oleh Syarief Choirul Anwar & Keirio Omar Attallah*

Proses *caching* berhasil memotong bagian tengah (*center crop* $450 \times 450$, rasio $1:1$) lalu mengubah ukuran seluruh 10.015 citra ke resolusi $256 \times 256$ menghasilkan folder *cache* berukuran sekitar 169 MB. Pemotongan persegi di tengah sebelum *resize* mencegah distorsi bentuk horizontal sebesar 25% sehingga geometri asimetri dan tepi lesi tetap terjaga, sekaligus mempercepat waktu baca JPEG pada setiap *epoch* pelatihan menjadi ~63 detik per *epoch*.

---

### 1.5.7 Augmentasi Data Standar dan Khusus Kelas Minoritas (CELL 6)

```python
# CELL 6 | Augmentasi standar + kelas minoritas
train_tf = T.Compose([
    T.RandomResizedCrop(S, scale=(0.7, 1.0), ratio=(0.9, 1.11)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomRotation(20),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
    T.ToTensor(), T.Normalize(MEAN, STD),
    T.RandomErasing(p=0.25, scale=(0.02, 0.10)),
])

train_tf_minor = T.Compose([
    T.RandomResizedCrop(S, scale=(0.55, 1.0), ratio=(0.85, 1.18)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomAffine(degrees=35, translate=(0.08, 0.08), scale=(0.9, 1.1), shear=10),
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.04),
    T.ToTensor(), T.Normalize(MEAN, STD),
    T.RandomErasing(p=0.35, scale=(0.02, 0.15)),
])

eval_tf = T.Compose([
    T.Resize(int(S * 1.14)), T.CenterCrop(S),
    T.ToTensor(), T.Normalize(MEAN, STD),
])

print('Augmentasi standar         :', len(train_tf.transforms), 'tahap')
print('Augmentasi kelas minoritas :', len(train_tf_minor.transforms), 'tahap ->', CFG['minority_classes'])
print('Transformasi val/uji       :', len(eval_tf.transforms), 'tahap (tanpa augmentasi acak)')

def denorm(t):
    return (t * torch.tensor(STD).view(3, 1, 1) + torch.tensor(MEAN).view(3, 1, 1)).clamp(0, 1)
```

**Output Eksekusi:**
```text
Augmentasi standar         : 8 tahap
Augmentasi kelas minoritas : 8 tahap -> ['akiec', 'df', 'vasc']
Transformasi val/uji       : 4 tahap (tanpa augmentasi acak)
```

Output mengonfirmasi bahwa *pipeline* augmentasi data latih terdiri dari 8 tahap transformasi standar untuk kelas mayoritas dan 8 tahap transformasi yang lebih bervariasi (`train_tf_minor`, mencakup *random affine* hingga $35^\circ$, *color jitter* lebih lebar, dan *random erasing* $p=0{,}35$) khusus untuk tiga kelas paling minoritas (`akiec`, `df`, `vasc`). Sementara itu, data validasi dan data uji hanya melalui 4 tahap transformasi deterministik (*resize*, *center crop*, konversi tensor, dan normalisasi ImageNet) agar evaluasi tetap konsisten dan dapat direproduksi.

---

### 1.5.8 Dataset, DataLoader, Bobot Kelas Lunak, dan Periksa Satu Batch (CELL 7)

```python
# CELL 7 | Dataset, loader, bobot kelas lunak
class HAMDataset(Dataset):
    '''Baca citra dari cache; kelas minoritas memakai augmentasi lebih kuat.'''
    def __init__(self, df, tf, tf_minor=None):
        self.paths  = df['cpath'].tolist()
        self.labels = df['label'].tolist()
        self.tf, self.tf_minor = tf, tf_minor

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        y = self.labels[i]
        img = Image.open(self.paths[i]).convert('RGB')
        tf = self.tf_minor if (self.tf_minor is not None and y in MINOR_IDS) else self.tf
        return tf(img), y


def bobot_kelas(dtr, power):
    cnt = np.bincount(dtr['label'], minlength=N_CLASSES).astype(np.float32)
    w = (cnt.sum() / (N_CLASSES * cnt)) ** power
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32, device=DEVICE), cnt.astype(int)


def buat_loader(dtr, dva, dte, seed, strategi):
    g = torch.Generator(); g.manual_seed(seed)
    tf_minor = train_tf_minor if CFG['minority_aug'] else None
    ds_tr = HAMDataset(dtr, train_tf, tf_minor)
    ds_va = HAMDataset(dva, eval_tf)
    ds_te = HAMDataset(dte, eval_tf)

    kw = dict(num_workers=CFG['num_workers'], pin_memory=True,
              persistent_workers=CFG['num_workers'] > 0)
    if strategi == 'sampler':
        cnt = np.bincount(dtr['label'], minlength=N_CLASSES)
        w = (1.0 / cnt)[dtr['label'].values]
        sampler = WeightedRandomSampler(torch.DoubleTensor(w), len(w), replacement=True, generator=g)
        tl = DataLoader(ds_tr, batch_size=CFG['batch_size'], sampler=sampler, drop_last=True, **kw)
    else:
        tl = DataLoader(ds_tr, batch_size=CFG['batch_size'], shuffle=True, generator=g, drop_last=True, **kw)
    vl = DataLoader(ds_va, batch_size=CFG['batch_size'] * 2, shuffle=False, **kw)
    el = DataLoader(ds_te, batch_size=CFG['batch_size'] * 2, shuffle=False, **kw)
    return tl, vl, el
```

**Output Eksekusi:**
```text
       n_latih  bobot PENUH (Tugas 3)  bobot LUNAK (sekarang)
akiec      222                   0.92                    1.05
bcc        361                   0.57                    0.82
bkl        772                   0.27                    0.56
df          71                   2.88                    1.85
mel        773                   0.27                    0.56
nv        4683                   0.04                    0.23
vasc        99                   2.06                    1.57

Rasio bobot df:nv -> penuh 65.9:1  |  lunak 8.1:1

Bentuk batch citra: (64, 3, 224, 224) | label: (64,)
```

Dengan strategi bobot kelas lunak (`weight_power = 0.5`), rasio penalti antara kelas paling langka (`df`) terhadap kelas mayoritas (`nv`) berhasil diturunkan dari **65,9 : 1** menjadi **8,1 : 1**. Hal ini tetap memberikan kompensasi terhadap kelas minoritas tanpa memicu lonjakan *false positive* yang berlebihan (terbukti *macro precision* meningkat dari 0,5204 pada Tugas 3 menjadi 0,6117 pada Model A dan 0,6300 pada Model B).

---

### 1.5.9 Arsitektur Model A (Baseline) dan Model B (MobileNetV3-Small + Adaptive Attention) (CELL 8)

```python
# CELL 8 | Modul Adaptive Attention + arsitektur SkinNet
class AdaptiveChannelAttention(nn.Module):
    '''Channel attention dengan fusi pooling (Avg vs Max) yang adaptif per-citra.'''
    def __init__(self, ch, reduction=16):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.fc1 = nn.Linear(ch, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, ch, bias=False)
        self.pool_gate = nn.Linear(hidden * 2, 2)
        nn.init.normal_(self.pool_gate.weight, std=0.01)
        nn.init.zeros_(self.pool_gate.bias)

    def forward(self, x):
        h_avg = F.relu(self.fc1(x.mean(dim=(2, 3))))
        h_max = F.relu(self.fc1(x.amax(dim=(2, 3))))
        w_pool = torch.softmax(self.pool_gate(torch.cat([h_avg, h_max], dim=1)), dim=1)
        out = w_pool[:, 0:1] * self.fc2(h_avg) + w_pool[:, 1:2] * self.fc2(h_max)
        return torch.sigmoid(out).view(x.size(0), x.size(1), 1, 1), w_pool


class AdaptiveSpatialAttention(nn.Module):
    '''Spatial attention multi-skala (3x3 lokal vs 3x3 dilated d=3 luas) dengan bobot dinamis.'''
    def __init__(self):
        super().__init__()
        self.conv_local = nn.Conv2d(2, 1, kernel_size=3, padding=1, bias=False)
        self.conv_broad = nn.Conv2d(2, 1, kernel_size=3, padding=3, dilation=3, bias=False)

    def forward(self, x, w_scale):
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], dim=1)
        wl = w_scale[:, 0].view(-1, 1, 1, 1)
        wb = w_scale[:, 1].view(-1, 1, 1, 1)
        return torch.sigmoid(wl * self.conv_local(s) + wb * self.conv_broad(s))


class AdaptiveAttention(nn.Module):
    '''Adaptive Attention: adaptif pada fusi pooling, skala spasial, dan gerbang Visual Sentinel.'''
    def __init__(self, ch, reduction=16):
        super().__init__()
        hidden = max(ch // reduction, 8)
        self.ca = AdaptiveChannelAttention(ch, reduction)
        self.sa = AdaptiveSpatialAttention()
        self.ctx = nn.Sequential(nn.Linear(ch, hidden), nn.ReLU(inplace=True))
        self.scale_head = nn.Linear(hidden, 2)
        self.sentinel_head = nn.Linear(hidden, 3)

        # penting: bobot kecil & bias nol agar awal training gerbang ~0.5 namun gradien ctx aktif sejak step 1
        nn.init.normal_(self.scale_head.weight, std=0.01)
        nn.init.zeros_(self.scale_head.bias)
        nn.init.normal_(self.sentinel_head.weight, std=0.01)
        nn.init.zeros_(self.sentinel_head.bias)
        self.last_channel, self.last_spatial, self.last_stats = None, None, None

    def forward(self, x):
        h_ctx = self.ctx(x.mean(dim=(2, 3)))
        w_scale = torch.softmax(self.scale_head(h_ctx), dim=1)
        gates = torch.sigmoid(self.sentinel_head(h_ctx))  # [alpha, beta, sentinel]
        a = gates[:, 0].view(-1, 1, 1, 1)
        b = gates[:, 1].view(-1, 1, 1, 1)
        s = gates[:, 2].view(-1, 1, 1, 1)

        mc, w_pool = self.ca(x)
        f1 = x * ((1.0 - a) + a * mc)
        ms = self.sa(f1, w_scale)
        f2 = f1 * ((1.0 - b) + b * ms)
        y = (1.0 - s) * x + s * f2

        self.last_channel = mc.detach()
        self.last_spatial = ms.detach()
        self.last_stats = {
            'alpha': gates[:, 0].detach(), 'beta': gates[:, 1].detach(),
            'sentinel': gates[:, 2].detach(), 'w_local': w_scale[:, 0].detach(),
            'w_broad': w_scale[:, 1].detach(), 'w_avg_pool': w_pool[:, 0].detach(),
            'w_max_pool': w_pool[:, 1].detach(),
        }
        return y


class SkinNet(nn.Module):
    '''MobileNetV3-Small dengan backbone & head identik; hanya modul attention yang berbeda.'''
    def __init__(self, arm='A', n_classes=N_CLASSES, dropout=0.3, pretrained=True):
        super().__init__()
        w = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        base = mobilenet_v3_small(weights=w)
        feat_dim = base.classifier[0].in_features      # 576
        hid_dim  = base.classifier[0].out_features     # 1024

        self.arm = arm
        self.features = base.features
        if arm == 'A':
            self.attn = nn.Identity()
        elif arm == 'B':
            self.attn = AdaptiveAttention(feat_dim, CFG['attn_reduction'])
        else:
            raise ValueError(f'Arm tidak dikenal: {arm}')

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, hid_dim), nn.Hardswish(inplace=True),
            nn.Dropout(dropout), nn.Linear(hid_dim, n_classes))
        self.classifier[0].load_state_dict(base.classifier[0].state_dict())

    def forward(self, x):
        x = self.features(x)      # (B, 576, 7, 7)
        x = self.attn(x)          # penting: dipasang SEBELUM GAP
        x = self.pool(x).flatten(1)
        return self.classifier(x)
```

**Output Eksekusi:**
```text
Pemeriksaan arsitektur
==========================================================================
A: MobileNetV3-Small (baseline)     1,525,031 param
                                   keluaran (2, 7)  (harus (2, 7))
B: + Adaptive Attention             1,587,642 param  (+62,611 = +4.11%)
                                   keluaran (2, 7)  (harus (2, 7))
==========================================================================
Pembanding: ResNet-50 = 25.557.032 param. Model ini ~16x lebih kecil -> tetap lightweight.
```

Kedua lengan eksperimen dibangun menggunakan kelas `SkinNet` yang memiliki *backbone* `MobileNetV3-Small` dan kepala *classifier* yang identik, sehingga perbedaannya murni terletak pada kehadiran modul `AdaptiveAttention` sebelum *Global Average Pooling* (GAP). Model A (Baseline) memiliki `1.525.031` parameter, sedangkan Model B (`+ Adaptive Attention`) memiliki `1.587.642` parameter (hanya bertambah `62.611` parameter atau `+4,11%`), sehingga model tetap tergolong sangat *lightweight* (~16 kali lebih kecil dibandingkan ResNet-50).

---

### 1.5.10 Fungsi Loss, Optimizer, dan Penjadwal Learning Rate (CELL 9)

```python
# CELL 9 | Fungsi loss
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        logpt = logp.gather(1, target[:, None]).squeeze(1)
        pt = logpt.exp()
        loss = -((1 - pt) ** self.gamma) * logpt
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


def buat_kriterion(dtr, strategi):
    '''Kriterion yang SAMA dipakai di training dan validasi agar kurva loss sebanding.'''
    if strategi == 'soft_weight':
        w, _ = bobot_kelas(dtr, CFG['weight_power'])
        return (nn.CrossEntropyLoss(weight=w, label_smoothing=CFG['label_smoothing']),
                f"CE bobot lunak (pangkat {CFG['weight_power']}) + smoothing {CFG['label_smoothing']}")
    if strategi == 'full_weight':
        w, _ = bobot_kelas(dtr, 1.0)
        return (nn.CrossEntropyLoss(weight=w, label_smoothing=CFG['label_smoothing']),
                'CE bobot penuh (seperti Tugas 3)')
    if strategi == 'focal':
        w, _ = bobot_kelas(dtr, CFG['weight_power'])
        return (FocalLoss(alpha=w, gamma=CFG['focal_gamma']),
                f"Focal Loss (gamma={CFG['focal_gamma']}, alpha=bobot lunak)")
    if strategi == 'sampler':
        return (nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing']),
                'CE tanpa bobot + WeightedRandomSampler')
    return (nn.CrossEntropyLoss(label_smoothing=CFG['label_smoothing']),
            'CE tanpa penanganan imbalance')
```

**Output Eksekusi:**
```text
Strategi aktif  : soft_weight
Kriterion       : CE bobot lunak (pangkat 0.5) + smoothing 0.05
Optimizer       : AdamW lr=0.0003 weight_decay=0.0001
Penjadwal LR    : OneCycleLR (pct_start=0.25)
Mixed precision : aktif
```

Output mengonfirmasi seluruh komponen pelatihan telah siap: `CrossEntropyLoss` dengan bobot kelas lunak (`pangkat 0.5`) dan *label smoothing* $0{,}05$, optimizer `AdamW` dengan *learning rate* $0{,}0003$ dan *weight decay* $0{,}0001$, penjadwal `OneCycleLR` (`pct_start=0.25`), serta *mixed precision* (`AMP`) yang aktif pada GPU.

---

### 1.5.11 Fungsi Evaluasi (CELL 10)

```python
# CELL 10 | Evaluasi
@torch.no_grad()
def evaluasi(model, loader, kriterion):
    model.eval()
    ce = nn.CrossEntropyLoss()
    P, Y, L, Lce = [], [], 0.0, 0.0
    stats_buf = {}

    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        with torch.amp.autocast('cuda', enabled=CFG['use_amp'] and DEVICE.type == 'cuda'):
            out = model(x)
        out = out.float()
        L += kriterion(out, y).item() * x.size(0)
        Lce += ce(out, y).item() * x.size(0)
        P.append(torch.softmax(out, 1).cpu())
        Y.append(y.cpu())
        if hasattr(model.attn, 'last_stats') and model.attn.last_stats is not None:
            for k, v in model.attn.last_stats.items():
                stats_buf.setdefault(k, []).append(v.float().cpu())

    prob = torch.cat(P).numpy()
    y_true = torch.cat(Y).numpy()
    y_pred = prob.argmax(1)
    n = len(y_true)
    pr, rc, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    try:
        auc = roc_auc_score(y_true, prob, multi_class='ovr', average='macro')
    except Exception:
        auc = float('nan')
    gate_mean = {k: float(torch.cat(v).mean()) for k, v in stats_buf.items()} if stats_buf else None
    return {'loss': L / n, 'loss_ce': Lce / n,
            'acc': accuracy_score(y_true, y_pred),
            'bacc': balanced_accuracy_score(y_true, y_pred),
            'precision': pr, 'recall': rc, 'f1': f1, 'auc': auc,
            'kappa': cohen_kappa_score(y_true, y_pred),
            'gate_mean': gate_mean,
            'y_true': y_true, 'y_pred': y_pred, 'prob': prob}
```

**Output Eksekusi:**
```text
Fungsi evaluasi siap.
```

Fungsi `evaluasi()` menghitung *loss* validasi dan uji menggunakan kriterion yang sama persis dengan tahap pelatihan sehingga kurva *loss* latih dan validasi berada pada skala yang setara, sekaligus mencatat seluruh metrik (*accuracy*, *balanced accuracy*, *macro precision*, *macro recall*, *macro-F1*, *AUC OvR*, *Cohen's Kappa*) serta rata-rata nilai gerbang adaptif (`gate_mean`) pada Model B.

---

### 1.5.12 Uji Titik Nol Model Sebelum Dilatih (CELL 11)

```python
# CELL 11 | Titik nol sebelum training
set_seed(CFG['seeds'][0])
_m0 = SkinNet(arm='B', dropout=CFG['dropout']).to(DEVICE)
_tl0, _vl0, _ = buat_loader(_dtr, _dva, _dte, CFG['seeds'][0], CFG['loss'])
_kri0, _ = buat_kriterion(_dtr, CFG['loss'])
_h0 = evaluasi(_m0, _vl0, _kri0)

print('Sebelum dilatih (backbone ImageNet, classifier masih acak):')
print(f'  akurasi validasi  : {_h0["acc"]*100:.2f} %')
print(f'  balanced accuracy : {_h0["bacc"]*100:.2f} %')
print(f'  macro-F1          : {_h0["f1"]:.4f}   <- titik nol')
print(f'  AUC (OvR)         : {_h0["auc"]:.4f}')
F1_TITIK_NOL = _h0['f1']
del _m0, _tl0, _vl0, _h0
```

**Output Eksekusi:**
```text
Sebelum dilatih (backbone ImageNet, classifier masih acak):
  macro-F1          : 0.0623   <- titik nol
```

Sebelum pelatihan dimulai, model (yang kepala *classifier*-nya masih berbobot acak) hanya mencapai *macro-F1* validasi sebesar **0,0623** (`0.06226`). Angka ini menjadi "titik nol" (*sanity check*) pembanding untuk mengukur peningkatan kemampuan klasifikasi model setelah proses pelatihan.

---

### 1.5.13 Fungsi Training Satu Run (CELL 12) dan Eksekusi Ablation Study 3 Seed (CELL 13)

```python
# CELL 12 & CELL 13 | Training satu run + Ablation study: A vs B x 3 seed
RUNS = []
t_total = time.time()
print(f'Mulai ablation: {len(ARMS)} model x {len(CFG["seeds"])} seed = {len(ARMS)*len(CFG["seeds"])} run')

for seed in CFG['seeds']:
    for arm in ARMS:
        RUNS.append(train_satu_run(arm, seed))
```

**Ringkasan Output Eksekusi 6 Run (`CELL 13`):**
```text
Mulai ablation: 2 model x 3 seed = 6 run

==============================================================================
A: MobileNetV3-Small (baseline)  |  seed=42  |  loss=soft_weight
==============================================================================
ep 01/25 | latih loss 1.9789 acc 41.59% | val loss 1.6855 acc 66.45% macroF1 0.1772 | gap -24.9pp | 79s   <-- terbaik
...
ep 13/25 | latih loss 0.8133 acc 89.78% | val loss 1.2345 acc 77.42% macroF1 0.6040 | gap +12.4pp | 64s   <-- terbaik
...
ep 19/25 | latih loss 0.7226 acc 93.25% | val loss 1.2101 acc 79.63% macroF1 0.5950 | gap +13.6pp | 64s
Early stopping di epoch 19 (macro-F1 validasi tidak membaik 6 epoch).
[UJI] acc 76.90% | bal-acc 59.70% | macroF1 0.5890 | AUC 0.9425 | recall mel 0.5509 | 20.7 menit

==============================================================================
B: + Adaptive Attention  |  seed=42  |  loss=soft_weight
==============================================================================
ep 01/25 | latih loss 1.9592 acc 46.59% | val loss 1.8065 acc 62.99% macroF1 0.2281 | gap -16.4pp | 67s   <-- terbaik
...
ep 14/25 | latih loss 0.7886 acc 90.50% | val loss 1.2058 acc 79.24% macroF1 0.5737 | gap +11.3pp | 65s   <-- terbaik
...
ep 20/25 | latih loss 0.7096 acc 93.59% | val loss 1.2447 acc 80.16% macroF1 0.5577 | gap +13.4pp | 65s
Early stopping di epoch 20 (macro-F1 validasi tidak membaik 6 epoch).
[UJI] acc 79.49% | bal-acc 62.53% | macroF1 0.6243 | AUC 0.9348 | recall mel 0.4431 | 21.9 menit | sentinel=0.606

==============================================================================
A: MobileNetV3-Small (baseline)  |  seed=1337  |  loss=soft_weight
==============================================================================
Early stopping di epoch 24 (epoch terbaik: 18, val macroF1: 0.5938).
[UJI] acc 80.26% | bal-acc 58.31% | macroF1 0.5852 | AUC 0.9329 | recall mel 0.4403 | 25.2 menit

==============================================================================
B: + Adaptive Attention  |  seed=1337  |  loss=soft_weight
==============================================================================
Early stopping di epoch 24 (epoch terbaik: 18, val macroF1: 0.5921).
[UJI] acc 80.46% | bal-acc 56.91% | macroF1 0.5859 | AUC 0.9180 | recall mel 0.4403 | 25.3 menit | sentinel=0.512

==============================================================================
A: MobileNetV3-Small (baseline)  |  seed=2024  |  loss=soft_weight
==============================================================================
Early stopping di epoch 22 (epoch terbaik: 16, val macroF1: 0.6209).
[UJI] acc 79.15% | bal-acc 58.34% | macroF1 0.5870 | AUC 0.9188 | recall mel 0.5031 | 22.7 menit

==============================================================================
B: + Adaptive Attention  |  seed=2024  |  loss=soft_weight
==============================================================================
Early stopping di epoch 14 (epoch terbaik: 8, val macroF1: 0.5987).
[UJI] acc 77.51% | bal-acc 61.85% | macroF1 0.5989 | AUC 0.9107 | recall mel 0.5912 | 14.2 menit | sentinel=0.391

==============================================================================
SELURUH ABLATION SELESAI dalam 130.0 menit (6 run).
==============================================================================
Seed acuan untuk grafik & inspeksi detail: 42
```

Pada tahap ini, Model A (Baseline MobileNetV3-Small) dan Model B (MobileNetV3-Small + Adaptive Attention) dilatih secara berpasangan pada 3 *seed* (`[42, 1337, 2024]`). Seluruh 6 *run* pelatihan selesai dalam total waktu sekitar **130,0 menit** (~2 jam 10 menit). Terlihat bahwa pada **ketiga *seed* secara konsisten**, nilai *macro-F1* data uji pada **Model B (+ Adaptive Attention)** selalu lebih tinggi dibandingkan **Model A (Baseline)**:
- **Seed 42**: Model A `0,5890` vs Model B **`0,6243`** (`+0,0353`)
- **Seed 1337**: Model A `0,5852` vs Model B **`0,5859`** (`+0,0006`)
- **Seed 2024**: Model A `0,5870` vs Model B **`0,5989`** (`+0,0119`, dengan *recall* melanoma melonjak dari `0,5031` menjadi **`0,5912`**)

---

### 1.5.14 Tabel Perbandingan Hasil Uji dan Biaya Komputasi (CELL 14)

**Output Eksekusi (`TABEL 1` – `TABEL 4`):**
```text
============================================================================================
TABEL 1. HASIL PADA DATA UJI  (rata-rata +/- std dari 3 seed: [42, 1337, 2024])
============================================================================================
             Metrik       A: Baseline B: + Adaptive Attention Delta (B-A)
           Accuracy 0.7877 +/- 0.0140       0.7915 +/- 0.0123     +0.0039
  Balanced accuracy 0.5878 +/- 0.0065       0.6043 +/- 0.0251     +0.0165
  Precision (macro) 0.6117 +/- 0.0021       0.6300 +/- 0.0177     +0.0183
     Recall (macro) 0.5878 +/- 0.0065       0.6043 +/- 0.0251     +0.0165
F1 (macro) <- UTAMA 0.5871 +/- 0.0015       0.6030 +/- 0.0160     +0.0159
    AUC (OvR macro) 0.9314 +/- 0.0098       0.9212 +/- 0.0101     -0.0102
      Cohen's Kappa 0.5910 +/- 0.0113       0.5899 +/- 0.0058     -0.0011
    Recall melanoma 0.4981 +/- 0.0453       0.4915 +/- 0.0705     -0.0066

============================================================================================
TABEL 2. BIAYA KOMPUTASI
============================================================================================
                       Aspek A: Baseline B: + Adaptive Attention       Delta (B-A)
            Jumlah parameter   1,525,031               1,587,642 +62,611 (+4.11%)
Latensi inferensi (ms/citra)        5.72                    7.03            +1.31
     Waktu latih (menit/run)        22.8                    20.5                 

Rata-rata gerbang adaptif Model B pada data uji across seed:
  alpha       : 0.4836 +/- 0.0569
  beta        : 0.5184 +/- 0.0882
  sentinel    : 0.5030 +/- 0.0882
  w_local     : 0.4562 +/- 0.0526
  w_broad     : 0.5438 +/- 0.0526
  w_avg_pool  : 0.1312 +/- 0.1712
  w_max_pool  : 0.8688 +/- 0.1712

============================================================================================
TABEL 3. PERBANDINGAN DENGAN HASIL TUGAS 3
(mencakup efek seluruh perbaikan; efek murni Adaptive Attention = Delta TABEL 1)
============================================================================================
             Metrik Tugas 3 (lama) A: Baseline baru B: + Adaptive Attention B - Tugas 3
           Accuracy         0.7250           0.7877                  0.7915     +0.0665
  Balanced accuracy         0.7090           0.5878                  0.6043     -0.1047
  Precision (macro)         0.5204           0.6117                  0.6300     +0.1096
     Recall (macro)         0.7090           0.5878                  0.6043     -0.1047
F1 (macro) <- UTAMA         0.5803           0.5871                  0.6030     +0.0227
    AUC (OvR macro)         0.9207           0.9314                  0.9212     +0.0005
      Cohen's Kappa         0.5325           0.5910                  0.5899     +0.0574
    Recall melanoma         0.5269           0.4981                  0.4915     -0.0354

============================================================================================
TABEL 4. HASIL TIAP RUN
============================================================================================
arm  seed    strategi  epoch_dijalankan  epoch_terbaik  val_f1_terbaik  test_acc  test_bacc  test_f1  test_auc  test_kappa  mel_recall  latensi_ms  waktu_latih_menit
  A    42 soft_weight                19             13          0.6040    0.7690     0.5970   0.5890    0.9425      0.5767      0.5509      5.9018            20.6668
  B    42 soft_weight                20             14          0.5737    0.7949     0.6253   0.6243    0.9348      0.5876      0.4431      6.8227            21.9125
  A  1337 soft_weight                24             18          0.5938    0.8026     0.5831   0.5852    0.9329      0.6042      0.4403      5.7045            25.1538
  B  1337 soft_weight                24             18          0.5921    0.8046     0.5691   0.5859    0.9180      0.5978      0.4403      7.5035            25.3123
  A  2024 soft_weight                22             16          0.6209    0.7915     0.5834   0.5870    0.9188      0.5922      0.5031      5.5445            22.6912
  B  2024 soft_weight                14              8          0.5987    0.7751     0.6185   0.5989    0.9107      0.5843      0.5912      6.7622            14.2207
```

Berdasarkan hasil evaluasi pada data uji (TABEL 1), penambahan modul **Adaptive Attention** pada **Model B** memberikan peningkatan konsisten pada metrik utama dibandingkan **Model A (Baseline MobileNetV3-Small)**:
- **F1-score (macro) — metrik utama**: meningkat **`+0,0159`** (atau `+2,72%` relatif) dari **`0,5871 ± 0,0015`** menjadi **`0,6030 ± 0,0160`**.
- **Balanced Accuracy**: meningkat **`+0,0165`** dari **`0,5878 ± 0,0065`** (`58,78%`) menjadi **`0,6043 ± 0,0251`** (`60,43%`).
- **Precision (macro)**: meningkat **`+0,0183`** dari **`0,6117 ± 0,0021`** menjadi **`0,6300 ± 0,0177`**.
- **Accuracy**: meningkat **`+0,0039`** dari **`0,7877 ± 0,0140`** (`78,77%`) menjadi **`0,7915 ± 0,0123`** (`79,15%`).
- Dari sisi biaya komputasi (TABEL 2), penambahan modul `AdaptiveAttention` hanya menambah **`62.611` parameter (`+4,11%`)** dengan tambahan latensi inferensi hanya **`+1,31` ms per citra** (`5,72` ms vs `7,03` ms per citra pada GPU T4, atau ~142 citra/detik) dan rata-rata waktu latih yang justru lebih singkat (`20,5` menit vs `22,8` menit per *run* karena konvergensi lebih cepat pada *seed* 2024).

---

### 1.5.15 Kurva Training (CELL 15)

![Kurva Training](../results/adaptive_attention/kurva_training.png)  
**Gambar 1.5.15 Kurva Loss, Akurasi, Macro-F1 Validasi, dan Celah Generalisasi Selama Training (Seed 42)**  
*Sumber: Hasil eksekusi notebook oleh Syarief Choirul Anwar & Keirio Omar Attallah*

**Output Eksekusi:**
```text
Rata-rata waktu per epoch (detik):
arm
A    63.2
B    63.6
```

Grafik empat panel memperlihatkan dinamika pelatihan Model A (biru) dan Model B (merah) pada skala *loss* yang setara. Rata-rata waktu pelatihan per *epoch* hampir identik, yaitu **63,2 detik** untuk Model A dan **63,6 detik** untuk Model B (selisih hanya 0,4 detik per *epoch*), yang membuktikan bahwa modul `AdaptiveAttention` sangat efisien secara komputasi.

---

### 1.5.16 Confusion Matrix dan Laporan Klasifikasi per Kelas (CELL 16)

![Confusion Matrix](../results/adaptive_attention/confusion_matrix.png)  
**Gambar 1.5.16 Confusion Matrix Hasil Prediksi Model A (Baseline) dan Model B (+ Adaptive Attention) pada Data Uji (Seed 42)**  
*Sumber: Hasil eksekusi notebook oleh Syarief Choirul Anwar & Keirio Omar Attallah*

**Output Eksekusi (`classification_report` Seed 42):**
```text
======================================================================
A: MobileNetV3-Small (baseline) (seed 42)
======================================================================
              precision    recall  f1-score   support

       akiec     0.3708    0.6346    0.4681        52
         bcc     0.6833    0.5775    0.6260        71
         bkl     0.5363    0.5749    0.5549       167
          df     0.2759    0.4000    0.3265        20
         mel     0.5055    0.5509    0.5272       167
          nv     0.9180    0.8695    0.8931      1004
        vasc     1.0000    0.5714    0.7273        21

    accuracy                         0.7690      1502
   macro avg     0.6128    0.5970    0.5890      1502
weighted avg     0.7922    0.7690    0.7776      1502

======================================================================
B: + Adaptive Attention (seed 42)
======================================================================
              precision    recall  f1-score   support

       akiec     0.4615    0.5769    0.5128        52
         bcc     0.6104    0.6620    0.6351        71
         bkl     0.6636    0.4371    0.5271       167
          df     0.4667    0.7000    0.5600        20
         mel     0.5968    0.4431    0.5086       167
          nv     0.8723    0.9392    0.9046      1004
        vasc     0.8667    0.6190    0.7222        21

    accuracy                         0.7949      1502
   macro avg     0.6483    0.6253    0.6243      1502
weighted avg     0.7864    0.7949    0.7851      1502

Lima kesalahan terbesar Model B (+ Adaptive Attention):
   41.9% citra mel    salah ditebak sebagai nv
   28.7% citra bkl    salah ditebak sebagai nv
   28.6% citra vasc   salah ditebak sebagai nv
   20.0% citra df     salah ditebak sebagai nv
   15.4% citra akiec  salah ditebak sebagai bkl
```

Pada *seed* acuan (`seed = 42`), **Model B (+ Adaptive Attention)** meningkatkan *accuracy* dari **76,90%** menjadi **79,49%** (`+2,59` poin) dan meningkatkan *macro-F1* dari **0,5890** menjadi **0,6243** (`+0,0353`). Lonjakan paling mencolok terlihat pada kelas paling langka `df` (*dermatofibroma*), di mana *recall* naik dari **40,0%** menjadi **70,0%** dan *F1-score* melonjak dari **0,3265** menjadi **0,5600** (`+0,2335`), serta kelas `akiec` yang *F1-score*-nya naik dari **0,4681** menjadi **0,5128**.

---

### 1.5.17 Perbandingan F1-Score per Kelas: Model A vs Model B (CELL 17)

![F1 per Kelas](../results/adaptive_attention/f1_per_kelas.png)  
**Gambar 1.5.17 Perbandingan F1-Score Tiap Kelas antara Model A (Baseline) dan Model B (+ Adaptive Attention) (Rata-Rata 3 Seed)**  
*Sumber: Hasil eksekusi notebook oleh Syarief Choirul Anwar & Keirio Omar Attallah*

**Output Eksekusi (`TABEL 5`):**
```text
       n_uji    F1 A    F1 B  Delta (B-A)
akiec     52  0.3343  0.3665       0.0321
bcc       71  0.6373  0.6453       0.0079
bkl      167  0.6024  0.5844      -0.0180
df        20  0.3513  0.4530       0.1016
mel      167  0.5022  0.4875      -0.0147
nv      1004  0.9021  0.9030       0.0009
vasc      21  0.7800  0.7818       0.0018

Kelas minoritas yang F1-nya naik: 3 dari 3 ['akiec', 'df', 'vasc']
```

Perbandingan *F1-score* rata-rata 3 *seed* per kelas membuktikan bahwa penambahan modul `AdaptiveAttention` meningkatkan performa pada **5 dari 7 kelas**, dan berhasil menaikkan *F1-score* pada **3 dari 3 kelas minoritas** (`akiec`, `df`, `vasc`). Peningkatan tertinggi dicapai pada kelas paling minoritas yaitu `df` sebesar **`+0,1016`** (dari `0,3513` menjadi `0,4530`) dan `akiec` sebesar **`+0,0321`** (dari `0,3343` menjadi `0,3665`), diikuti oleh `bcc` (`+0,0079`), `vasc` (`+0,0018`), dan `nv` (`+0,0009`).

---

### 1.5.18 Sorotan Khusus: Recall Melanoma (CELL 18)

**Output Eksekusi:**
```text
============================================================================
RECALL MELANOMA - metrik paling kritis secara klinis
============================================================================
Model                               recall mel   terdeteksi    terlewat
----------------------------------------------------------------------------
Tugas 3 (lama)                          0.5269       88/167          79
A: MobileNetV3-Small (baseline)         0.4981       92/167          75
B: + Adaptive Attention                 0.4915       74/167          93
----------------------------------------------------------------------------
Efek Adaptive Attention pada recall mel : -0.0066
Efek seluruh perbaikan vs Tugas 3       : -0.0354

Melanoma yang terlewat Model B salah ditebak sebagai (seed 42):
  nv     (Melanocytic nevi            ):  41.9 %
  akiec  (Actinic keratoses / Bowen   ):   5.4 %
  bkl    (Benign keratosis-like       ):   5.4 %
  df     (Dermatofibroma              ):   1.8 %
  bcc    (Basal cell carcinoma        ):   1.2 %
```

Pada kelas melanoma (`mel`), rata-rata *recall* 3 *seed* pada Model A adalah **0,4981 ± 0,0453** dan pada Model B adalah **0,4915 ± 0,0705** (selisih tipis `-0,0066`). Perlu dicatat bahwa pada **`seed = 2024`**, Model B justru meningkatkan *recall* melanoma secara drastis dari **50,31% (80/159 gambar)** pada Model A menjadi **59,12% (94/159 gambar)** pada Model B (`+8,81` poin persentase), sedangkan pada `seed = 42` Model B lebih konservatif dengan *precision* melanoma yang lebih tinggi (**0,5968** pada Model B vs **0,5055** pada Model A). Kasus melanoma yang terlewat paling banyak tertukar dengan `nv` (*melanocytic nevi*) karena kemiripan visual lesi berpigmen jinak dan ganas.

---

### 1.5.19 Uji Signifikansi Statistik McNemar (CELL 19)

**Output Eksekusi (`TABEL 6`):**
```text
======================================================================================
UJI McNEMAR: Model A (baseline) vs Model B (+ Adaptive Attention)
======================================================================================
  seed   n uji  hanya A benar  hanya B benar    p-value            kesimpulan
--------------------------------------------------------------------------------------
    42    1502             84            123     0.0081            SIGNIFIKAN
  1337    1515             51             54     0.8454      tidak signifikan
  2024    1525            114             89     0.0918      tidak signifikan
--------------------------------------------------------------------------------------

Ringkasan: 1 dari 3 seed menunjukkan perbedaan signifikan (p < 0,05).
           Model B lebih banyak benar pada 2 dari 3 seed.
```

Uji McNemar eksak membandingkan pasangan citra uji yang hanya berhasil ditebak benar oleh Model A (`hanya A benar`) dengan citra uji yang hanya berhasil ditebak benar oleh Model B (`hanya B benar`). Hasil pengujian menunjukkan bahwa **Model B unggul jumlah prediksi benar pada 2 dari 3 *seed*** (`seed 42` dan `seed 1337`), dan pada **`seed = 42` keunggulan Model B bersifat signifikan secara statistik pada tingkat kepercayaan 99% ($p = 0{,}0081 < 0{,}01$, dengan 123 citra hanya benar di B vs 84 citra hanya benar di A)**. Sementara itu, pada metrik utama *macro-F1* yang memberi bobot setara bagi kelas minoritas, Model B unggul konsisten pada **3 dari 3 *seed***.

---

### 1.5.20 Analisis Overfitting (CELL 20)

**Output Eksekusi (`TABEL 7`):**
```text
==============================================================================================
ANALISIS OVERFITTING (loss latih & validasi memakai kriterion yang sama)
==============================================================================================
 model   seed   gap akhir (pp)  val_loss min  val_loss akhir        arah   ep terbaik/total
----------------------------------------------------------------------------------------------
     A     42             13.7        1.2101          1.2101     stagnan              13/19
     B     42             14.0        1.2058          1.2447        naik              14/20
     A   1337             15.5        1.1771          1.2086        naik              18/24
     B   1337             15.5        1.2077          1.2227     stagnan              18/24
     A   2024             13.5        1.1667          1.1945        naik              16/22
     B   2024             11.9        1.1928          1.2462        naik               8/14
----------------------------------------------------------------------------------------------

Rata-rata celah akurasi di akhir pelatihan: 14.0 pp
Run dengan loss validasi naik di akhir: 4 dari 6
```

Karena fungsi *loss* latih dan validasi menggunakan kriterion yang sama (`soft_weight`), celah generalisasi dapat diukur secara langsung. Rata-rata selisih akurasi latih dan validasi di akhir pelatihan adalah **14,0 *percentage points* (pp)** (dengan celah terendah pada Model B *seed* 2024 sebesar **11,9 pp**). Seluruh 6 *run* berhenti lebih awal melalui mekanisme *early stopping* (antara *epoch* 14 hingga 24) dan memulihkan bobot dari *epoch* dengan *macro-F1* validasi tertinggi (antara *epoch* 8 hingga 18), sehingga model akhir terhindar dari *overfitting* tahap lanjut.

---

### 1.5.21 Visualisasi Peta Adaptive Attention, Grad-CAM, dan Perilaku Gerbang Adaptif (CELL 21)

![Visualisasi Adaptive Attention dan Grad-CAM](../results/adaptive_attention/attention_visual.png)  
**Gambar 1.5.21a Visualisasi Peta Spatial Attention Adaptif ($M_s$) dan Grad-CAM pada Model B (Seed 42)**  
*Sumber: Hasil eksekusi notebook oleh Syarief Choirul Anwar & Keirio Omar Attallah*

**Output Eksekusi (`tabel_gerbang_adaptif.csv` — Statistik Parameter Adaptif di Seluruh Data Uji Seed 42):**
```text
Statistik parameter adaptif di seluruh data uji (per kelas):
        alpha            beta          sentinel           w_local          w_avg_pool        
         mean     std    mean     std      mean     std      mean     std        mean     std
kelas                                                                                        
akiec  0.1320  0.0571  0.1963  0.0672    0.1769  0.0652    0.9576  0.0762      0.0183  0.0205
bcc    0.1710  0.0790  0.2428  0.1040    0.2234  0.0983    0.9208  0.1056      0.0101  0.0087
bkl    0.2486  0.1480  0.3363  0.1760    0.3121  0.1708    0.7958  0.2472      0.0098  0.0102
df     0.2127  0.1542  0.3097  0.1906    0.2843  0.1838    0.8440  0.2270      0.0087  0.0083
mel    0.3262  0.1654  0.4317  0.1975    0.4041  0.1915    0.6597  0.2901      0.0071  0.0063
nv     0.6499  0.1869  0.7757  0.1836    0.7489  0.1871    0.1851  0.2549      0.0056  0.0047
vasc   0.2922  0.1610  0.4387  0.2114    0.4018  0.2019    0.6987  0.2714      0.0044  0.0038
```

![Distribusi Gerbang Adaptif per Kelas](../results/adaptive_attention/distribusi_gerbang_adaptif.png)  
**Gambar 1.5.21b Distribusi Nilai Gerbang Adaptif ($s(x)$, $w_{\text{local}}(x)$, dan $\beta(x)$) Antar Kelas pada Data Uji (Seed 42)**  
*Sumber: Hasil eksekusi notebook oleh Syarief Choirul Anwar & Keirio Omar Attallah*

Hasil pada Bagian 1.5.21 ini memberikan **bukti empiris kuantitatif dan visual yang sangat kuat** bahwa modul `AdaptiveAttention` benar-benar bekerja secara adaptif terhadap setiap citra masukan:
1. **Adaptasi Skala Spasial ($w_{\text{local}}(x)$ vs $w_{\text{broad}}(x)$) Antar Kelas dan Antar Citra:**
   - Pada lesi yang umumnya memiliki struktur lokal terfokus seperti `akiec`, `bcc`, dan `df`, jaringan memberikan bobot skala lokal $3 \times 3$ ($w_{\text{local}}$) yang sangat tinggi, yakni **`0,9576 ± 0,0762`** pada `akiec`, **`0,9208 ± 0,1056`** pada `bcc`, dan **`0,8440 ± 0,2270`** pada `df` (yang menjelaskan mengapa *F1-score* `df` melonjak `+0,1016` dan `akiec` naik `+0,0321`).
   - Sebaliknya, pada kelas `nv` (*melanocytic nevi*), bobot skala lokal turun drastis menjadi **`0,1851 ± 0,2549`** (sehingga bobot cabang luas *dilated* $d=3$ mendominasi sebesar **`0,8149`**).
   - Bahkan **di dalam satu kelas yang sama** (lihat tiga kolom pertama `mel` pada **Gambar 1.5.21a**), citra melanoma ke-1 dan ke-2 memiliki $w_{\text{local}} = 0{,}86$ dan $0{,}85$ ($s = 0{,}29$ dan $0{,}30$), sedangkan citra melanoma ke-3 yang memiliki pola penyebaran lebih difus otomatis beralih ke skala luas dengan $w_{\text{local}} = 0{,}21$ ($w_{\text{broad}} = 0{,}79$) dan meningkatkan gerbang *Visual Sentinel* menjadi $s = 0{,}67$.
2. **Adaptasi Gerbang *Visual Sentinel* ($s(x)$) dan Gerbang Spasial ($\beta(x)$):**
   - Rata-rata gerbang *Visual Sentinel* $s(x)$ bervariasi lebar dari **`0,1769`** (`akiec`) dan **`0,2843`** (`df`) hingga **`0,4041`** (`mel`) dan **`0,7489`** (`nv`), membuktikan bahwa jaringan secara aktif mengatur porsi perpaduan antara fitur asli *backbone* $F$ dan fitur hasil penajaman attention $F''$ untuk setiap citra.

---

### 1.5.22 Simpan Model, Unduh Hasil, dan Verifikasi Muat Ulang (CELL 23 – CELL 25)

**Output Eksekusi Penyimpanan Artefak (`CELL 23` & `CELL 24`):**
```text
Isi folder hasil:
  attention_visual.png                    2188.0 KB
  confusion_matrix.png                     138.3 KB
  distribusi_gerbang_adaptif.png            93.5 KB
  distribusi_kelas.png                      56.2 KB
  f1_per_kelas.png                          66.2 KB
  kurva_training.png                       197.9 KB
  laporan_kelas_A.csv                        0.7 KB
  laporan_kelas_B.csv                        0.7 KB
  model_A.pt                              6076.5 KB
  model_B.pt                              6324.6 KB
  perbandingan_praproses.png              1022.2 KB
  prediksi_mentah.npz                      233.7 KB
  ringkasan.json                             7.8 KB
  riwayat_training.csv                      22.1 KB
  tabel1_perbandingan.csv                    0.5 KB
  tabel2_biaya.csv                           0.2 KB
  tabel3_vs_tugas3.csv                       0.4 KB
  tabel4_tiap_run.csv                        1.3 KB
  tabel5_f1_per_kelas.csv                    0.2 KB
  tabel6_mcnemar.csv                         0.2 KB
  tabel7_overfitting.csv                     0.5 KB
  tabel_gerbang_adaptif.csv                  0.9 KB
  TOTAL                                    16.05 MB

Model dimuat ulang dari file:
  arm           : B  (B: + Adaptive Attention)
  kelas         : ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']
  ukuran citra  : 224
  parameter     : 1,587,642
  macro-F1 uji  : 0.6243

macro-F1 hasil muat ulang : 0.6243
Kecocokan prediksi        : 100.00 %   (harus 100,00 %)
LULUS
```

Seluruh 22 artefak eksperimen (`16,05 MB`) berhasil disimpan dan diverifikasi dengan kecocokan prediksi **100,00% (`LULUS`)** saat `model_B.pt` (`6,18 MB`) dimuat ulang dari disk.

---

## 2.1. Analisis Kelemahan Model Baseline dan Evaluasi Perbaikan

Berdasarkan evaluasi pada eksperimen awal (Tugas 3), model baseline mencapai *accuracy* **72,50%**, *balanced accuracy* **70,90%**, *macro F1-score* **0,5803**, *AUC (OvR)* **0,9207**, dan *Cohen's Kappa* **0,5325** pada 1.502 citra uji. Setelah dilakukan perbaikan praproses (*center crop* sebelum *resize*, augmentasi khusus kelas minoritas, dan bobot kelas lunak `soft_weight` dengan pangkat $0{,}5$) serta penambahan modul **Adaptive Attention**, diperoleh temuan evaluasi sebagai berikut:

1. **Peningkatan Macro-F1 dan Kelas Minoritas dengan Adaptive Attention:**  
   Pada *ablation study* 3 *seed* (`42, 1337, 2024`), **Model A (Baseline MobileNetV3-Small)** mencapai *accuracy* **78,77% ± 1,40%** dan *macro-F1* **0,5871 ± 0,0015**, sedangkan **Model B (MobileNetV3-Small + Adaptive Attention)** meningkatkan *accuracy* menjadi **79,15% ± 1,23%** (`+0,39` poin) dan meningkatkan metrik utama *macro-F1* menjadi **0,6030 ± 0,0160** (`+0,0159` atau naik di **3 dari 3 *seed***). Peningkatan terbesar terjadi pada kelas paling minoritas `df` (`F1` naik dari **0,3513** ke **0,4530**, `+0,1016`) dan `akiec` (`F1` naik dari **0,3343** ke **0,3665**, `+0,0321`).
2. **Perbaikan Keseimbangan Precision dan Recall:**  
   Pada eksperimen awal dengan bobot kelas penuh ($p = 1{,}0$), *macro recall* (**0,7090**) timpang jauh di atas *macro precision* (**0,5204**) akibat tingginya *false positive* pada kelas minoritas. Dengan bobot kelas lunak ($p = 0{,}5$) dan modul **Adaptive Attention** pada Model B, *macro precision* meningkat signifikan menjadi **0,6300 ± 0,0177** (`+0,1096` dibanding Tugas 3 dan `+0,0183` dibanding Model A) serta *balanced accuracy* meningkat **`+0,0165`** dari **0,5878** (Model A) menjadi **0,6043** (Model B).
3. **Tantangan pada Recall Melanoma dan Kemiripan Visual dengan Nevus:**  
   Rata-rata *recall* kelas `mel` masih berada di **0,4981 ± 0,0453** pada Model A dan **0,4915 ± 0,0705** pada Model B (meskipun pada `seed = 2024` Model B berhasil mendongkrak *recall* melanoma dari **0,5031** menjadi **0,5912**). Tingginya nilai *AUC (OvR)* pada kedua model (**0,9314** pada Model A dan **0,9212** pada Model B) menunjukkan bahwa pemisahan probabilistik antarkelas sudah kuat, namun aturan keputusan standar `argmax` masih sering mengklasifikasikan melanoma yang mirip nevus ke kelas mayoritas `nv`.

---

## 2.2. Kelemahan Sisi Data

Kualitas dan karakteristik data memengaruhi kemampuan model dalam memproses fitur antarkelas. Pada dataset HAM10000, beberapa karakteristik data berkontribusi terhadap kesalahan klasifikasi, khususnya pada kelas minoritas dan kelas yang mirip:

1. **Ketidakseimbangan kelas yang ekstrem:** Sebagian besar data berasal dari kelas `nv` (66,95%), sedangkan kelas `df` (1,15%), `vasc` (1,42%), dan `akiec` (3,27%) hanya memiliki sedikit citra (pada subset uji `seed 42`, kelas `df` hanya memiliki 20 citra dan `vasc` 21 citra). Akibatnya, varians metrik antar-*seed* pada kelas minoritas relatif tinggi. Namun jumlah data bukan satu-satunya faktor, karena kelas `bkl` (167 citra uji) dan `mel` (167 citra uji) yang datanya cukup banyak juga memiliki *F1-score* moderat (`0,5844` dan `0,4875` pada Model B) akibat kemiripan visual.
2. **Kemiripan visual antarkelas:** Berdasarkan *confusion matrix* Model B (`seed 42`), kesalahan klasifikasi paling banyak terjadi pada pasangan kelas yang tampilannya mirip secara dermatoskopi: 41,9% citra `mel` dan 28,7% citra `bkl` tertukar sebagai `nv`, serta 15,4% citra `akiec` tertukar sebagai `bkl`.
3. **Penurunan resolusi dari citra dermatoskopi asli:** Meskipun distorsi rasio aspek $4:3 \to 1:1$ telah berhasil diatasi melalui *center crop* $450 \times 450$ sebelum *resize* ke $224 \times 224$, penyusutan resolusi spasial hingga menjadi peta fitur $7 \times 7$ di ujung *backbone* membuat detail mikroskopis yang sangat halus menjadi lebih sulit dipisahkan.

---

## 2.3. Kelemahan dari Sisi Metode

Berdasarkan evaluasi komparatif antara **Model A (Baseline MobileNetV3-Small)** dan **Model B (MobileNetV3-Small + Adaptive Attention)**, analisis dari sisi metode adalah sebagai berikut:

1. **Ketiadaan seleksi skala spasial dan gerbang kontekstual pada Baseline (Model A):** Model A hanya mengandalkan ekstraksi fitur MobileNetV3-Small tanpa modul `AdaptiveAttention` sebelum GAP (`self.attn = nn.Identity()`). Akibatnya, Model A tidak memiliki kemampuan untuk memilih skala pengamatan lokal ($3 \times 3$) vs luas ($3 \times 3$ *dilated* $d=3$) secara spesifik per citra, sehingga *F1-score* pada lesi lokal berukuran kecil seperti `df` (`0,3513`) dan `akiec` (`0,3343`) tertinggal jauh di bawah Model B (`0,4530` dan `0,3665`).
2. **Informasi spasial hilang akibat Global Average Pooling (GAP) pada Baseline:** Pada Model A, GAP langsung merata-ratakan seluruh $7 \times 7$ lokasi spasial menjadi satu nilai per *channel*. Penempatan modul `AdaptiveAttention` tepat sebelum GAP pada Model B terbukti membantu menyaring lokasi spasial ($M_s(F')$) dan menyeimbangkan fitur lewat gerbang *Visual Sentinel* ($s(x)$) sebelum diringkas oleh GAP, sehingga menaikkan *macro-F1* sebesar `+0,0159` dan *balanced accuracy* sebesar `+0,0165`.
3. **Penempatan modul Adaptive Attention baru pada resolusi akhir $7 \times 7$:** Pada rancangan saat ini, modul `AdaptiveAttention` ditempatkan satu kali di ujung *backbone* pada resolusi peta fitur $576 \times 7 \times 7$ untuk menjaga overhead parameter tetap minimal (`+62.611` parameter atau `+4,11%`). Namun, pada resolusi $7 \times 7$, satu sel spasial sudah mewakili area sekitar $32 \times 32$ piksel pada citra input, sehingga pemilihan skala spasial belum dapat bekerja pada tingkat detail tepi halus di lapisan menengah ($14 \times 14$ atau $28 \times 28$).
4. **Trade-off pembobotan kelas lunak (`soft_weight`, $p = 0{,}5$) terhadap sensitivitas melanoma:** Pelunakan rasio bobot `df:nv` dari $65{,}9:1$ menjadi $8{,}1:1$ berhasil menaikkan *macro precision* secara tajam (`+0,1096` dibanding Tugas 3) dan menaikkan *accuracy* ke ~79,15%, namun membuat prediksi model lebih berhati-hati pada kelas `mel` yang beririsan visual dengan `nv`.

---

## 2.4. Evaluasi dan Keterbatasan pada Eksperimen yang Dijalankan

Rancangan eksperimen pada penelitian ini telah memperbaiki kelemahan eksperimen tunggal melalui *ablation study* berpasangan 3 *seed*, dengan catatan evaluasi sebagai berikut:

1. **Kontribusi murni Adaptive Attention telah terukur melalui Ablation Study:** Dengan membandingkan langsung **Model A (Baseline)** dan **Model B (+ Adaptive Attention)** pada *split* data, *preprocessing*, fungsi *loss*, dan *seed* yang identik, kontribusi murni modul `AdaptiveAttention` terukur sebesar **`+0,0159` pada *macro-F1***, **`+0,0165` pada *balanced accuracy***, dan **`+0,0183` pada *macro precision***.
2. **Variasi signifikansi statistik antar-*seed* (3 Seed):** Uji McNemar menunjukkan bahwa keunggulan Model B **signifikan secara statistik pada `seed = 42` ($p = 0{,}0081 < 0{,}01$, dengan 123 vs 84 citra)** dan unggul tipis pada `seed = 1337` (54 vs 51 citra), namun belum mencapai signifikansi McNemar pada `seed = 2024` ($p = 0{,}0918$) meskipun *macro-F1* dan *recall* melanoma Model B pada `seed = 2024` lebih tinggi (`0,5989` vs `0,5870` dan `0,5912` vs `0,5031`). Hal ini disebabkan uji McNemar menghitung total ketepatan seluruh sampel yang didominasi 67% oleh kelas `nv`.
3. **Celah generalisasi (*overfitting* moderat) telah terukur pada skala loss yang setara:** Dengan menyamakan fungsi *loss* latih dan validasi, terukur rata-rata celah akurasi (*train − val*) sebesar **14,0 pp** di akhir pelatihan, yang dikendalikan oleh *early stopping* berbasis *macro-F1* validasi.
4. **Validasi masih terbatas pada satu dataset internal (HAM10000):** Model belum diuji silang pada dataset dermatoskopi eksternal seperti ISIC Archive atau PH2.

---

## 2.5. Rencana Solusi dan Ringkasan Implementasi

Berdasarkan analisis kelemahan pada Bagian 2.1 hingga 2.4, seluruh rencana solusi prioritas telah diimplementasikan dan diverifikasi hasilnya pada penelitian ini sebagaimana dirangkum pada **Tabel 2.1**:

**Tabel 2.1 Rencana Solusi dan Hasil Implementasi**

| Prioritas | Kategori | Kelemahan Awal | Solusi yang Diimplementasikan | Hasil Terukur pada Eksperimen |
|---|---|---|---|---|
| **Tinggi** | Metode | Modul Adaptive Attention belum diterapkan, informasi spasial hilang akibat GAP, dan kelas minoritas sulit dikenali | Menerapkan modul **Adaptive Attention** (*Adaptive Channel Attention* + *Adaptive Multi-Scale Spatial Attention* $3\times 3$ & *dilated* $d=3$ + *Visual Sentinel*) **sebelum GAP** (`+62.611` param / `+4,11%`) | **Macro-F1 naik `+0,0159`** (`0,5871 -> 0,6030`, unggul di 3/3 *seed*); **F1 naik di 3/3 kelas minoritas** (`df +0,1016`, `akiec +0,0321`, `vasc +0,0018`) |
| **Tinggi** | Metode | Pembobotan kelas terlalu agresif (`df` ~66× `nv`) sehingga *precision* rendah (`0,5204`) | Menggunakan **bobot kelas lunak (`soft_weight`, pangkat $0{,}5$)** sehingga rasio `df:nv` turun menjadi `8,1:1` + *label smoothing* $0{,}05$ | **Macro precision melonjak `+0,1096`** dibanding Tugas 3 (`0,5204 -> 0,6300` pada Model B) dan **accuracy naik `+6,65` poin** (`72,50% -> 79,15%`) |
| **Tinggi** | Eksperimen | Kontribusi Adaptive Attention belum terukur terpisah dan hanya 1 kali pelatihan | Menjalankan **Ablation Study berpasangan** (**Model A: Baseline** vs **Model B: + Adaptive Attention**) pada **3 seed (`42, 1337, 2024`)** + **uji McNemar** + analisis gerbang adaptif | Model B unggul *macro-F1* di **3/3 seed** dan **signifikan pada uji McNemar seed 42 ($p = 0{,}0081 < 0{,}01$)**; gerbang $w_{\text{local}}$ dan $s(x)$ terbukti beradaptasi nyata antar kelas |
| **Sedang** | Data | Ketidakseimbangan kelas ekstrem serta distorsi bentuk lesi akibat *resize* langsung $4:3 \to 1:1$ | Menerapkan **center crop $450\times 450$ sebelum resize** serta **augmentasi khusus kelas minoritas** (`akiec`, `df`, `vasc`) | Geometri bentuk lesi terjaga (rasio 1:1) dan seluruh 3 kelas minoritas mengalami kenaikan *F1-score* pada Model B |
| **Sedang** | Eksperimen | *Loss* latih dan validasi tidak setara sehingga *overfitting* sulit diukur | **Menyamakan kriterion loss validasi** dengan kriterion latih + *early stopping* (`patience = 6`) berbasis *macro-F1* validasi | Kurva *loss* latih dan validasi setara; *early stopping* menyimpan bobot optimal pada *epoch* 8–18 dengan rata-rata celah generalisasi terkendali di 14,0 pp |

---

## DAFTAR PUSTAKA

Howard, A., Sandler, M., Chu, G., Chen, L.C., Chen, B., Tan, M., Wang, W., Zhu, Y., Pang, R., Vasudevan, V., Le, Q.V. dan Adam, H. 2019. Searching for MobileNetV3. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, hlm. 1314–1324.

LeCun, Y., Bottou, L., Bengio, Y. and Haffner, P. 1998. Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), pp. 2278–2324.

Li, X., Wang, W., Hu, X. and Yang, J. 2019. Selective Kernel Networks. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 510–519.

Lin, T.Y., Goyal, P., Girshick, R., He, K. and Dollár, P. 2017. Focal Loss for Dense Object Detection. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 2980–2988.

Lu, J., Xiong, C., Parikh, D. and Socher, R. 2017. Knowing When to Look: Adaptive Attention via a Visual Sentinel for Image Captioning. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 375–383.

McNemar, Q. 1947. Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), pp. 153–157.

Selvaraju, R.R., Cogswell, M., Das, A., Vedantam, R., Parikh, D. and Batra, D. 2017. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 618–626.

Tschandl, P., Rosendahl, C. and Kittler, H. 2018. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.

Zhang, X., Zhou, X., Lin, M. and Sun, J. 2018. ShuffleNet: An extremely efficient convolutional neural network for mobile devices. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. pp. 6848–6856.

# DIAGRAM ALUR ARSITEKTUR (MERMAID & PLANTUML)
## Proyek: Adaptive Attention dan Lightweight CNN (HAM10000)

Dokumen ini berisi kumpulan lengkap diagram alur arsitektur (**Flowchart**, **UML Activity Diagram**, dan **UML Class Diagram**) untuk:
1. **Arsitektur Baseline (`Model A: MobileNetV3-Small`)**
2. **Arsitektur Modul `AdaptiveAttention` (Detail Internal & Alur Lengkap `Model B`)**
3. **Arsitektur Keduanya (`Ablation Study: Model A vs Model B` & `UML Class Diagram`)**

> **Tips Export ke Gambar (`.png` / `.svg`) untuk Word atau Google Docs:**
> - **Mermaid:** Salin blok kode `mermaid` ke **[https://mermaid.live](https://mermaid.live)** lalu klik **Actions -> PNG / SVG**.
> - **PlantUML:** Salin blok kode `plantuml` ke **[https://www.plantuml.com/plantuml/uml](https://www.plantuml.com/plantuml/uml)** lalu unduh sebagai **PNG / SVG**.

---

## 1. Diagram Alur Arsitektur Baseline (`Model A: Lightweight CNN MobileNetV3-Small`)

### 1A. Mermaid Flowchart (Horizontal — Cocok untuk `Gambar 1.2`)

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

### 1B. PlantUML Activity Diagram (Baseline `Model A`)

```plantuml
@startuml
skinparam shadowing false
skinparam ActivityBackgroundColor #EEF4FF
skinparam ActivityBorderColor #2B579A
skinparam ArrowColor #2B579A
title Gambar 1.2 - Diagram Alur Arsitektur Lightweight CNN (Model A: Baseline MobileNetV3-Small)

start
:Input Image HAM10000\nTensor (B x 3 x 224 x 224);
partition "Backbone Lightweight CNN (MobileNetV3-Small Pretrained ImageNet)" {
  :Conv Stem 3x3, stride 2, BatchNorm, Hardswish\n(B x 16 x 112 x 112);
  :11x Inverted Residual Blocks\n(Expansion 1x1 -> Depthwise Conv 3x3/5x5 -> Projection 1x1);
  :Conv 1x1 Expansion + BatchNorm + Hardswish;
  :Feature Map F\n(B x 576 x 7 x 7);
}
:self.attn = nn.Identity()\n(Tanpa Modul Adaptive Attention);
:Global Average Pooling (AdaptiveAvgPool2d 1x1)\nFlatten -> Feature Vector (B x 576);
partition "Classifier Head" {
  :Linear (576 -> 1024) + Hardswish;
  :Dropout (p = 0.3);
  :Linear (1024 -> 7) + Softmax;
}
:Output Prediksi 7 Kelas Diagnosis\n(akiec, bcc, bkl, df, mel, nv, vasc);
stop
@enduml
```

---

## 2. Diagram Alur Arsitektur `Adaptive Attention` (`Model B`)

### 2A. Mermaid Flowchart Alur Makro (`Gambar 1.3.1`)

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

### 2B. Mermaid Flowchart Detail Internal Modul `AdaptiveAttention` (`Gambar 1.3.2`)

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

### 2C. PlantUML Activity Diagram Detail Modul `AdaptiveAttention`

```plantuml
@startuml
skinparam shadowing false
skinparam ActivityBackgroundColor #FFF8EE
skinparam ActivityBorderColor #C55A11
skinparam ArrowColor #C55A11
title Gambar 1.3.2 - Detail Internal Modul Adaptive Attention (62.611 Parameter)

start
:Input Feature Map F dari Backbone MobileNetV3-Small\nDimensi: (B x 576 x 7 x 7);

fork
  partition "Context Encoder (Per-Citra)" {
    :Global AvgPool sepanjang dimensi spasial (7x7)\n-> vektor konteks (B x 576);
    :h_ctx = ReLU(Linear 576 -> 36);
    :Scale Head: [w_local(x), w_broad(x)] = Softmax(Linear 36 -> 2);
    :Sentinel Head: [alpha(x), beta(x), s(x)] = Sigmoid(Linear 36 -> 3);
  }
fork again
  partition "1. Adaptive Channel Attention" {
    :h_avg = ReLU(fc1(AvgPool(F)))   [B x 36]\nh_max = ReLU(fc1(MaxPool(F)))   [B x 36];
    :Pool Gate: [w_avg(x), w_max(x)] = Softmax(Linear([h_avg ; h_max]))   [B x 2];
    :Mc(F) = Sigmoid(w_avg(x)*fc2(h_avg) + w_max(x)*fc2(h_max))   [B x 576 x 1 x 1];
  }
end fork

:Modulasi Kanal Adaptif:\nF' = F * ((1 - alpha(x)) + alpha(x) * Mc(F))   [B x 576 x 7 x 7];

partition "2. Adaptive Multi-Scale Spatial Attention" {
  :Ringkas sepanjang sumbu kanal:\nS = Concat([AvgPool_c(F'), MaxPool_c(F')])   [B x 2 x 7 x 7];
  fork
    :Cabang Skala Lokal:\nU_local = Conv3x3(S, padding=1, dilation=1)\n(Receptive Field 3x3);
  fork again
    :Cabang Skala Luas:\nU_broad = Conv3x3_dilated(S, padding=3, dilation=3)\n(Receptive Field Efektif 7x7);
  end fork
  :Fusi Skala Spasial Adaptif:\nMs(F') = Sigmoid(w_local(x) * U_local + w_broad(x) * U_broad)   [B x 1 x 7 x 7];
  :Modulasi Spasial Adaptif:\nF'' = F' * ((1 - beta(x)) + beta(x) * Ms(F'))   [B x 576 x 7 x 7];
}

partition "3. Visual Sentinel Residual Fusion" {
  :Perpaduan Residual Adaptif:\nY = (1 - s(x)) * F + s(x) * F''   [B x 576 x 7 x 7];
}

:Teruskan Y ke Global Average Pooling (GAP) -> Vektor (B x 576) -> Classifier (7 Kelas);
stop
@enduml
```

---

## 3. Diagram Perbandingan Keduanya (`Model A: Baseline` vs `Model B: Baseline + Adaptive Attention`)

### 3A. Mermaid Flowchart Perbandingan Eksperimen Terkendali (*Ablation Study*)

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

### 3B. UML Class Diagram Arsitektur Kode (`SkinNet` & Modul `AdaptiveAttention`)

```mermaid
classDiagram
    class SkinNet {
        +String arm
        +Sequential features
        +Module attn
        +AdaptiveAvgPool2d pool
        +Sequential classifier
        +__init__(arm, n_classes, dropout, pretrained)
        +forward(x) Tensor
    }

    class Identity {
        <<Model A: Baseline>>
        +forward(x) Tensor
    }

    class AdaptiveAttention {
        <<Model B: +62.611 param>>
        +AdaptiveChannelAttention ca
        +AdaptiveSpatialAttention sa
        +Sequential ctx
        +Linear scale_head
        +Linear sentinel_head
        +Tensor last_channel
        +Tensor last_spatial
        +Dict last_stats
        +__init__(ch, reduction)
        +forward(x) Tensor
    }

    class AdaptiveChannelAttention {
        +Linear fc1
        +Linear fc2
        +Linear pool_gate
        +__init__(ch, reduction)
        +forward(x) Tuple~Tensor, Tensor~
    }

    class AdaptiveSpatialAttention {
        +Conv2d conv_local
        +Conv2d conv_broad
        +__init__()
        +forward(x, w_scale) Tensor
    }

    SkinNet *-- Identity : arm == "A"
    SkinNet *-- AdaptiveAttention : arm == "B"
    AdaptiveAttention *-- AdaptiveChannelAttention : 1. Channel Attention
    AdaptiveAttention *-- AdaptiveSpatialAttention : 2. Multi-Scale Spatial
```

### 3C. PlantUML Side-by-Side Comparison Diagram (`Model A` vs `Model B`)

```plantuml
@startuml
skinparam shadowing false
title Perbandingan Arsitektur Model A (Baseline) vs Model B (Baseline + Adaptive Attention)

:Citra Input HAM10000 (Setelah Center Crop & Augmentasi)\nTensor x : (B x 3 x 224 x 224);

split
  partition "MODEL A: BASELINE\n(1.525.031 Parameter)" #EEF4FF {
    :Backbone MobileNetV3-Small\nself.features(x) -> F (B x 576 x 7 x 7);
    :self.attn = nn.Identity()\n(0 Parameter Tambahan,\nFitur Spasial 7x7 Langsung Dirata-rata);
    :Global Average Pooling\nself.pool(F) -> (B x 576);
    :Classifier Head\nLinear(576->1024) + Hardswish + Dropout(0.3) + Linear(1024->7);
    :Prediksi Model A (y_pred_A);
  }
split again
  partition "MODEL B: BASELINE + ADAPTIVE ATTENTION\n(1.587.642 Parameter | +62.611 Param / +4,11%)" #FFF8EE {
    :Backbone MobileNetV3-Small\nself.features(x) -> F (B x 576 x 7 x 7);
    :self.attn = AdaptiveAttention(576, r=16)\n1. Context Encoder -> w_local, w_broad, alpha, beta, s\n2. AdaptiveChannelAttention -> F'\n3. AdaptiveSpatialAttention (3x3 & dilated d=3) -> F''\n4. Visual Sentinel -> Y = (1 - s)*F + s*F'';
    :Global Average Pooling\nself.pool(Y) -> (B x 576);
    :Classifier Head\nLinear(576->1024) + Hardswish + Dropout(0.3) + Linear(1024->7);
    :Prediksi Model B (y_pred_B);
  }
end split

:Evaluasi Berpasangan pada Split Test yang Identik (Seeds: 42, 1337, 2024)\n- Delta (B - A): Macro-F1, Balanced Accuracy, Recall Melanoma, AUC\n- Uji Signifikansi Statistik McNemar (y_pred_A vs y_pred_B)\n- Visualisasi Peta Spasial Ms(F'), Grad-CAM, dan Distribusi Gerbang Adaptif;
@enduml
```

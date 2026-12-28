# LEAF_IQ — Coastal Crop Disease Detection

An offline laptop decision-support demo where a farmer or student selects a crop, uploads a leaf photo, and receives a likely disease prediction, a confidence score, and **fixed, source-cited prevention steps** (ICAR / State Agricultural University guidance — no generated text).

> **Disclaimer:** This app is a support tool and does not replace an agriculture officer. Always confirm diagnoses and chemical treatments with your local Krishi Vigyan Kendra (KVK) or state agriculture officer.

---

## Scope & Trained Models

All three in-scope crops were trained using **MobileNetV3-Large** transfer learning (two-stage fine-tuning + class weights + train-only augmentation + early stopping) on strictly deduplicated, near-duplicate-grouped **70 / 15 / 15** splits, and exported to **ONNX** (~16.8 MB each) for fast offline CPU inference.

| Crop | Status | Classes | Clean Images (Train / Val / Test) | Overall Test Acc | Macro P / R / F1 | Tuned Threshold | ONNX CPU Latency |
|---|---|---|---:|---:|---:|---:|---:|
| **Paddy (Rice)** | Ready | Healthy, Blast, Bacterial Leaf Blight, Brown Spot | 4,657 (3,257 / 700 / 700) | **95.29%** | 93.29% / 94.58% / 93.88% | `0.70` | **3.55 ms** |
| **Banana** | Ready | Healthy, Sigatoka Leaf Spot, Panama Disease | 1,051 (734 / 159 / 158) | **95.57%** | 77.45% / 81.05% / 79.15% | `0.60` | **4.54 ms** |
| **Brinjal (Eggplant)** | Ready | Healthy, Bacterial Blight, Mosaic Virus | 2,183 (1,527 / 328 / 328) | **96.65%** | 96.82% / 97.21% / 96.96% | `0.70` | **3.13 ms** |
| **Coconut** | Ready *(disease-only)* | Bud Root Dropping, Bud Rot, Gray Leaf Spot, Leaf Rot, Stem Bleeding *(Healthy pending)* | 4,880 (3,413 / 734 / 733) | **99.86%** | 99.90% / 99.93% / 99.92% | `0.70` | **3.50 ms** |
| **Black Pepper** | Ready | Healthy, Little Leaf, Slow Wilt | 372 (259 / 57 / 56) | **98.21%** | 97.92% / 98.15% / 97.97% | `0.70` | **4.07 ms** |
| **Arecanut** | Ready | 9 classes (4 healthy parts + Bud Borer, Mahali Koleroga, Stem Bleeding, Stem Cracking, Yellow Leaf Disease) | 822 (572 / 126 / 124) | **100.00%** | 100.00% / 100.00% / 100.00% | `0.70` | **4.62 ms** |

### Per-Class Held-Out Test Metrics

*The PRD's ≥85% per-class recall is a target, not a guaranteed result.*

#### Paddy (`Paddy Doctor`, n=700)
| Class | Precision | Recall | F1 | Support | ≥85% Recall |
|---|---:|---:|---:|---:|:---:|
| Bacterial Leaf Blight | 85.33% | 94.12% | 89.51% | 68 | PASS |
| Blast | 96.69% | 95.90% | 96.30% | 244 | PASS |
| Brown Spot | 93.13% | 91.04% | 92.08% | 134 | PASS |
| Healthy | 98.02% | 97.24% | 97.63% | 254 | PASS |

At threshold `0.70`: **86.9% coverage**, **98.68% selective accuracy**.

#### Banana (`InriaXagriscienceFM/banana_and_banana_leaf_for_class_classification`, n=158)
| Class | Precision | Recall | F1 | Support | ≥85% Recall |
|---|---:|---:|---:|---:|:---:|
| Healthy | 100.00% | 98.52% | 99.25% | 135 | PASS |
| Panama Disease (Fusarium Wilt) | 50.00% | 57.14% | 53.33% | 7 | **BELOW** |
| Sigatoka Leaf Spot | 82.35% | 87.50% | 84.85% | 16 | PASS |

At tuned threshold `0.60`: **86.7% coverage**, **97.08% selective accuracy**. All 3 missed Panama cases were predicted as Sigatoka (0 diseased leaves predicted as Healthy). Only 31 unique clean Panama training images remained after deduplication — adding more verified Panama wilt field photos is the top priority to raise recall above 85%.

#### Brinjal (`SLIF-Brinjal`, Healthy + top 2 diseases after counting all 8 classes, n=328)
| Class | Precision | Recall | F1 | Support | ≥85% Recall |
|---|---:|---:|---:|---:|:---:|
| Bacterial Blight | 91.96% | 98.10% | 94.93% | 105 | PASS |
| Healthy | 100.00% | 100.00% | 100.00% | 84 | PASS |
| Mosaic Virus | 98.48% | 93.53% | 95.94% | 139 | PASS |

At threshold `0.70`: **94.2% coverage**, **98.38% selective accuracy**.

#### Coconut (`Coconut Tree Disease Dataset` / Mendeley `10.17632/gh56wbsnj5.1`, n=733 — *5 disease classes only, Healthy pending*)
| Class | Precision | Recall | F1 | Support | ≥85% Recall |
|---|---:|---:|---:|---:|:---:|
| Bud Root Dropping | 100.00% | 100.00% | 100.00% | 54 | PASS |
| Bud Rot | 100.00% | 100.00% | 100.00% | 64 | PASS |
| Gray Leaf Spot | 100.00% | 99.65% | 99.82% | 286 | PASS |
| Leaf Rot | 99.52% | 100.00% | 99.76% | 208 | PASS |
| Stem Bleeding | 100.00% | 100.00% | 100.00% | 121 | PASS |

At threshold `0.70`: **98.1% coverage**, **100.00% selective accuracy**. *(Removed 858 duplicates + 30 cross-class hash collisions during cleaning. Add verified healthy coconut images to train a 6th `healthy` class.)*

#### Black Pepper (`PepperMate` / Zenodo `10.5281/zenodo.14835154`, Healthy + top 2 diseases after counting all 9 classes, n=56)
| Class | Precision | Recall | F1 | Support | ≥85% Recall |
|---|---:|---:|---:|---:|:---:|
| Healthy | 93.75% | 100.00% | 96.77% | 15 | PASS |
| Little Leaf | 100.00% | 94.44% | 97.14% | 18 | PASS |
| Slow Wilt (Slow Decline) | 100.00% | 100.00% | 100.00% | 23 | PASS |

At threshold `0.70`: **98.2% coverage**, **100.00% selective accuracy**. *(Note: `PepperMate` images are segmented leaves on pure black backgrounds, so `--exact-dup-dist 0 --near-dup-dist 2` was used to avoid over-merging distinct leaves; validate on unsegmented field photos before relying on it in the field.)*

#### Arecanut (`tejpaviraj/arecanut` 9-class Karnataka dataset mirror, n=124)
| Class | Precision | Recall | F1 | Support | >=85% Recall |
|---|---:|---:|---:|---:|:---:|
| Bud Borer / Bud Rot Damage | 100.00% | 100.00% | 100.00% | 15 | PASS |
| Healthy Foot (Root Base) | 100.00% | 100.00% | 100.00% | 7 | PASS |
| Healthy Leaf | 100.00% | 100.00% | 100.00% | 15 | PASS |
| Healthy Nut | 100.00% | 100.00% | 100.00% | 14 | PASS |
| Healthy Trunk | 100.00% | 100.00% | 100.00% | 14 | PASS |
| Mahali Koleroga (Fruit Rot) | 100.00% | 100.00% | 100.00% | 15 | PASS |
| Stem Bleeding | 100.00% | 100.00% | 100.00% | 15 | PASS |
| Stem Cracking (Sun-Scorch) | 100.00% | 100.00% | 100.00% | 14 | PASS |
| Yellow Leaf Disease (YLD) | 100.00% | 100.00% | 100.00% | 15 | PASS |

At threshold `0.70`: **99.2% coverage**, **100.00% selective accuracy**. *(Removed 261 exact/near duplicates before splitting. Classes cover distinct plant parts — leaf, nut, trunk, foot, bud — and rotated/cropped variants may still exist in public mirrors, so validate on fresh local field photos before field deployment.)*

> **Data Cleaning Highlight:** On SLIF-Brinjal, perceptual-hash deduplication removed **3,585 exact/near duplicates** from 5,768 raw images across the 3 selected classes (leaving 2,183 unique images across 1,845 near-duplicate groups). On Banana, it removed **3 blurry images, 167 duplicates, and 8 cross-class hash collisions**. On Paddy Doctor, it removed **289 duplicates**.

---

## Project Structure

```text
LEAF_IQ/
├── backend/
│   ├── api.py                     # Offline FastAPI + built React SPA server (primary)
│   └── gradio_app.py              # Standalone Gradio fallback UI
├── frontend/                      # React + TypeScript + Tailwind + shadcn (PrismaHero)
│   ├── components.json
│   └── src/components/
│       ├── ui/prisma-hero.tsx     # Animated PrismaHero entry page
│       ├── Dashboard.tsx          # Dark obsidian-bone diagnostic console
│       └── MetricsView.tsx        # Held-out test tables & confusion matrix gallery
├── ml/
│   ├── data_pipeline.py           # Download, class count, blur/dedup filter, group 70/15/15 split
│   ├── train.py                   # Two-stage transfer learning + class weights + AMP + ONNX export
│   ├── evaluate.py                # Per-class P/R/F1, confusion matrix, val threshold tuning
│   ├── inference.py               # Offline ONNX/PyTorch predictor + Grad-CAM attention
│   └── train_colab.ipynb          # Optional Google Colab reproduction notebook
├── configs/
│   ├── crops.yaml                 # Single source of truth for crop definitions & defaults
│   └── prevention.json            # Fixed, source-cited ICAR/CPCRI/IISR/TNAU prevention guidance
├── models/<crop>/                 # best_model.pt, model.onnx (~16.8 MB), metadata.json
├── reports/
│   ├── metrics/                   # *_dataset_report.json, *_metrics.json
│   └── plots/                     # *_confusion_matrix.png, *_training_curves.png
├── assets/demo_samples/<crop>/    # Verified held-out test images for demo uploads
├── docs/
│   ├── report_front_matter/       # Title, Certificate & Declaration LaTeX template + zip
│   └── report_chapters/           # 5th-sem Mini Project chapters LaTeX draft + ref.bib + zip
└── tests/
    └── smoke_test.py              # End-to-end offline verification
```

---

## Running Offline (Laptop Demo)

Using the isolated virtual environment created on `D:\leaf_iq_venv` (chosen because `C:` has limited free space):

```powershell
# Primary UI: Animated PrismaHero + React Dashboard + FastAPI + Grad-CAM
D:\leaf_iq_venv\Scripts\python.exe -m backend.api
# Open http://127.0.0.1:8000

# Optional: Standalone Gradio fallback UI
D:\leaf_iq_venv\Scripts\python.exe -m backend.gradio_app
# Open http://127.0.0.1:7860

# Optional: Rebuild React frontend after edits
npm run build --prefix frontend
```

## Re-running the ML Pipeline

```powershell
# 1. Download, clean, deduplicate & group-split all ready crops in crops.yaml
D:\leaf_iq_venv\Scripts\python.exe -m ml.data_pipeline --data-root D:\leaf_iq_data

# 2. Train all ready crops on GPU (or Colab via ml/train_colab.ipynb)
D:\leaf_iq_venv\Scripts\python.exe -u -m ml.train --data-root D:\leaf_iq_data

# 3. Evaluate all trained models, tune thresholds & generate confusion matrices
D:\leaf_iq_venv\Scripts\python.exe -u -m ml.evaluate --data-root D:\leaf_iq_data

# 4. Run end-to-end offline smoke test
D:\leaf_iq_venv\Scripts\python.exe -m tests.smoke_test
```

---

## Known Risks & Next Steps (PRD Step 8)
- **Public-to-local domain gap:** All metrics above come from public datasets (`Paddy Doctor`, `InriaXagriscienceFM` Banana mirror, `SLIF-Brinjal`). Accuracy may drop on local coastal field photos until validated on local expert-labeled samples.
- **Confidence threshold limits:** Thresholding catches many uncertain images (`"Not sure, consult an expert"`), but will not catch every unrelated or out-of-distribution image.
- **Banana Panama Wilt data:** Collect more verified Panama disease leaf photos (or inspect Mendeley `10.17632/cm8zf62kzh.2`) to bring recall above 85%.
- **Coming soon:** Add verified healthy + field images for Coconut and Black Pepper.

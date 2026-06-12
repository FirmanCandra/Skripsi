# Skripsi BreakHis — MobileNetV3 vs EfficientNetV2B0

Judul:

**Analisis Perbandingan MobileNetV3 dan EfficientNetV2B0 Berbasis Transfer Learning dengan Patient-Level Split untuk Klasifikasi Citra Histopatologi Kanker Payudara**

Project ini disiapkan agar kode bisa diedit di **VS Code**, lalu training dan evaluasi dijalankan di **Kaggle Notebook** menggunakan GPU.

---

## 1. Tujuan Project

Project ini membandingkan dua arsitektur CNN berbasis transfer learning:

1. MobileNetV3Small
2. EfficientNetV2B0

Keduanya digunakan untuk klasifikasi citra histopatologi kanker payudara menjadi dua kelas:

- benign
- malignant

Pembagian data menggunakan **patient-level split** agar citra dari pasien yang sama tidak bercampur antara train, validation, dan test.

---

## 2. Struktur Folder

```text
skripsi-breakhis/
├── notebooks/
│   └── 01_train_kaggle.ipynb
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   └── utils.py
├── results/
│   ├── figures/
│   ├── reports/
│   └── saved_models/
├── requirements.txt
└── README.md
```

---

## 3. Cara Menjalankan di VS Code untuk Testing Cepat

Install dependency:

```bash
pip install -r requirements.txt
```

Ubah path dataset lokal di `src/config.py`:

```python
LOCAL_DATASET_PATH = r"D:\dataset\breakhis"
```

Testing cepat dengan sample kecil:

```bash
python src/train.py --sample-limit 500 --epochs 2 --batch-size 8
```

Perintah ini hanya untuk memastikan kode tidak error, bukan untuk hasil final skripsi.

---

## 4. Cara Menjalankan di Kaggle

### Opsi paling mudah: Upload project ke GitHub, lalu clone di Kaggle

Di Kaggle Notebook:

```python
!git clone https://github.com/USERNAME/skripsi-breakhis.git
%cd skripsi-breakhis
!pip install -r requirements.txt
```

Tambahkan dataset BreakHis dari panel **Add Data** di Kaggle.

Lalu jalankan:

```python
!python src/train.py --epochs 30 --batch-size 16
```

Jika GPU memory error, gunakan batch size 8:

```python
!python src/train.py --epochs 30 --batch-size 8
```

---

## 5. Dataset

Dataset yang digunakan adalah BreakHis.

Program akan mencari label dari struktur folder:

```text
benign
malignant
```

Program juga akan mengambil `patient_id` dari nama file BreakHis, misalnya:

```text
SOB_B_A-14-22549AB-40-001.png
```

Patient ID yang diekstrak:

```text
14-22549AB
```

---

## 6. Output yang Dihasilkan

Setelah training selesai, output akan tersimpan di folder `results/`.

### results/reports/

- `model_comparison.csv`
- `mobilenetv3_classification_report.txt`
- `efficientnetv2b0_classification_report.txt`
- `train_split.csv`
- `val_split.csv`
- `test_split.csv`
- `patient_summary.csv`

### results/figures/

- Grafik accuracy MobileNetV3
- Grafik loss MobileNetV3
- Confusion matrix MobileNetV3
- Grafik accuracy EfficientNetV2B0
- Grafik loss EfficientNetV2B0
- Confusion matrix EfficientNetV2B0

### results/saved_models/

- `mobilenetv3_best.keras`
- `efficientnetv2b0_best.keras`

---

## 7. Metrik Evaluasi

Project ini mengevaluasi:

- accuracy
- precision
- recall
- F1-score
- ROC-AUC
- confusion matrix
- jumlah parameter
- ukuran model
- waktu training
- waktu inference

---

## 8. Catatan Skripsi

Bagian novelty dapat ditulis:

> Penelitian ini membandingkan MobileNetV3 dan EfficientNetV2B0 berbasis transfer learning untuk klasifikasi citra histopatologi kanker payudara dengan menerapkan patient-level split. Patient-level split digunakan untuk mengurangi risiko data leakage akibat citra dari pasien yang sama masuk ke data training dan testing. Selain performa klasifikasi, penelitian ini juga mempertimbangkan efisiensi komputasi seperti jumlah parameter, ukuran model, waktu training, dan waktu inference.

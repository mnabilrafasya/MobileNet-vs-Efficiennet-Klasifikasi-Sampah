# Demo Streamlit — Klasifikasi Citra Sampah (MobileNetV2 vs EfficientNet-B0)

Dasbor 1 halaman untuk demo perbandingan prediksi langsung antara **MobileNetV2** dan **EfficientNet-B0** menggunakan bobot terbaik hasil training notebook `mobilenet-v2-vs-efficiennet-b0_(3).ipynb`.

## Struktur Folder
```text
demo_streamlit_wastevision/
├── app.py
├── requirements.txt
└── checkpoints/
    ├── mobilenet_v2_best.pt      <- unduh dari Output Kaggle
    └── efficientnet_b0_best.pt   <- unduh dari Output Kaggle
```

## Cara Menjalankan di Laptop

1. **Ambil 2 file bobot dari Kaggle:**
   Buka halaman notebook Kaggle kamu -> bagian **Output** -> `WasteVision_TrashBox_Reg/checkpoints/`, lalu unduh:
   - `mobilenet_v2_best.pt` (~9,2 MB)
   - `efficientnet_b0_best.pt` (~16,4 MB)

   Masukkan keduanya ke folder `checkpoints/` (atau taruh langsung sejajar dengan `app.py`).

2. **Install library (cukup sekali):**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan dasbor (bisa 100% offline tanpa internet):**
   ```bash
   streamlit run app.py
   ```

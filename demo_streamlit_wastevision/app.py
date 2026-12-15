from __future__ import annotations
from pathlib import Path
import base64
import html
import io

import numpy as np
from PIL import Image, ImageOps
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

# ---------------- Konfigurasi (identik dengan notebook _(3).ipynb) ----------------
IMAGE_SIZE = 224
CACHE_SHORT_SIDE = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = [
    "cardboard",
    "e-waste",
    "glass",
    "medical",
    "metal",
    "paper",
    "plastic",
]

CLASS_LABELS_ID = {
    "cardboard": "Kardus",
    "e-waste": "Limbah Elektronik",
    "glass": "Kaca",
    "medical": "Limbah Medis",
    "metal": "Logam",
    "paper": "Kertas",
    "plastic": "Plastik",
}

MODEL_SPECS = {
    "mobilenet_v2": {
        "label": "MobileNetV2",
        "color": "#1f77b4",
        "bg_soft": "#f0f7ff",
        "meta": "2,23 M parameter · 9,18 MB · Test Acc 92,53%",
        "filename": "mobilenet_v2_best.pt",
    },
    "efficientnet_b0": {
        "label": "EfficientNet-B0",
        "color": "#d95f02",
        "bg_soft": "#fff6f0",
        "meta": "4,02 M parameter · 16,37 MB · Test Acc 93,47%",
        "filename": "efficientnet_b0_best.pt",
    },
}

BASE_DIR = Path(__file__).resolve().parent


# ---------------- Preprocessing (100% sama dengan notebook) ----------------
def to_rgb(img: Image.Image) -> Image.Image:
    """Konversi ke RGB; jika PNG transparan, tempelkan ke latar putih."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    return img.convert("RGB")


def standardize_image(img: Image.Image) -> Image.Image:
    """Koreksi rotasi EXIF, ubah ke RGB, dan perkecil sisi pendek ke 256 px bila lebih besar."""
    img = to_rgb(ImageOps.exif_transpose(img))
    w, h = img.size
    if min(w, h) > CACHE_SHORT_SIDE:
        s = CACHE_SHORT_SIDE / min(w, h)
        new_size = (max(1, round(w * s)), max(1, round(h * s)))
        img = img.resize(new_size, Image.BICUBIC, reducing_gap=3.0)
    return img


EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(CACHE_SHORT_SIDE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


# ---------------- Arsitektur & Pememuatan Checkpoint ----------------
def build_model(arch: str, num_classes: int = len(CLASS_NAMES)) -> nn.Module:
    """Bangun arsitektur tanpa unduh ulang bobot ImageNet (bobot diisi dari file .pt)."""
    if arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=None)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
    else:
        raise ValueError(f"Arsitektur tidak dikenal: {arch}")
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    return m


def find_checkpoint(arch: str) -> Path | None:
    """Cari file .pt di folder checkpoints/ atau langsung sejajar dengan app.py."""
    fname = MODEL_SPECS[arch]["filename"]
    candidates = [
        BASE_DIR / "checkpoints" / fname,
        BASE_DIR / fname,
        BASE_DIR / "WasteVision_TrashBox_Reg" / "checkpoints" / fname,
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


@st.cache_resource(show_spinner="Memuat model...")
def load_trained_model(arch: str, ckpt_path_str: str, mtime: float):
    """Muat checkpoint terbaik hasil training Kaggle ke perangkat aktif (CPU/CUDA)."""
    del mtime  # dipakai sebagai kunci cache bila file .pt diperbarui
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ck = torch.load(ckpt_path_str, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(ckpt_path_str, map_location="cpu")

    state_dict = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    class_names = (
        list(ck["class_names"])
        if isinstance(ck, dict) and "class_names" in ck
        else CLASS_NAMES
    )

    model = build_model(arch, num_classes=len(class_names))
    model.load_state_dict(state_dict)
    model.to(device).eval()
    return model, class_names, device


@torch.inference_mode()
def predict_single(model: nn.Module, tensor_chw: torch.Tensor, device: torch.device) -> np.ndarray:
    """Kembalikan array probabilitas softmax (7 kelas) untuk satu gambar."""
    x = tensor_chw.unsqueeze(0).to(device)
    logits = model(x).float()
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    return probs


def pil_to_data_uri(img: Image.Image, max_side: int = 420) -> str:
    """Ubah PIL Image ke data URI agar tampil tajam tanpa warning versi Streamlit."""
    preview = img.copy()
    preview.thumbnail((max_side, max_side), Image.BICUBIC)
    buf = io.BytesIO()
    preview.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ---------------- Tampilan Halaman (Clean, 1 Halaman Fokus Demo) ----------------
st.set_page_config(
    page_title="WasteVision — Demo Klasifikasi Sampah",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container {
        max-width: 880px;
        padding-top: 2rem;
        padding-bottom: 2.5rem;
      }
      .wv-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 0.25rem 0;
        letter-spacing: -0.01em;
      }
      .wv-sub {
        font-size: 0.95rem;
        color: #475569;
        margin: 0 0 1.25rem 0;
      }
      .wv-preview-box {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        margin: 0.5rem 0 1.25rem 0;
      }
      .wv-preview-box img {
        max-height: 250px;
        max-width: 100%;
        border-radius: 8px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
      }
      .wv-caption {
        font-size: 0.82rem;
        color: #64748b;
        margin-top: 0.55rem;
      }
      .wv-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.2rem 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        height: 100%;
      }
      .wv-model-name {
        font-size: 1.05rem;
        font-weight: 700;
        margin: 0;
      }
      .wv-model-meta {
        font-size: 0.78rem;
        color: #64748b;
        margin: 0.15rem 0 1rem 0;
      }
      .wv-pred-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 0.2rem;
      }
      .wv-pred-class {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.2;
        margin-bottom: 0.15rem;
      }
      .wv-pred-id {
        font-size: 0.9rem;
        color: #475569;
        font-weight: 500;
        margin-bottom: 1rem;
      }
      .wv-conf-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 0.35rem;
      }
      .wv-conf-title {
        font-size: 0.82rem;
        color: #475569;
        font-weight: 600;
      }
      .wv-conf-val {
        font-size: 1.2rem;
        font-weight: 700;
        color: #0f172a;
      }
      .wv-bar-track {
        width: 100%;
        height: 9px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
      }
      .wv-bar-fill {
        height: 100%;
        border-radius: 999px;
      }
      .wv-summary {
        margin-top: 1rem;
        padding: 0.75rem 1rem;
        border-radius: 10px;
        font-size: 0.9rem;
      }
      .wv-agree {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        color: #166534;
      }
      .wv-diff {
        background: #fffbeb;
        border: 1px solid #fde68a;
        color: #92400e;
      }
      .wv-prob-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-size: 0.84rem;
        margin-bottom: 0.4rem;
      }
      .wv-prob-name {
        width: 82px;
        font-weight: 600;
        color: #334155;
        flex-shrink: 0;
      }
      .wv-prob-track {
        flex: 1;
        height: 7px;
        background: #f1f5f9;
        border-radius: 999px;
        overflow: hidden;
      }
      .wv-prob-pct {
        width: 48px;
        text-align: right;
        color: #475569;
        font-variant-numeric: tabular-nums;
        flex-shrink: 0;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="wv-title">Klasifikasi Citra Sampah: MobileNetV2 vs EfficientNet-B0</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="wv-sub">Demo perbandingan prediksi langsung (7 kelas TrashBox: '
    '<code>cardboard</code>, <code>e-waste</code>, <code>glass</code>, <code>medical</code>, '
    '<code>metal</code>, <code>paper</code>, <code>plastic</code>)</div>',
    unsafe_allow_html=True,
)

# Cek ketersediaan kedua file checkpoint .pt
ckpt_paths = {arch: find_checkpoint(arch) for arch in MODEL_SPECS}
missing = [MODEL_SPECS[a]["filename"] for a, p in ckpt_paths.items() if p is None]

if missing:
    st.warning(
        "**File bobot model (`.pt`) belum ditemukan.**\n\n"
        "Unduh dari tab **Output** notebook Kaggle kamu "
        "(`WasteVision_TrashBox_Reg/checkpoints/`), lalu taruh di folder `checkpoints/` "
        "(atau langsung sejajar dengan `app.py`):\n"
        + "\n".join(f"- `{name}`" for name in missing)
    )
    st.stop()

# Muat kedua model sekali di awal
loaded = {}
for arch, ckpt_path in ckpt_paths.items():
    model, class_names, device = load_trained_model(arch, str(ckpt_path), ckpt_path.stat().st_mtime)
    loaded[arch] = (model, class_names, device)

uploaded = st.file_uploader(
    "Upload gambar sampah untuk diuji",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded is None:
    st.info("Silakan pilih atau tarik satu gambar sampah (`JPG`, `PNG`, atau `WEBP`) ke kotak di atas untuk melihat perbandingan prediksi kedua model.")
    st.stop()

# Baca & proses gambar persis seperti protokol evaluasi notebook
try:
    with Image.open(uploaded) as raw_im:
        orig_w, orig_h = raw_im.size
        clean_im = standardize_image(raw_im)
except Exception as exc:
    st.error(f"Gambar tidak dapat dibaca: {exc}")
    st.stop()

input_tensor = EVAL_TRANSFORM(clean_im)

# Tampilkan pratinjau gambar
uri = pil_to_data_uri(clean_im)
safe_name = html.escape(uploaded.name)
st.markdown(
    f"""
    <div class="wv-preview-box">
      <img src="{uri}" alt="{safe_name}" />
      <div class="wv-caption">{safe_name} ({orig_w}×{orig_h} px) · Diproses ke RGB 224×224 (normalisasi ImageNet)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Jalankan prediksi pada kedua model
results = {}
for arch, (model, class_names, device) in loaded.items():
    probs = predict_single(model, input_tensor, device)
    top_idx = int(probs.argmax())
    pred_cls = class_names[top_idx]
    results[arch] = {
        "pred": pred_cls,
        "pred_id": CLASS_LABELS_ID.get(pred_cls, pred_cls),
        "conf": float(probs[top_idx]) * 100.0,
        "probs": probs,
        "class_names": class_names,
    }

# Tampilkan 2 kartu hasil bersebelahan
col_left, col_right = st.columns(2, gap="medium")

for col, arch in zip((col_left, col_right), ("mobilenet_v2", "efficientnet_b0")):
    spec = MODEL_SPECS[arch]
    res = results[arch]
    bar_w = max(1.0, min(100.0, res["conf"]))
    pred_title = html.escape(res["pred"].upper())
    pred_id = html.escape(res["pred_id"])

    with col:
        st.markdown(
            f"""
            <div class="wv-card" style="border-top: 4px solid {spec['color']};">
              <p class="wv-model-name" style="color: {spec['color']};">{spec['label']}</p>
              <p class="wv-model-meta">{spec['meta']}</p>
              <div class="wv-pred-label">Prediksi Kelas</div>
              <div class="wv-pred-class">{pred_title}</div>
              <div class="wv-pred-id">{pred_id}</div>
              <div class="wv-conf-row">
                <span class="wv-conf-title">Confidence</span>
                <span class="wv-conf-val">{res['conf']:.1f}%</span>
              </div>
              <div class="wv-bar-track">
                <div class="wv-bar-fill" style="width: {bar_w:.1f}%; background: {spec['color']};"></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Baris ringkas kesepakatan kedua model
m_res = results["mobilenet_v2"]
e_res = results["efficientnet_b0"]
if m_res["pred"] == e_res["pred"]:
    diff_pp = abs(e_res["conf"] - m_res["conf"])
    st.markdown(
        f'<div class="wv-summary wv-agree">'
        f'Kedua model sepakat memprediksi <b>{html.escape(e_res["pred"])}</b> '
        f'({html.escape(e_res["pred_id"])}) dengan selisih confidence <b>{diff_pp:.1f}%</b>.'
        f'</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="wv-summary wv-diff">'
        f'Prediksi berbeda — <b>MobileNetV2:</b> {html.escape(m_res["pred"])} ({m_res["conf"]:.1f}%) '
        f'vs <b>EfficientNet-B0:</b> {html.escape(e_res["pred"])} ({e_res["conf"]:.1f}%).'
        f'</div>',
        unsafe_allow_html=True,
    )

# Rincian opsional (tertutup secara default supaya layar utama tetap bersih)
with st.expander("Lihat rincian probabilitas seluruh 7 kelas"):
    d_left, d_right = st.columns(2, gap="medium")
    for col, arch in zip((d_left, d_right), ("mobilenet_v2", "efficientnet_b0")):
        spec = MODEL_SPECS[arch]
        res = results[arch]
        order = np.argsort(res["probs"])[::-1]
        rows_html = []
        for idx in order:
            cname = html.escape(res["class_names"][int(idx)])
            pct = float(res["probs"][int(idx)]) * 100.0
            rows_html.append(
                f'<div class="wv-prob-row">'
                f'<span class="wv-prob-name">{cname}</span>'
                f'<div class="wv-prob-track"><div class="wv-bar-fill" style="width:{max(0.5, pct):.1f}%;background:{spec["color"]};"></div></div>'
                f'<span class="wv-prob-pct">{pct:.1f}%</span>'
                f'</div>'
            )
        with col:
            st.markdown(f"**{spec['label']}**")
            st.markdown("".join(rows_html), unsafe_allow_html=True)

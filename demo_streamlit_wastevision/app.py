from __future__ import annotations
from pathlib import Path
import base64
import html
import io
import time

import numpy as np
from PIL import Image, ImageFile, ImageOps
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms

# Izinkan JPEG yang sedikit terpotong (umum dari unduhan browser/WhatsApp) tetap terbaca
ImageFile.LOAD_TRUNCATED_IMAGES = True
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC

# ---------------- Konfigurasi (identik dengan notebook _(3).ipynb) ----------------
IMAGE_SIZE = 224
CACHE_SHORT_SIDE = 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
WARMUP_PASSES = 3
LATENCY_REPS = 3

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
        "color_var": "--wv-accent-mobilenet",
        "meta": "2,23 M parameter · 9,18 MB · Test Acc 92,53%",
        "filename": "mobilenet_v2_best.pt",
    },
    "efficientnet_b0": {
        "label": "EfficientNet-B0",
        "color_var": "--wv-accent-efficientnet",
        "meta": "4,02 M parameter · 16,37 MB · Test Acc 93,47%",
        "filename": "efficientnet_b0_best.pt",
    },
}

BASE_DIR = Path(__file__).resolve().parent


# ---------------- Preprocessing (100% sama dengan notebook) ----------------
def to_rgb(img: Image.Image) -> Image.Image:
    """Konversi ke RGB; jika gambar transparan, tempelkan ke latar putih."""
    if img.mode in ("RGBA", "LA", "PA", "RGBa") or "transparency" in img.info:
        img = img.convert("RGBA")
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        return bg
    if img.mode.startswith("I;16") or img.mode in ("I", "F"):
        arr = np.asarray(img, dtype=np.float32)
        hi = float(np.nanmax(arr)) if arr.size else 0.0
        lo = float(np.nanmin(arr)) if arr.size else 0.0
        if hi > lo:
            arr = (arr - lo) / (hi - lo) * 255.0
        else:
            arr = np.zeros_like(arr)
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L").convert("RGB")
    return img.convert("RGB")


def safe_exif_transpose(img: Image.Image) -> Image.Image:
    """Koreksi rotasi EXIF dengan fallback aman bila metadata EXIF rusak."""
    try:
        return ImageOps.exif_transpose(img)
    except Exception:
        return img


def standardize_image(img: Image.Image, apply_exif: bool = True) -> Image.Image:
    """Koreksi rotasi EXIF, ubah ke RGB, dan perkecil sisi pendek ke 256 px bila lebih besar."""
    if apply_exif:
        img = safe_exif_transpose(img)
    img = to_rgb(img)
    w, h = img.size
    if min(w, h) > CACHE_SHORT_SIDE:
        s = CACHE_SHORT_SIDE / min(w, h)
        new_size = (max(1, round(w * s)), max(1, round(h * s)))
        img = img.resize(new_size, BICUBIC, reducing_gap=3.0)
    return img


def load_and_standardize_image(raw_bytes: bytes) -> tuple[Image.Image, tuple[int, int]]:
    """Baca byte gambar, koreksi rotasi EXIF, ambil ukuran asli, lalu standarisasi RGB <= 256 px."""
    if not raw_bytes:
        raise ValueError("File gambar kosong.")
    with Image.open(io.BytesIO(raw_bytes)) as raw_im:
        oriented_im = safe_exif_transpose(raw_im)
        orig_size = oriented_im.size
        clean_im = standardize_image(oriented_im, apply_exif=False)
    return clean_im, orig_size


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
def load_trained_model(arch: str, ckpt_path_str: str, file_sig: tuple[int, int]):
    """Muat checkpoint terbaik hasil training Kaggle ke perangkat aktif (CPU/CUDA)."""
    del file_sig  # dipakai sebagai kunci cache bila file .pt diperbarui
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        ck = torch.load(ckpt_path_str, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(ckpt_path_str, map_location="cpu")

    if isinstance(ck, dict) and ck.get("arch") and ck["arch"] != arch:
        raise ValueError(
            f"Checkpoint `{Path(ckpt_path_str).name}` berisi arsitektur `{ck['arch']}`, "
            f"padahal yang diharapkan `{arch}`."
        )

    state_dict = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    if not isinstance(state_dict, dict):
        raise ValueError(f"Format checkpoint `{Path(ckpt_path_str).name}` tidak valid.")

    class_names = (
        list(ck["class_names"])
        if isinstance(ck, dict) and "class_names" in ck
        else CLASS_NAMES
    )
    if not class_names:
        raise ValueError("Daftar kelas pada checkpoint kosong.")

    model = build_model(arch, num_classes=len(class_names))
    model.load_state_dict(state_dict)
    model.to(device).eval()

    # Warm-up ringan agar pengukuran waktu inferensi gambar pertama stabil
    dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)
    with torch.inference_mode():
        for _ in range(WARMUP_PASSES):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

    return model, class_names, device


@torch.inference_mode()
def predict_single(
    model: nn.Module,
    tensor_chw: torch.Tensor,
    device: torch.device,
    reps: int = LATENCY_REPS,
) -> tuple[np.ndarray, float]:
    """Kembalikan (array probabilitas softmax 7 kelas, median waktu inferensi ms)."""
    x = tensor_chw.unsqueeze(0).to(device)
    is_cuda = device.type == "cuda"
    timings_ms: list[float] = []
    logits = None
    for _ in range(max(1, reps)):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = model(x)
        if is_cuda:
            torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    probs = torch.softmax(logits.float(), dim=1)[0].cpu().numpy()
    if not np.isfinite(probs).all():
        raise ValueError("Output probabilitas model tidak valid (NaN/Inf).")
    latency_ms = float(np.median(timings_ms))
    return probs, latency_ms


def describe_device(device: torch.device) -> str:
    """Kembalikan deskripsi ringkas perangkat inferensi untuk footnote pengukuran."""
    if device.type == "cuda":
        try:
            return f"GPU CUDA ({torch.cuda.get_device_name(device)})"
        except Exception:
            return "GPU CUDA"
    return "CPU lokal"


def pil_to_data_uri(img: Image.Image, max_side: int = 420) -> str:
    """Ubah PIL Image ke data URI agar tampil tajam tanpa warning versi Streamlit."""
    preview = img.copy()
    preview.thumbnail((max_side, max_side), BICUBIC)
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
      /* Fallback agar browser & versi Streamlit lama ikut mendeteksi tema sistem */
      :root {
        color-scheme: light dark;
      }
      /* Variabel warna universal (tetap terbaca di mode terang maupun gelap di semua browser) */
      [data-testid="stApp"] {
        --wv-text-secondary: rgba(128, 128, 128, 0.95);
        --wv-text-muted: rgba(128, 128, 128, 0.85);
        --wv-surface: rgba(128, 128, 128, 0.08);
        --wv-surface-subtle: rgba(128, 128, 128, 0.06);
        --wv-metric-bg: rgba(128, 128, 128, 0.07);
        --wv-border: rgba(128, 128, 128, 0.25);
        --wv-track: rgba(128, 128, 128, 0.22);
        --wv-track-soft: rgba(128, 128, 128, 0.18);
        --wv-shadow-color: rgba(0, 0, 0, 0.14);
        --wv-img-shadow-color: rgba(0, 0, 0, 0.18);
        --wv-code-bg: rgba(128, 128, 128, 0.14);
        --wv-code-border: rgba(128, 128, 128, 0.24);
        --wv-accent-mobilenet: #1f77b4;
        --wv-accent-efficientnet: #d95f02;
        --wv-agree-bg: rgba(22, 163, 74, 0.14);
        --wv-agree-border: rgba(22, 163, 74, 0.40);
        --wv-diff-bg: rgba(217, 119, 6, 0.14);
        --wv-diff-border: rgba(217, 119, 6, 0.42);
      }
      @supports (color: color-mix(in srgb, currentColor 75%, transparent)) {
        [data-testid="stApp"] {
          --wv-text-secondary: color-mix(in srgb, currentColor 78%, transparent);
          --wv-text-muted: color-mix(in srgb, currentColor 64%, transparent);
        }
      }
      /* Palet presisi Terang & Gelap — otomatis sinkron dengan toggle tema Streamlit (Settings) & OS */
      @supports (color: light-dark(white, black)) {
        [data-testid="stApp"] {
          --wv-text-primary: light-dark(#0f172a, #f8fafc);
          --wv-text-secondary: light-dark(#475569, #cbd5e1);
          --wv-text-muted: light-dark(#64748b, #94a3b8);
          --wv-surface: light-dark(#ffffff, #161b24);
          --wv-surface-subtle: light-dark(#f8fafc, #131720);
          --wv-metric-bg: light-dark(#f8fafc, rgba(255, 255, 255, 0.04));
          --wv-border: light-dark(#e2e8f0, rgba(148, 163, 184, 0.24));
          --wv-track: light-dark(#e2e8f0, rgba(148, 163, 184, 0.22));
          --wv-track-soft: light-dark(#e8edf4, rgba(148, 163, 184, 0.18));
          --wv-shadow-color: light-dark(rgba(15, 23, 42, 0.06), rgba(0, 0, 0, 0.40));
          --wv-img-shadow-color: light-dark(rgba(15, 23, 42, 0.10), rgba(0, 0, 0, 0.48));
          --wv-code-bg: light-dark(#f1f5f9, rgba(148, 163, 184, 0.16));
          --wv-code-border: light-dark(#e2e8f0, rgba(148, 163, 184, 0.26));
          --wv-code-text: light-dark(#0f172a, #e2e8f0);
          --wv-accent-mobilenet: light-dark(#1f77b4, #60a5fa);
          --wv-accent-efficientnet: light-dark(#c95400, #fb923c);
          --wv-agree-bg: light-dark(#f0fdf4, rgba(34, 197, 94, 0.15));
          --wv-agree-border: light-dark(#bbf7d0, rgba(74, 222, 128, 0.38));
          --wv-agree-text: light-dark(#166534, #bbf7d0);
          --wv-diff-bg: light-dark(#fffbeb, rgba(245, 158, 11, 0.15));
          --wv-diff-border: light-dark(#fde68a, rgba(251, 191, 36, 0.42));
          --wv-diff-text: light-dark(#92400e, #fde68a);
        }
      }
      /* Beri ruang atas lebih besar dari tinggi header bar Streamlit (3.75rem) agar judul tidak terpotong */
      [data-testid="stMainBlockContainer"].block-container,
      .block-container {
        max-width: 880px;
        padding-top: 5rem;
        padding-bottom: 2.5rem;
      }
      .wv-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: var(--wv-text-primary, inherit);
        margin: 0 0 0.35rem 0;
        line-height: 1.3;
        letter-spacing: -0.01em;
      }
      .wv-sub {
        font-size: 0.95rem;
        color: var(--wv-text-secondary);
        margin: 0 0 1.25rem 0;
        line-height: 1.55;
      }
      [data-testid="stMarkdownContainer"] .wv-sub code {
        background: var(--wv-code-bg);
        border: 1px solid var(--wv-code-border);
        color: var(--wv-code-text, inherit);
        padding: 0.08rem 0.38rem;
        border-radius: 5px;
        font-size: 0.84em;
      }
      .wv-preview-box {
        background: var(--wv-surface-subtle);
        border: 1px solid var(--wv-border);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        margin: 0.5rem 0 1.25rem 0;
      }
      .wv-preview-box img {
        max-height: 250px;
        max-width: 100%;
        border-radius: 8px;
        border: 1px solid var(--wv-border);
        box-shadow: 0 2px 8px var(--wv-img-shadow-color);
      }
      .wv-caption {
        font-size: 0.82rem;
        color: var(--wv-text-muted);
        margin-top: 0.55rem;
        word-break: break-word;
      }
      .wv-card {
        background: var(--wv-surface);
        border: 1px solid var(--wv-border);
        border-radius: 12px;
        padding: 1.2rem 1.25rem;
        box-shadow: 0 2px 6px var(--wv-shadow-color);
        height: 100%;
        display: flex;
        flex-direction: column;
      }
      .wv-model-name {
        font-size: 1.05rem;
        font-weight: 700;
        line-height: 1.3;
        margin: 0;
      }
      .wv-model-meta {
        font-size: 0.78rem;
        color: var(--wv-text-muted);
        line-height: 1.4;
        margin: 0.2rem 0 1rem 0;
      }
      .wv-pred-label {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--wv-text-muted);
        font-weight: 600;
        margin-bottom: 0.2rem;
      }
      .wv-pred-class {
        font-size: 1.55rem;
        font-weight: 800;
        color: var(--wv-text-primary, inherit);
        line-height: 1.2;
        margin-bottom: 0.15rem;
      }
      .wv-pred-id {
        font-size: 0.9rem;
        color: var(--wv-text-secondary);
        font-weight: 500;
        margin-bottom: 1rem;
      }
      .wv-conf-block {
        margin-top: auto;
      }
      .wv-metrics-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.6rem;
        margin-bottom: 0.75rem;
      }
      .wv-metric-box {
        background: var(--wv-metric-bg);
        border: 1px solid var(--wv-border);
        border-radius: 9px;
        padding: 0.55rem 0.7rem;
      }
      .wv-metric-label {
        font-size: 0.74rem;
        color: var(--wv-text-muted);
        font-weight: 600;
        margin-bottom: 0.15rem;
        white-space: nowrap;
      }
      .wv-metric-val {
        font-size: 1.15rem;
        font-weight: 700;
        color: var(--wv-text-primary, inherit);
        font-variant-numeric: tabular-nums;
        line-height: 1.25;
        white-space: nowrap;
      }
      .wv-bar-track {
        width: 100%;
        height: 9px;
        background: var(--wv-track);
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
        line-height: 1.5;
      }
      .wv-agree {
        background: var(--wv-agree-bg);
        border: 1px solid var(--wv-agree-border);
        color: var(--wv-agree-text, inherit);
      }
      .wv-diff {
        background: var(--wv-diff-bg);
        border: 1px solid var(--wv-diff-border);
        color: var(--wv-diff-text, inherit);
      }
      .wv-footnote {
        font-size: 0.76rem;
        color: var(--wv-text-muted);
        margin-top: 0.45rem;
        margin-bottom: 0.75rem;
        line-height: 1.4;
      }
      .wv-prob-header {
        font-size: 0.95rem;
        font-weight: 700;
        margin: 0 0 0.65rem 0;
      }
      .wv-prob-row {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        font-size: 0.84rem;
        margin-bottom: 0.45rem;
      }
      .wv-prob-name {
        width: 92px;
        font-weight: 600;
        color: var(--wv-text-primary, inherit);
        white-space: nowrap;
        flex-shrink: 0;
      }
      .wv-prob-track {
        flex: 1;
        height: 7px;
        background: var(--wv-track-soft);
        border-radius: 999px;
        overflow: hidden;
      }
      .wv-prob-pct {
        width: 56px;
        text-align: right;
        color: var(--wv-text-secondary);
        font-variant-numeric: tabular-nums;
        white-space: nowrap;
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
    try:
        st_stat = ckpt_path.stat()
        model, class_names, device = load_trained_model(
            arch, str(ckpt_path), (st_stat.st_mtime_ns, st_stat.st_size)
        )
    except Exception as exc:
        st.error(
            f"Gagal memuat model **{MODEL_SPECS[arch]['label']}** "
            f"dari `{ckpt_path.name}`: {exc}"
        )
        st.stop()
    loaded[arch] = (model, class_names, device)

uploaded = st.file_uploader(
    "Upload gambar sampah untuk diuji",
    type=["jpg", "jpeg", "png", "webp", "jfif"],
)

if uploaded is None:
    st.info(
        "Silakan pilih atau tarik satu gambar sampah (`JPG`, `PNG`, `WEBP`, atau `JFIF`) "
        "ke kotak di atas untuk melihat perbandingan prediksi kedua model."
    )
    st.stop()

# Baca & proses gambar persis seperti protokol evaluasi notebook
try:
    raw_bytes = uploaded.getvalue()
    clean_im, (orig_w, orig_h) = load_and_standardize_image(raw_bytes)
    input_tensor = EVAL_TRANSFORM(clean_im)
except Exception as exc:
    st.error(f"Gambar tidak dapat dibaca atau diproses: {exc}")
    st.stop()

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
try:
    for arch, (model, class_names, device) in loaded.items():
        probs, latency_ms = predict_single(model, input_tensor, device)
        top_idx = int(probs.argmax())
        pred_cls = class_names[top_idx]
        results[arch] = {
            "pred": pred_cls,
            "pred_id": CLASS_LABELS_ID.get(pred_cls, pred_cls),
            "conf": float(probs[top_idx]) * 100.0,
            "latency_ms": latency_ms,
            "probs": probs,
            "class_names": class_names,
            "device": device,
        }
except Exception as exc:
    st.error(f"Gagal menjalankan inferensi model: {exc}")
    st.stop()

# Tampilkan 2 kartu hasil bersebelahan
col_left, col_right = st.columns(2, gap="medium")

for col, arch in zip((col_left, col_right), ("mobilenet_v2", "efficientnet_b0")):
    spec = MODEL_SPECS[arch]
    res = results[arch]
    accent = f"var({spec['color_var']})"
    bar_w = max(1.0, min(100.0, res["conf"]))
    pred_title = html.escape(res["pred"].upper())
    pred_id = html.escape(res["pred_id"])

    with col:
        st.markdown(
            f"""
            <div class="wv-card" style="border-top: 4px solid {accent};">
              <div class="wv-model-name" style="color: {accent};">{spec['label']}</div>
              <div class="wv-model-meta">{spec['meta']}</div>
              <div class="wv-pred-label">Prediksi Kelas</div>
              <div class="wv-pred-class">{pred_title}</div>
              <div class="wv-pred-id">{pred_id}</div>
              <div class="wv-conf-block">
                <div class="wv-metrics-grid">
                  <div class="wv-metric-box">
                    <div class="wv-metric-label">Confidence</div>
                    <div class="wv-metric-val">{res['conf']:.1f}%</div>
                  </div>
                  <div class="wv-metric-box">
                    <div class="wv-metric-label">Waktu Proses</div>
                    <div class="wv-metric-val">{res['latency_ms']:.1f} ms</div>
                  </div>
                </div>
                <div class="wv-bar-track">
                  <div class="wv-bar-fill" style="width: {bar_w:.1f}%; background: {accent};"></div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# Baris ringkas kesepakatan kelas & perbandingan kecepatan nyata
m_res = results["mobilenet_v2"]
e_res = results["efficientnet_b0"]
m_ms = m_res["latency_ms"]
e_ms = e_res["latency_ms"]

if m_res["pred"] == e_res["pred"]:
    if m_ms > 0 and e_ms / m_ms >= 1.05:
        ratio = e_ms / m_ms
        speed_note = (
            f"MobileNetV2 memproses <b>{ratio:.2f}× lebih cepat</b> "
            f"({m_ms:.1f} ms vs {e_ms:.1f} ms)."
        )
    else:
        speed_note = (
            f"Perbandingan waktu proses: MobileNetV2 <b>{m_ms:.1f} ms</b> "
            f"vs EfficientNet-B0 <b>{e_ms:.1f} ms</b>."
        )
    st.markdown(
        f'<div class="wv-summary wv-agree">'
        f'Kedua model sepakat memprediksi <b>{html.escape(e_res["pred"])}</b> '
        f'({html.escape(e_res["pred_id"])}). {speed_note}'
        f'</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f'<div class="wv-summary wv-diff">'
        f'Prediksi berbeda — <b>MobileNetV2:</b> {html.escape(m_res["pred"])} '
        f'({m_res["conf"]:.1f}%, {m_ms:.1f} ms) vs '
        f'<b>EfficientNet-B0:</b> {html.escape(e_res["pred"])} '
        f'({e_res["conf"]:.1f}%, {e_ms:.1f} ms).'
        f'</div>',
        unsafe_allow_html=True,
    )

device_label = html.escape(describe_device(m_res["device"]))
st.markdown(
    f'<div class="wv-footnote">'
    f'Pengukuran waktu inferensi pada {device_label} · batch size 1 · '
    f'median {LATENCY_REPS} pass setelah {WARMUP_PASSES}× warm-up.'
    f'</div>',
    unsafe_allow_html=True,
)

# Rincian opsional (tertutup secara default supaya layar utama tetap bersih)
with st.expander("Lihat rincian probabilitas seluruh 7 kelas"):
    d_left, d_right = st.columns(2, gap="medium")
    for col, arch in zip((d_left, d_right), ("mobilenet_v2", "efficientnet_b0")):
        spec = MODEL_SPECS[arch]
        res = results[arch]
        accent = f"var({spec['color_var']})"
        order = np.argsort(res["probs"])[::-1]
        rows_html = [f'<div class="wv-prob-header" style="color: {accent};">{spec["label"]}</div>']
        for idx in order:
            cname = html.escape(res["class_names"][int(idx)])
            pct = float(res["probs"][int(idx)]) * 100.0
            bar_pct = 0.0 if pct < 0.05 else max(1.0, min(100.0, pct))
            rows_html.append(
                f'<div class="wv-prob-row">'
                f'<span class="wv-prob-name">{cname}</span>'
                f'<div class="wv-prob-track"><div class="wv-bar-fill" style="width:{bar_pct:.1f}%;background:{accent};"></div></div>'
                f'<span class="wv-prob-pct">{pct:.1f}%</span>'
                f'</div>'
            )
        with col:
            st.markdown("".join(rows_html), unsafe_allow_html=True)

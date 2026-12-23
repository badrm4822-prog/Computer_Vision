"""PageLab — standalone Streamlit interface.

Run from the project root:
    streamlit run app.py

The app works with uploaded images even when optional project benchmark folders are absent.
For OCR, install the Tesseract executable and the selected language data (eng / ara).
"""
from __future__ import annotations

import os
import shutil
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageOps

os.environ.setdefault("OMP_THREAD_LIMIT", "1")


def configure_tesseract():
    """Find Tesseract on Windows, Linux, macOS, or a hosted Streamlit server."""
    candidates = [
        os.environ.get("TESSERACT_CMD"),
        shutil.which("tesseract"),
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            pytesseract.pytesseract.tesseract_cmd = str(Path(candidate))
            return str(Path(candidate))
    return None


TESSERACT_CMD = configure_tesseract()


def get_ocr_languages():
    if not TESSERACT_CMD:
        return set()
    try:
        return set(pytesseract.get_languages(config=""))
    except (OSError, RuntimeError):
        return set()


def read_text(image, lang="eng", target_width=None):
    """Extract text and mean word confidence using Tesseract PSM 3."""
    if not TESSERACT_CMD:
        raise RuntimeError("Tesseract OCR is not installed or not on PATH.")
    if image.ndim == 3:
        if image.shape[2] == 4:
            image = image[:, :, :3]
        ocr_img = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        ocr_img = image.copy()
    if ocr_img.dtype != np.uint8:
        ocr_img = np.clip(ocr_img, 0, 255).astype(np.uint8)
    if target_width is None:
        target_width = ocr_img.shape[1]
    if ocr_img.shape[1] != target_width:
        scale = target_width / ocr_img.shape[1]
        size = (target_width, max(1, int(round(ocr_img.shape[0] * scale))))
        interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
        ocr_img = cv2.resize(ocr_img, size, interpolation=interpolation)
    data = pytesseract.image_to_data(
        ocr_img,
        lang=lang,
        config="--psm 3",
        output_type=pytesseract.Output.DICT,
        timeout=90,
    )
    lines = {}
    confidences = []
    for i, word in enumerate(data["text"]):
        if word.strip():
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(word.strip())
            try:
                confidence = float(data["conf"][i])
                if confidence >= 0:
                    confidences.append(confidence)
            except (ValueError, TypeError):
                pass
    text = "\n".join(" ".join(line) for line in lines.values())
    score = round(float(np.mean(confidences)), 2) if confidences else 0.0
    return text, score



# Top-left, top-right, bottom-right, bottom-left corners as normalized image fractions.
corners = {
    "boston_cooking_a.jpg": [[0.16, 0.04], [0.89, 0.00], [0.89, 0.97], [0.15, 0.91]],
    "boston_cooking_b.jpg": [[0.12, 0.00], [0.86, 0.085], [0.86, 0.95], [0.12, 0.99]],
    "linguistics_thesis_a.jpg": [[0.10, 0.023], [0.95, 0.06], [0.94, 0.96], [0.09, 0.975]],
    "linguistics_thesis_b.jpg": [[0.04, 0.01], [0.87, 0.08], [0.85, 0.95], [0.04, 1.00]],
    'smartdoc_examples/datasheet001_frame001_original.jpg': [[0.384051, 0.186466], [0.614953, 0.184377], [0.65574, 0.73328], [0.373242, 0.745934]],
    'smartdoc_examples/letter001_frame001_original.jpg': [[0.363698, 0.207379], [0.587036, 0.208933], [0.633797, 0.740059], [0.366582, 0.760988]],
    'smartdoc_examples/magazine001_frame001_original.jpg': [[0.377833, 0.265339], [0.579151, 0.230405], [0.581781, 0.714229], [0.335088, 0.730235]],
}

def straighten(img_gray, points):
    h, w = img_gray.shape
    src_pts = np.float32(points) * np.float32([w, h])
    width = int(np.linalg.norm(src_pts[1] - src_pts[0]))
    height = int(np.linalg.norm(src_pts[3] - src_pts[0]))
    dst_pts = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(img_gray, M_persp, (width, height), borderValue=255)

def enhance(img, preset="Book", frame=False, margin=0, noise="None", strength=0.5, photo=""):
    # 1. Color plane / grayscale conversion & ROI matrix slicing
    img_gray = img
    if img.ndim == 3:
        if frame:
            img_gray = img[:, :, 0]
        else:
            img_gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    if photo in corners:
        roi = straighten(img_gray, corners[photo])
    else:
        roi = img_gray

    if frame:
        hf, wf = roi.shape
        xf, yf = int(wf * 0.09), int(hf * 0.11)
        roi = roi[yf : hf - yf, xf : wf - xf]

    if margin > 0:
        hm, wm = roi.shape
        xm, ym = int(wm * margin / 100), int(hm * margin / 100)
        roi = roi[ym : hm - ym, xm : wm - xm]

    if preset == "Light":
        return [roi]

    # 2. Local background estimation & illumination normalization
    if preset == "Shadows":
        close_kernel = np.ones((31, 31), dtype=np.uint8)
        paper_bg = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, close_kernel)
    else:
        paper_bg = cv2.GaussianBlur(roi, (51, 51), sigmaX=0)
    light_img = cv2.divide(roi, np.maximum(paper_bg, 1), scale=245)

    # 3. Spatial noise reduction
    clean_img = light_img
    if noise == "Median":
        clean_img = cv2.medianBlur(light_img, 3)
    elif noise == "Gaussian":
        clean_img = cv2.GaussianBlur(light_img, (3, 3), sigmaX=0)

    # 4. Unsharp masking in float32: g(x,y) = f(x,y) + k * (f(x,y) - blurred(x,y))
    clean_f = clean_img.astype(np.float32)
    blurred = cv2.GaussianBlur(clean_img, (5, 5), sigmaX=1.5)
    detail_mask = clean_f - blurred.astype(np.float32)
    sharp_img = np.clip(np.round(clean_f + strength * detail_mask), 0, 255).astype(np.uint8)

    # 5. Segmentation / Binarization
    if preset == "Adaptive":
        output_img = cv2.adaptiveThreshold(
            sharp_img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 12
        )
    elif preset == "Grayscale":
        output_img = sharp_img
    else:
        _, output_img = cv2.threshold(sharp_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return roi, light_img, clean_img, sharp_img, output_img


def find_page(img_gray):
    h, w = img_gray.shape
    scale = 700 / max(h, w)
    small = cv2.resize(img_gray, None, fx=scale, fy=scale)
    blurred = cv2.GaussianBlur(small, (9, 9), sigmaX=0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((17, 17), dtype=np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    quad = cv2.approxPolyDP(largest, 0.025 * cv2.arcLength(largest, True), True)
    area_ratio = cv2.contourArea(quad) / mask.size
    if len(quad) != 4 or not cv2.isContourConvex(quad) or not (0.55 < area_ratio < 0.965):
        return None

    pts = quad.reshape(4, 2)
    top_left_idx = np.argmin(pts.sum(axis=1))
    pts = np.roll(pts, -top_left_idx, axis=0)
    return pts[[0, 3, 2, 1]] / [mask.shape[1], mask.shape[0]]

def auto_align(img_gray):
    points = find_page(img_gray)
    found = points is not None
    if found:
        img_gray = straighten(img_gray, points)

    h, w = img_gray.shape
    scale = min(1.0, 800 / max(h, w))
    small = cv2.resize(img_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(
        small, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 12
    )
    rows, cols = ink.shape
    ink[: rows // 10] = 0
    ink[-rows // 10 :] = 0
    ink[:, : cols // 10] = 0
    ink[:, -cols // 10 :] = 0

    best_score = 0.0
    best_angle = 0.0
    for angle in np.arange(-10, 10.1, 0.25):
        M_rot = cv2.getRotationMatrix2D((cols / 2, rows / 2), float(angle), 1.0)
        rotated_ink = cv2.warpAffine(ink, M_rot, (cols, rows), flags=cv2.INTER_NEAREST)
        row_counts = rotated_ink.sum(axis=1, dtype=float)
        score = float(np.mean(np.diff(row_counts) ** 2))
        if score > best_score:
            best_angle, best_score = float(angle), score

    if abs(best_angle) < 0.5 or abs(best_angle) == 10.0:
        return img_gray, 0.0, found

    rotated = Image.fromarray(img_gray).rotate(
        best_angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255
    )
    return np.array(rotated), best_angle, found

def ink_test(name):
    scan_gray = np.array(Image.open(f"DIBCO2009/{name}.bmp").convert("L"))
    gt_mask = np.array(Image.open(f"DIBCO2009/{name}.tiff").convert("L"))

    _, binary_otsu = cv2.threshold(scan_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_adap = cv2.adaptiveThreshold(
        scan_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 12
    )

    close_kernel = np.ones((31, 31), dtype=np.uint8)
    paper_bg = cv2.morphologyEx(scan_gray, cv2.MORPH_CLOSE, close_kernel)
    norm_light = cv2.divide(scan_gray, np.maximum(paper_bg, 1), scale=255)
    _, binary_clean = cv2.threshold(norm_light, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    masks = {"Otsu": binary_otsu, "Adaptive": binary_adap, "Clean paper": binary_clean}
    scores = {}
    reference = gt_mask < 128
    for method, mask_img in masks.items():
        ink = mask_img < 128
        common = np.sum(ink & reference)
        scores[method] = 2 * common / (ink.sum() + reference.sum())
    return scan_gray, gt_mask, masks, scores

# Conjugate impulse offsets (dx, dy) from the centered DC component.
peaks = {"B0077": (374, 250), "B0085": (366, 236)}

def apply_freq_filter(img, H):
    F_centered = np.fft.fftshift(np.fft.fft2(img))
    G_centered = F_centered * H
    g = np.real(np.fft.ifft2(np.fft.ifftshift(G_centered)))
    return g

def get_log_spectrum(img):
    F_centered = np.fft.fftshift(np.fft.fft2(img))
    return np.log1p(np.abs(F_centered))

def filter_print(name, D0=6):
    img_gray = cv2.imread(f"raw/texture/{name}.jpg", cv2.IMREAD_GRAYSCALE)
    M0, N0 = img_gray.shape
    patch = img_gray[M0 // 8 : -M0 // 8, N0 // 8 : -N0 // 8]

    M, N = patch.shape
    u, v = np.ogrid[:M, :N]
    cy, cx = M // 2, N // 2
    dx, dy = peaks[name]

    H_notch = np.ones((M, N), dtype=np.float64)
    for sign in (-1, 1):
        u0 = cy + sign * dy
        v0 = cx + sign * dx
        D_sq = (u - u0) ** 2 + (v - v0) ** 2
        H_notch *= 1.0 - np.exp(-D_sq / (2.0 * (D0 ** 2)))

    g = apply_freq_filter(patch, H_notch)
    restored = np.clip(np.round(g), 0, 255).astype(np.uint8)
    return patch, restored

def peak_view(image, name):
    dx, dy = peaks[name]
    M, N = image.shape
    cx, cy = N // 2 - dx, M // 2 - dy
    F_centered = np.fft.fftshift(np.fft.fft2(image))
    return np.abs(F_centered)[cy - 32 : cy + 33, cx - 32 : cx + 33]

style = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500;1,600&display=swap" rel="stylesheet">

<style>
:root {
    color-scheme: light !important;
    --bg-ivory: #F4F1EA;
    --surface: #FFFFFF;
    --soft: #FAF8F3;
    --stage-mat: #F2EEE4;
    --ink: #16150F;
    --ink-2: #3A3830;
    --muted: #7C786D;
    --line: #E5E0D4;
    --line-2: #D4CEBF;
    --gold: #B08D57;
    --gold-light: #DFC9A3;
    --gold-wash: #F4ECDC;
    --r-lg: 18px;
    --r-md: 11px;
    --shadow-card: 0 2px 4px rgba(22, 21, 15, 0.04), 0 20px 44px -16px rgba(22, 21, 15, 0.14);
    --ease: cubic-bezier(0.2, 0.8, 0.2, 1);
}

/* Hide Streamlit fixed top header overlay so top controls are 100% clickable & lifted */
header[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
#MainMenu {
    display: none !important;
    height: 0 !important;
    pointer-events: none !important;
}

div[data-testid="stHtml"],
.stElementContainer:has(div[data-testid="stHtml"]) {
    margin: 0 !important;
    padding: 0 !important;
    min-height: 0 !important;
    line-height: 0 !important;
}

html, body, .stApp, [data-testid="stAppViewContainer"] {
    background-color: var(--bg-ivory) !important;
    background-image:
        radial-gradient(circle at 88% 8%, rgba(255, 252, 244, 0.95) 0%, rgba(244, 241, 234, 0.6) 42%, rgba(231, 225, 212, 0.92) 100%),
        radial-gradient(rgba(176, 141, 87, 0.13) 1px, transparent 1px) !important;
    background-size: 100% 100%, 26px 26px !important;
    color: var(--ink) !important;
    font-family: 'Libre Baskerville', 'Georgia', 'Times New Roman', serif !important;
    -webkit-font-smoothing: antialiased;
}

.stMainBlockContainer, [data-testid="stMainBlockContainer"], .block-container {
    max-width: 100% !important;
    width: 100% !important;
    padding: 0.42rem 1.3rem 0.75rem 1.3rem !important;
}

/* Preserve Streamlit Material Icons */
[data-testid="stIconMaterial"], .material-icons {
    font-family: 'Material Symbols Rounded' !important;
}

/* Camera dialog dark box readability */
[data-testid="stCameraInput"] div,
[data-testid="stCameraInput"] span,
[data-testid="stCameraInput"] p {
    line-height: 1.45 !important;
}

/* Classic Editorial Typography */
h1, h2, h3, h4,
.lux-brand-title,
.card-serif-title,
.stage-heading,
[data-testid="stMetricValue"] {
    font-family: 'Playfair Display', 'Times New Roman', serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.01em !important;
}

p, label, li,
[data-testid="stMarkdownContainer"] p,
[data-testid="stWidgetLabel"] p,
div[data-baseweb="select"] span,
button p, button span,
textarea, input {
    font-family: 'Libre Baskerville', 'Georgia', 'Times New Roman', serif !important;
}

[data-testid="stWidgetLabel"] p {
    color: var(--ink) !important;
    font-size: 0.79rem !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
}

div[data-baseweb="select"] span {
    color: var(--ink) !important;
    font-size: 0.84rem !important;
}

[data-testid="stCaptionContainer"] p {
    font-family: 'IBM Plex Mono', monospace !important;
    color: var(--muted) !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.02em !important;
}

/* Top Brand & Workspace Navigation */
.lux-brand {
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 1px 2px 3px 2px;
}
.lux-emblem {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(145deg, #242219 0%, #12110C 100%);
    border: 1px solid rgba(176, 141, 87, 0.55);
    display: grid;
    place-items: center;
    flex-shrink: 0;
    box-shadow: 0 6px 14px -5px rgba(22, 21, 15, 0.4);
    transition: transform 0.35s var(--ease);
}
.lux-brand:hover .lux-emblem {
    transform: rotate(-7deg) scale(1.05);
}
.lux-brand-title {
    font-size: 1.38rem !important;
    font-weight: 700 !important;
    line-height: 1.05 !important;
    color: var(--ink) !important;
}
.lux-brand-title em {
    font-style: italic;
    font-weight: 500;
    color: var(--gold) !important;
    margin-left: 3px;
}
.lux-brand-sub {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.59rem !important;
    letter-spacing: 0.13em !important;
    color: var(--muted) !important;
    display: block;
    margin-top: 2px;
}

/* Segmented Control — Full Hit-Area */
[data-testid="stButtonGroup"] {
    position: relative !important;
    z-index: 20 !important;
}
button[kind="segmented_control"],
button[kind="segmented_controlActive"] {
    position: relative !important;
    z-index: 21 !important;
    cursor: pointer !important;
    pointer-events: auto !important;
    min-height: 38px !important;
    padding: 0.35rem 1.05rem !important;
    transition: background-color 0.2s ease, color 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease !important;
}
button[kind="segmented_control"] *,
button[kind="segmented_controlActive"] * {
    cursor: pointer !important;
    pointer-events: none !important;
}
button[kind="segmented_control"]:not(:disabled) {
    background-color: var(--surface) !important;
    border-color: var(--line-2) !important;
    color: var(--ink-2) !important;
}
button[kind="segmented_control"]:not(:disabled) p,
button[kind="segmented_control"]:not(:disabled) span {
    color: var(--ink-2) !important;
    font-size: 0.86rem !important;
}
button[kind="segmented_control"]:not(:disabled):hover {
    background-color: var(--gold-wash) !important;
    border-color: var(--gold) !important;
    color: var(--ink) !important;
}
button[kind="segmented_controlActive"]:not(:disabled) {
    background: linear-gradient(180deg, #25231B 0%, #14130E 100%) !important;
    border-color: #14130E !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 14px -4px rgba(22, 21, 15, 0.34), inset 0 -2px 0 var(--gold) !important;
}
button[kind="segmented_controlActive"]:not(:disabled) p,
button[kind="segmented_controlActive"]:not(:disabled) span {
    color: #FFFFFF !important;
    font-size: 0.86rem !important;
    font-weight: 700 !important;
}

/* Sticky & Roomy-Yet-Viewport-Safe Left Control Box */
[data-testid="stHorizontalBlock"]:has(.st-key-tools) {
    align-items: flex-start !important;
}
[data-testid="stColumn"]:has(.st-key-tools) {
    position: sticky !important;
    top: 0.55rem !important;
    align-self: flex-start !important;
    z-index: 15 !important;
}

.st-key-tools, .st-key-preview, .st-key-bench, .st-key-text {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-top: 2px solid var(--gold) !important;
    border-radius: var(--r-lg) !important;
    box-shadow: var(--shadow-card) !important;
}

.st-key-tools {
    padding: 0.95rem 1.0rem 1.0rem 1.0rem !important;
    background: linear-gradient(180deg, #FFFFFF 0%, #FFFFFF 86%, #F6EFE2 100%) !important;
}
.st-key-tools > [data-testid="stVerticalBlock"],
.st-key-tools [data-testid="stVerticalBlock"] {
    gap: 0.48rem !important;
}
.st-key-tools [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"] {
    gap: 0.32rem !important;
}
.st-key-tools [data-testid="stHorizontalBlock"] {
    gap: 0.48rem !important;
}
.st-key-tools [data-testid="stWidgetLabel"] {
    min-height: 0 !important;
    margin-bottom: 2px !important;
    padding-bottom: 0 !important;
}
.st-key-tools div[data-baseweb="select"] > div {
    min-height: 36px !important;
    padding-top: 1px !important;
    padding-bottom: 1px !important;
}

/* Upload Box + Clean Square Camera Icon Box */
.st-key-tools [data-testid="stFileUploaderDropzone"] {
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    justify-content: center !important;
    height: 44px !important;
    min-height: 44px !important;
    max-height: 44px !important;
    padding: 0 10px !important;
    border: 1.5px dashed var(--line-2) !important;
    border-radius: var(--r-md) !important;
    background: var(--soft) !important;
    transition: border-color 0.2s ease, background 0.2s ease !important;
}
.st-key-tools [data-testid="stFileUploaderDropzone"]:hover {
    border-color: var(--gold) !important;
    background: #FFFFFF !important;
}
.st-key-tools [data-testid="stFileUploaderDropzoneInstructions"],
.st-key-tools [data-testid="stFileUploaderDropzone"] small {
    display: none !important;
}
.st-key-tools [data-testid="stFileUploaderDropzone"] button {
    width: 100% !important;
    height: 32px !important;
    min-height: 32px !important;
    padding: 0 8px !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.st-key-tools [data-testid="stFileUploaderFile"] {
    padding: 2px 6px !important;
    font-size: 0.75rem !important;
}

.st-key-cam_box button {
    height: 44px !important;
    min-height: 44px !important;
    max-height: 44px !important;
    width: 100% !important;
    padding: 0 !important;
    border: 1.5px dashed var(--line-2) !important;
    border-radius: var(--r-md) !important;
    background: var(--soft) !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    transition: border-color 0.2s ease, background 0.2s ease, transform 0.2s ease !important;
}
.st-key-cam_box button:hover {
    border-color: var(--gold) !important;
    background: #FFFFFF !important;
    transform: translateY(-1px);
}
.st-key-cam_box button [data-testid="stIconMaterial"] {
    font-size: 1.3rem !important;
    color: var(--ink-2) !important;
    margin: 0 !important;
}
.st-key-cam_box button:hover [data-testid="stIconMaterial"] {
    color: var(--ink) !important;
}

/* Fine Adjustments Expander & Sliders */
.st-key-tools [data-testid="stExpander"] summary {
    padding: 0.38rem 0.75rem !important;
    min-height: 36px !important;
}
.st-key-tools [data-testid="stExpander"] summary p {
    font-size: 0.90rem !important;
}
.st-key-tools [data-testid="stExpanderDetails"] {
    padding: 0.25rem 0.65rem 0.45rem 0.65rem !important;
}
.st-key-tools [data-testid="stSlider"] {
    padding-top: 0 !important;
    padding-bottom: 0 !important;
}
.st-key-tools [data-testid="stSliderTickBar"] {
    display: none !important;
}
.st-key-tools [data-testid="stCheckbox"] label {
    padding-top: 2px !important;
    padding-bottom: 2px !important;
}
.st-key-tools [data-testid="stCheckbox"] p {
    font-size: 0.77rem !important;
    white-space: nowrap !important;
}

/* Right Preview Box — Exact Zero-Overflow 100vh Fit Including Processing Steps Bar */
.st-key-preview {
    padding: 0.75rem 1.25rem 0.75rem 1.25rem !important;
}
.st-key-bench, .st-key-text {
    padding: 1.05rem 1.3rem 1.2rem 1.3rem !important;
}

.stage-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.3rem;
    padding: 0 4px;
}
.stage-heading {
    font-size: 1.02rem !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}
.stage-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--gold);
    margin-right: 7px;
    vertical-align: middle;
}

.st-key-preview [data-testid="stImage"],
.st-key-preview [data-testid="stImageContainer"],
.st-key-bench [data-testid="stImage"],
.st-key-bench [data-testid="stImageContainer"] {
    width: 100% !important;
    max-width: 100% !important;
}

.st-key-preview [data-testid="stImage"],
.st-key-bench [data-testid="stImage"] {
    position: relative !important;
    overflow: visible !important;
    box-sizing: border-box !important;
    background-color: var(--stage-mat) !important;
    background-image:
        linear-gradient(rgba(22, 21, 15, 0.038) 1px, transparent 1px),
        linear-gradient(90deg, rgba(22, 21, 15, 0.038) 1px, transparent 1px) !important;
    background-size: 24px 24px !important;
    border: 1px dashed #BFB6A3 !important;
    border-radius: 3px !important;
    padding: 14px !important;
    margin: 6px 0 4px 0 !important;
}

.st-key-preview [data-testid="stImage"]::before,
.st-key-bench [data-testid="stImage"]::before {
    content: "" !important;
    position: absolute !important;
    inset: -8.5px !important;
    pointer-events: none !important;
    z-index: 6 !important;
    background-image:
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 17 17'%3E%3Ccircle cx='8.5' cy='8.5' r='5.5' fill='%23FFFFFF'/%3E%3Cpath d='M8.5 0.5v16M0.5 8.5h16' stroke='%2316150F' stroke-width='1.55'/%3E%3C/svg%3E"),
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 17 17'%3E%3Ccircle cx='8.5' cy='8.5' r='5.5' fill='%23FFFFFF'/%3E%3Cpath d='M8.5 0.5v16M0.5 8.5h16' stroke='%2316150F' stroke-width='1.55'/%3E%3C/svg%3E"),
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 17 17'%3E%3Ccircle cx='8.5' cy='8.5' r='5.5' fill='%23FFFFFF'/%3E%3Cpath d='M8.5 0.5v16M0.5 8.5h16' stroke='%2316150F' stroke-width='1.55'/%3E%3C/svg%3E"),
        url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='17' height='17' viewBox='0 0 17 17'%3E%3Ccircle cx='8.5' cy='8.5' r='5.5' fill='%23FFFFFF'/%3E%3Cpath d='M8.5 0.5v16M0.5 8.5h16' stroke='%2316150F' stroke-width='1.55'/%3E%3C/svg%3E") !important;
    background-repeat: no-repeat !important;
    background-position: top left, top right, bottom left, bottom right !important;
    background-size: 17px 17px !important;
}

.st-key-preview [data-testid="stImage"] img {
    height: calc(100vh - 17.8rem) !important;
    min-height: 260px !important;
    max-height: 700px !important;
    width: 100% !important;
    object-fit: contain !important;
    border-radius: 3px !important;
    filter: drop-shadow(0 10px 24px rgba(22, 21, 15, 0.16));
    transition: transform 0.35s var(--ease) !important;
}
.st-key-preview [data-testid="stImage"]:hover img {
    transform: scale(1.012);
}

/* Natural aspect-fitting height for horizontal benchmark strips (Ink test / Print pattern) */
.st-key-bench [data-testid="stImage"] img {
    max-height: 360px !important;
    width: 100% !important;
    object-fit: contain !important;
    border-radius: 3px !important;
}

/* Card Header for Secondary Sections (OCR / Benchmarks) */
.card-header {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding-bottom: 0.65rem;
    margin-bottom: 0.75rem;
    border-bottom: 1px solid var(--line);
}
.card-serif-title {
    font-size: 1.22rem !important;
    font-weight: 600 !important;
    margin: 0 !important;
}
.card-serif-title em {
    font-style: italic;
    font-weight: 500;
    color: var(--gold) !important;
}
.gold-badge {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.66rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.08em !important;
    text-transform: uppercase !important;
    color: #6E5227 !important;
    background: var(--gold-wash);
    border: 1px solid var(--gold-light);
    padding: 3px 10px;
    border-radius: 999px;
}

/* Paired Action Buttons (Extract text + Save page) */
button[kind="primary"] {
    background: linear-gradient(180deg, #25231B 0%, #14130E 100%) !important;
    border: 1px solid #2E2B20 !important;
    border-bottom: 2px solid var(--gold) !important;
    border-radius: var(--r-md) !important;
    min-height: 43px !important;
    padding: 0 12px !important;
    color: #FFFFFF !important;
    box-shadow: 0 8px 18px -8px rgba(22, 21, 15, 0.45) !important;
    transition: transform 0.2s var(--ease), box-shadow 0.2s var(--ease), border-color 0.2s ease !important;
}
button[kind="primary"]:hover:not(:disabled) {
    background: linear-gradient(180deg, #191812 0%, #090907 100%) !important;
    border-color: var(--gold) !important;
    transform: translateY(-2px);
    box-shadow: 0 12px 24px -8px rgba(22, 21, 15, 0.58) !important;
}
button[kind="primary"] p, button[kind="primary"] span {
    color: #FFFFFF !important;
    font-size: 0.83rem !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}

button[kind="secondary"] {
    background: var(--soft) !important;
    border: 1px solid var(--line-2) !important;
    border-radius: var(--r-md) !important;
    color: var(--ink) !important;
    min-height: 43px !important;
    padding: 0 12px !important;
    transition: transform 0.2s ease, border-color 0.2s ease, background 0.2s ease !important;
}
button[kind="secondary"]:hover {
    border-color: var(--gold) !important;
    background: var(--gold-wash) !important;
    transform: translateY(-1px);
}
button[kind="secondary"] p, button[kind="secondary"] span {
    color: var(--ink) !important;
    font-size: 0.83rem !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
}

/* Form Controls */
div[data-baseweb="select"] > div,
div[data-baseweb="base-input"] {
    background-color: var(--soft) !important;
    border: 1px solid var(--line-2) !important;
    border-radius: 9px !important;
    color: var(--ink) !important;
}
div[data-baseweb="select"] > div:hover {
    border-color: var(--gold) !important;
    background-color: #FFFFFF !important;
}

textarea {
    background-color: var(--soft) !important;
    color: var(--ink) !important;
    font-size: 0.88rem !important;
    line-height: 1.6 !important;
    border-radius: 11px !important;
}

[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 13px !important;
}
[data-testid="stExpander"] summary p {
    font-family: 'Playfair Display', 'Times New Roman', serif !important;
    font-size: 0.94rem !important;
    font-weight: 600 !important;
    color: var(--ink) !important;
}

[data-testid="stMetric"] {
    background: var(--soft) !important;
    border: 1px solid var(--line) !important;
    border-top: 2px solid var(--gold) !important;
    border-radius: var(--r-md) !important;
    padding: 14px 16px !important;
}


/* Ensure BaseWeb popovers, dropdown menus, and dialogs stay light even without CLI theme flags */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[data-baseweb="menu"],
div[role="listbox"] {
    background-color: #FFFFFF !important;
    color: #16150F !important;
    border-color: #E5E0D4 !important;
}
li[role="option"],
li[role="option"] span,
li[role="option"] div {
    background-color: transparent !important;
    color: #16150F !important;
    font-family: 'Libre Baskerville', 'Georgia', 'Times New Roman', serif !important;
    font-size: 0.85rem !important;
}
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background-color: #F4ECDC !important;
}
div[role="dialog"] {
    background-color: #FFFFFF !important;
    color: #16150F !important;
}

@media (max-width: 900px) {
    [data-testid="stColumn"]:has(.st-key-tools) {
        position: static !important;
    }
    .st-key-preview [data-testid="stImage"] img {
        height: 340px !important;
        min-height: 260px !important;
    }
}
</style>
"""

def open_page(st):
    """Get an uploaded image, a camera capture, or an optional bundled sample."""
    @st.dialog("Take a photo", on_dismiss="rerun")
    def camera_dialog():
        shot = st.camera_input("Camera", label_visibility="collapsed")
        if shot is not None:
            st.session_state.cam_bytes = shot.getvalue()
            st.session_state.cam_id = "camera_capture.png"
            st.rerun()

    up_col, cam_col = st.columns([4.3, 1], gap="small", vertical_alignment="top")
    with up_col:
        uploaded_file = st.file_uploader(
            "Upload a page",
            label_visibility="collapsed",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp", "jfif"],
        )
    with cam_col, st.container(key="cam_box"):
        if st.button("", icon=":material/photo_camera:", help="Take a photo", width="stretch"):
            camera_dialog()

    if uploaded_file is not None:
        st.session_state.pop("cam_bytes", None)
        st.session_state.pop("cam_id", None)
        name = uploaded_file.name
        source = uploaded_file
        has_custom = True
    elif "cam_bytes" in st.session_state:
        if st.button("Clear camera photo", icon=":material/close:", width="stretch"):
            st.session_state.pop("cam_bytes", None)
            st.session_state.pop("cam_id", None)
            st.rerun()
        name = st.session_state.get("cam_id", "camera_capture.png")
        source = BytesIO(st.session_state["cam_bytes"])
        has_custom = True
    else:
        sample_file = Path("raw/samples.csv")
        if not sample_file.exists():
            st.info("Upload an image or take a photo to begin. Bundled samples are optional.")
            return None
        try:
            samples = pd.read_csv(sample_file, index_col="label")
            if "file" not in samples.columns or samples.empty:
                raise ValueError("raw/samples.csv must contain 'label' and 'file' columns.")
        except Exception as error:
            st.error(f"Could not read bundled sample list: {error}")
            return None
        label = st.selectbox("Try a sample", samples.index)
        name = str(samples.loc[label, "file"])
        # Samples may live in raw/ or in a supplementary project folder.
        source = Path(name)
        if not source.is_file():
            source = Path("raw") / name
        if not source.is_file():
            st.error(f"Sample image not found: {source}")
            return None
        has_custom = False

    try:
        picture = ImageOps.exif_transpose(Image.open(source))
        if min(picture.size) < 32 or picture.width * picture.height > 40_000_000:
            raise ValueError("Choose a page with at least 32 pixels per side and up to 40 MP.")
        picture.thumbnail((2500, 2500))
        if "A" in picture.getbands() or "transparency" in picture.info:
            rgba = picture.convert("RGBA")
            flattened = Image.new("RGB", rgba.size, "white")
            flattened.paste(rgba, mask=rgba.getchannel("A"))
            picture = flattened
        return np.array(picture.convert("RGB")), name, has_custom
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        st.error(f"Could not open this image: {error}")
        return None


def show_text(st, key, png, result):
    with st.container(key="text"):
        st.markdown(
            '<div class="card-header">'
            '<h3 class="card-serif-title">Extracted <em>Manuscript Text</em></h3>'
            '<span class="gold-badge">Tesseract OCR</span>'
            '</div>',
            unsafe_allow_html=True,
        )
        bundle = BytesIO()
        with ZipFile(bundle, "w") as archive:
            archive.writestr("enhanced.png", png)
            for col, label, output in zip(
                st.columns(2, gap="medium"), ["Original", "Enhanced"], result[1:]
            ):
                text, score = output
                col.caption(f"{len(text.split())} words   ·   Confidence {score:.2f} / 100")
                if not text:
                    col.warning("No text found. Try another filter or language.")
                edited = col.text_area(label, text, height=240, key=str(key) + label)
                col.download_button(
                    "Save " + label.lower() + " text",
                    edited,
                    label + ".txt",
                    "text/plain",
                    width="stretch",
                )
                archive.writestr(label + ".txt", edited)
        st.download_button(
            "Download page and both texts",
            bundle.getvalue(),
            "PageLab.zip",
            "application/zip",
            type="primary",
            icon=":material/folder_zip:",
            width="stretch",
        )


def reader(st):
    controls, canvas = st.columns([1.18, 3.1], gap="medium")
    with controls, st.container(key="tools"):
        selected = open_page(st)
        if selected is None:
            return
        img, name, uploaded = selected

        photo = name in corners
        installed = get_ocr_languages()
        languages = {"English": "eng"}
        if "ara" in installed:
            languages["Arabic"] = "ara"
        if "ara" in installed and "eng" in installed:
            languages["English + Arabic"] = "eng+ara"
        lang_label = st.selectbox("Text language", list(languages))
        lang = languages[lang_label]
        if not TESSERACT_CMD:
            st.warning("Tesseract OCR was not found. Install Tesseract and restart the app to enable text extraction.")
        elif lang not in installed and lang != "eng+ara":
            st.warning(f"The selected language data ({lang}) is not installed.")

        preset = st.selectbox(
            "Page filter",
            ["Book", "Shadows", "Adaptive", "Grayscale", "Light"],
            index=int(photo or uploaded),
            key="filter_" + name,
        )

        options = ["Auto", "Off", "Sample corners"] if photo else ["Auto", "Off"]
        default = "Sample corners" if photo else "Off"
        if uploaded:
            default = "Auto"
        choice = st.selectbox(
            "Alignment", options, index=options.index(default), key="align_" + name
        )
        align = choice == "Sample corners"

        with st.expander("Fine adjustments"):
            r1_a, r1_b = st.columns([0.82, 1.18], gap="small")
            turns = r1_a.selectbox(
                "Rotate", [0, 90, 180, 270],
                index=int(name == "linguistics_thesis_b.jpg"),
                key="turn_" + name,
            )
            noise = r1_b.selectbox(
                "Smoothing", ["None", "Gaussian", "Median"],
                index=int(photo), disabled=preset == "Light", key="noise_" + name,
            )
            r2_a, r2_b = st.columns([1.05, 1], gap="small", vertical_alignment="center")
            frame = r2_b.checkbox(
                "Red frame", value=name.startswith("B") and not uploaded,
                key="frame_" + name,
            )
            crop = r2_a.slider(
                "Trim (%)", 0, 15,
                0 if (uploaded or photo or name.startswith("B")) else 1,
                key="crop_" + name,
            )
            r3_a, r3_b = st.columns(2, gap="small")
            tilt = r3_a.slider("Tilt (°)", -12.0, 12.0, 0.0, 0.25, key="tilt_" + name)
            amount = r3_b.slider(
                "Sharpen", 0.0, 1.5, 0.5, 0.1,
                disabled=preset == "Light", key="amount_" + name,
            )

        act_run, act_save = st.columns([1.12, 1], gap="small")
        run = act_run.button(
            "Extract text", type="primary", icon=":material/document_scanner:",
            width="stretch", disabled=not bool(TESSERACT_CMD),
        )
        save_slot = act_save.empty()

    work = img
    note = ""
    if choice == "Auto":
        gray = np.array(Image.fromarray(img).convert("L"))
        if frame:
            gray = img[:, :, 0]
        gray = np.rot90(gray, turns // 90).copy()
        gray, angle, found = auto_align(gray)
        note = "Page corners detected." if found else "No clear outline. Kept the full view."
        note += f" Rotation {angle:+.2f}°. Choose Off if text is clipped."
        work = gray

    stages = enhance(work, preset, frame, crop, noise, amount, name if align else "")
    final = stages[-1]
    if choice != "Auto":
        final = np.rot90(final, turns // 90).copy()
    if tilt:
        final = np.array(Image.fromarray(final).rotate(tilt, expand=True, fillcolor=255))

    encoded = cv2.imencode(".png", final)
    if not encoded[0]:
        st.error("Could not encode the enhanced image.")
        return
    png = encoded[1].tobytes()
    save_slot.download_button(
        "Save page", png, "enhanced.png", "image/png",
        icon=":material/download:", width="stretch",
    )

    with canvas:
        with st.container(key="preview"):
            left, right = st.columns(2, gap="medium")
            left.markdown(
                '<div class="stage-bar"><span class="stage-heading"><span class="stage-dot"></span>Original</span></div>',
                unsafe_allow_html=True,
            )
            right.markdown(
                '<div class="stage-bar"><span class="stage-heading"><span class="stage-dot"></span>Enhanced</span></div>',
                unsafe_allow_html=True,
            )
            left.image(img, width="stretch")
            right.image(final, width="stretch")
            left.caption(f"{img.shape[1]} × {img.shape[0]} px   ·   RGB")
            right_meta = f"{final.shape[1]} × {final.shape[0]} px   ·   {preset}"
            if note:
                right_meta += "   ·   " + note
            right.caption(right_meta)

        key = (name, lang, preset, frame, choice, crop, turns, tilt, noise, amount)
        if run:
            try:
                with st.spinner("Reading the original and enhanced pages..."):
                    target_width = img.shape[1]
                    original_result = read_text(img, lang, target_width)
                    enhanced_result = read_text(final, lang, target_width)
                    st.session_state.reading = (key, original_result, enhanced_result)
            except (OSError, RuntimeError, pytesseract.TesseractError) as error:
                st.session_state.pop("reading", None)
                st.error("OCR could not run. Check the Tesseract executable and selected language data. " + str(error))

        result = st.session_state.get("reading")
        if result and result[0] == key:
            show_text(st, key, png, result)

        with st.expander("See the processing steps"):
            labels = ["Output"] if preset == "Light" else [
                "Reading area", "Lighting", "Smoothing", "Sharpening", "Output"
            ]
            stage = st.selectbox("Step", labels)
            stage_index = labels.index(stage)
            image = final if stage == "Output" else stages[stage_index]
            st.image(image, width="stretch")


def web_app():
    import streamlit as st

    st.set_page_config(page_title="PageLab · Document Studio", layout="wide", page_icon="📖")
    st.html(style)

    c_brand, c_nav = st.columns([1.18, 3.1], gap="medium", vertical_alignment="center")
    with c_brand:
        st.markdown(
            '<div class="lux-brand">'
            '<div class="lux-emblem">'
            '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#F4ECDC" stroke-width="1.6" stroke-linecap="round">'
            '<path d="M3 8V5a2 2 0 0 1 2-2h3M16 3h3a2 2 0 0 1 2 2v3M21 16v3a2 2 0 0 1-2 2h-3M8 21H5a2 2 0 0 1-2-2v-3"/>'
            '<line x1="7" y1="12" x2="17" y2="12" stroke="#DFC9A3" stroke-width="1.8"/>'
            '</svg>'
            '</div>'
            '<div>'
            '<span class="lux-brand-title">PageLab <em>Studio</em></span>'
            '<span class="lux-brand-sub">ARCHIVAL RESTORATION · OCR</span>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    views = ["Studio"]
    dibco_dir = Path("DIBCO2009")
    if all((dibco_dir / f"P{i:02d}.bmp").is_file() and (dibco_dir / f"P{i:02d}.tiff").is_file() for i in range(1, 6)):
        views.append("Ink test")
    texture_dir = Path("raw/texture")
    if all((texture_dir / f"{name}.jpg").is_file() for name in ["B0077", "B0085"]):
        views.append("Print pattern")
    if all(Path(p).is_file() for p in ["scores.csv", "errors.csv", "raw/light.csv", "raw/camera.csv"]):
        views.append("Results")

    with c_nav:
        view = st.segmented_control(
            "Workspace", views, default="Studio", label_visibility="collapsed", width="stretch"
        )
        if view is None:
            view = "Studio"

    if view == "Ink test":
        with st.container(key="bench"):
            st.markdown(
                '<div class="card-header">'
                '<h3 class="card-serif-title">DIBCO 2009 <em>Ink Separation</em></h3>'
                '<span class="gold-badge">Benchmark F1</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            name = st.selectbox("Printed sample", [f"P{i:02d}" for i in range(1, 6)], index=3)
            scan, target, masks, scores = ink_test(name)
            c1, c2 = st.columns(2, gap="medium")
            c1.image(scan, caption="Original", width="stretch")
            c2.image(target, caption="Reference", width="stretch")
            mcols = st.columns(3, gap="medium")
            for col, (method, image) in zip(mcols, masks.items()):
                col.metric(method, f"F1 {scores[method]:.4f}")
                col.image(image, width="stretch")

    elif view == "Print pattern":
        with st.container(key="bench"):
            st.markdown(
                '<div class="card-header">'
                '<h3 class="card-serif-title">Repeated Patterns <em>in Print</em></h3>'
                '<span class="gold-badge">2-D Fourier Notch</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.write("A narrow Gaussian notch filter reduces a pair of periodic peaks in a scanned illustration.")
            name = st.selectbox("Illustration", list(peaks))
            radius = st.slider("Filter width", 2, 12, 6)
            original, filtered = filter_print(name, radius)
            for col, image, label in zip(
                st.columns(2, gap="medium"), [original, filtered], ["Original", "Filtered"]
            ):
                peak = peak_view(image, name)
                col.metric(label + " peak magnitude", f"{peak[32, 32]:,.0f}")
                col.image(np.clip(peak / 200000, 0, 1), caption="Frequency detail", width=210)
                col.image(image, width="stretch")
            st.caption("The change is subtle. A smaller frequency peak alone does not prove better OCR.")
            encoded = cv2.imencode(".png", filtered)[1].tobytes()
            st.download_button("Save filtered crop", encoded, name + ".png", "image/png")

    elif view == "Results":
        scores = pd.read_csv("scores.csv")
        errors = pd.read_csv("errors.csv")
        trial = pd.read_csv("raw/light.csv")
        camera = pd.read_csv("raw/camera.csv")
        with st.container(key="text"):
            st.markdown(
                '<div class="card-header">'
                '<h3 class="card-serif-title">Dataset <em>Evaluation</em></h3>'
                f'<span class="gold-badge">{len(scores)} Book Scans</span>'
                '</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Confidence on {len(scores)} book scans. CER/WER on {len(errors)} verified reference pages."
            )
            left, right = st.columns(2, gap="medium")
            left.metric("Original confidence", f"{scores.raw_conf.mean():.2f}")
            right.metric("Enhanced confidence", f"{scores.final_conf.mean():.2f}")
            if not camera.empty:
                st.caption(
                    f"Camera photos: {len(camera)} · Mean confidence {camera.raw_conf.mean():.2f} → {camera.final_conf.mean():.2f}"
                )
            for unit in ["char", "word"]:
                total = errors[unit + "s"].sum()
                if total <= 0:
                    continue
                raw_rate = errors["raw_" + unit + "_edits"].sum() / total
                full_rate = errors["final_" + unit + "_edits"].sum() / total
                light_rate = trial[unit + "_edits"].sum() / total
                st.write(
                    f"{unit.title()} error rate · Original {raw_rate:.2%} · Full pipeline {full_rate:.2%} · Light {light_rate:.2%}"
                )
            st.caption("Lower CER/WER is better. The Light result applies only to the verified reference subset.")
            st.download_button(
                "Download edit counts",
                errors.merge(trial, on="page").to_csv(index=False),
                "errors_and_light.csv",
                "text/csv",
            )
            with st.expander("All book scans"):
                st.dataframe(scores, hide_index=True, width="stretch")
            st.subheader("Camera photos")
            st.dataframe(camera, hide_index=True, width="stretch")
    else:
        reader(st)

    st.markdown(
        '<div style="text-align:center;color:#7C786D;font-size:.72rem;padding:1.2rem 0 0.4rem;">'
        'PAGELAB STUDIO · DOCUMENT ENHANCEMENT & OCR'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    web_app()

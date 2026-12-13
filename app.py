from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageOps

def crop_page(img, framed=False, margin=1):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    x = int(w * margin / 100)
    y = int(h * margin / 100)

    if framed:
        gray = img[:, :, 0]
        x = int(w * 0.09)
        y = int(h * 0.11)

    return gray[y:h-y, x:w-x]

def fix_light(page):
    background = cv2.GaussianBlur(page, (51, 51), 0)
    return cv2.divide(page, np.maximum(background, 1), scale=245)

def denoise(image, method):
    if method == "Median":
        return cv2.medianBlur(image, 3)
    if method == "Gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0)
    return image

def sharpen(image, amount=0.5):
    blur = cv2.GaussianBlur(image, (5, 5), 1.5)
    return cv2.addWeighted(image, 1 + amount, blur, -amount, 0)

def threshold(gray, method):
    if method == "Adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 35, 12)
    if method == "Clean paper":
        kernel = np.ones((31, 31), np.uint8)
        paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        gray = cv2.divide(gray, np.maximum(paper, 1), scale=255)
    if method == "Grayscale":
        return gray
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

def enlarge(image):
    if image.shape[1] < 1100:
        return cv2.resize(image, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    return image

import os
import shutil

exe = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if not shutil.which("tesseract") and exe.exists():
    pytesseract.pytesseract.tesseract_cmd = str(exe)
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

def read_text(image, lang="eng"):
    data = pytesseract.image_to_data(image, lang=lang, config="--psm 3",
                                     output_type=pytesseract.Output.DICT, timeout=90)
    lines = {}
    scores = []
    for i, word in enumerate(data["text"]):
        if word.strip():
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(word.strip())
            scores.append(float(data["conf"][i]))

    text = "\n".join(" ".join(line) for line in lines.values())
    score = round(sum(scores) / len(scores), 2) if scores else 0
    return text, score

def ink_f1(image, target):
    ink = image < 128
    reference = target < 128
    common = np.sum(ink & reference)
    return 2 * common / (ink.sum() + reference.sum())

def reader(st):
    st.write("Upload a page or use a sample to compare both readings.")
    file = st.file_uploader("Page image", type=["jpg", "jpeg", "png", "tiff", "webp"])
    if file is None:
        options = sorted(p.name for p in Path("raw").glob("*.jpg"))
        name = st.sidebar.selectbox("Sample", options, index=options.index("B0024.jpg"))
        source = Path("raw", name)
        framed = name.startswith("B")
    else:
        source = file
        framed = st.sidebar.checkbox("Red book frame")
        name = file.file_id

    try:
        img = ImageOps.exif_transpose(Image.open(source)).convert("RGB")
        img.thumbnail((2500, 2500))
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("Choose a readable page image.")
        return

    with st.sidebar:
        st.header("Page settings")
        lang = st.selectbox("Language", ["English", "Arabic", "Both"])
        lang = {"English": "eng", "Arabic": "ara", "Both": "eng+ara"}[lang]
        angle = st.selectbox("Rotate left", [0, 90, 180, 270])
        tilt = st.slider("Fine rotation", -10.0, 10.0, 0.0, 0.25)
        crop = st.slider("Trim edges (%)", 0, 15, 0 if file else 1, disabled=framed)
        if framed:
            st.caption("Fixed crop for the red frame.")
        noise = st.selectbox("Smoothing", ["None", "Median", "Gaussian"])
        amount = st.slider("Sharpening", 0.0, 1.5, 0.5)
        method = st.selectbox("Output", ["Otsu", "Adaptive", "Clean paper", "Grayscale"])

    original = np.array(img)
    rotated = img.rotate(angle, expand=True).rotate(tilt, fillcolor="white")
    page = crop_page(np.array(rotated), framed, crop)
    light = page if method == "Clean paper" else fix_light(page)
    clean = denoise(light, noise)
    sharp = sharpen(clean, amount)
    final = threshold(enlarge(sharp), method)
    key = (name, framed, angle, tilt, crop, noise, amount, method, lang)
    compare(st, original, final, key, lang)

def compare(st, original, final, key, lang):
    if st.button("Read both images", type="primary"):
        try:
            with st.spinner("Reading text..."):
                before = read_text(original, lang)
                after = read_text(final, lang)
                st.session_state.result = (key, before, after)
        except (OSError, RuntimeError):
            st.error("OCR failed. Check the language pack or try a smaller image.")

    left, right = st.columns(2)
    left.subheader("Original")
    right.subheader("Enhanced")
    left.image(original, width="stretch")
    right.image(final, width="stretch")

    saved = st.session_state.get("result")
    if saved and saved[0] == key:
        for col, label, result in [(left, "Original", saved[1]), (right, "Enhanced", saved[2])]:
            text, score = result
            col.caption(f"Word confidence  ·  {score:.2f} / 100")
            col.text_area(label + " text", text, height=240, key=str(key) + label)
            col.download_button("Save " + label.lower() + " text", text, label + ".txt")
    png = cv2.imencode(".png", final)[1].tobytes()
    st.download_button("Download image", png, "page.png", "image/png")

def ink_test(st):
    st.subheader("DIBCO 2009")
    st.write("Compare black pixels with the reference. A higher F1 means a closer match.")
    name = st.selectbox("Printed sample", ["P01", "P02", "P03", "P04", "P05"], index=3)
    scan = np.array(Image.open("DIBCO2009/" + name + ".bmp").convert("L"))
    target = np.array(Image.open("DIBCO2009/" + name + ".tiff").convert("L"))
    st.image(scan, caption="Original", width="stretch")
    st.image(target, caption="Reference", width="stretch")
    for method in ["Otsu", "Adaptive", "Clean paper"]:
        result = threshold(scan, method)
        score = ink_f1(result, target)
        st.image(result, caption=f"{method}  ·  F1 {score:.4f}", width="stretch")

def show_results(st):
    scores = pd.read_csv("scores.csv")
    errors = pd.read_csv("errors.csv")
    st.subheader("Book scans")
    st.write("Confidence covers 103 scans. Error rates cover 12 checked pages.")
    a, b, c = st.columns(3)
    a.metric("Pages", len(scores))
    b.metric("Original confidence", round(scores.raw_conf.mean(), 2))
    c.metric("Enhanced confidence", round(scores.final_conf.mean(), 2))
    for unit in ["char", "word"]:
        count = errors[unit + "s"].sum()
        raw = errors["raw_" + unit + "_edits"].sum() / count
        final = errors["final_" + unit + "_edits"].sum() / count
        st.write(f"{unit.title()} error rate: {raw:.2%} → {final:.2%}")
    st.dataframe(scores, hide_index=True)

def web_app():
    import streamlit as st

    st.set_page_config(page_title="PageLab", layout="wide", page_icon="📖")
    st.title("PageLab")
    view = st.segmented_control("View", ["Read a page", "Ink test", "Results"],
                                default="Read a page", label_visibility="collapsed")
    if view == "Ink test":
        ink_test(st)
    elif view == "Results":
        show_results(st)
    else:
        reader(st)

web_app()

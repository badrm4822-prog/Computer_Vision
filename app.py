from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageOps

import os
import shutil

exe = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if not shutil.which("tesseract") and exe.exists():
    pytesseract.pytesseract.tesseract_cmd = str(exe)
_ = os.environ.setdefault("OMP_THREAD_LIMIT", "1")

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

# Top left, top right, bottom right, bottom left as fractions of the page.
corners = {
    "boston_cooking_a.jpg": [[.16,.04],[.89,.00],[.89,.97],[.15,.91]],
    "boston_cooking_b.jpg": [[.12,.00],[.86,.085],[.86,.95],[.12,.99]],
    "linguistics_thesis_a.jpg": [[.10,.023],[.95,.06],[.94,.96],[.09,.975]],
    "linguistics_thesis_b.jpg": [[.04,.01],[.87,.08],[.85,.95],[.04,1]]
}

def straighten(gray, points):
    h, w = gray.shape
    src = np.float32(points) * np.float32([w, h])
    width = int(np.linalg.norm(src[1] - src[0]))
    height = int(np.linalg.norm(src[3] - src[0]))
    dst = np.float32([[0,0], [width-1,0], [width-1,height-1], [0,height-1]])
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(gray, matrix, (width, height), borderValue=255)

def enhance(img, preset="Book", frame=False, margin=0, noise="None", strength=0.5, photo=""):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    x, y = int(w * margin / 100), int(h * margin / 100)
    if frame:
        gray = img[:, :, 0]
        x, y = int(w * 0.09), int(h * 0.11)
    area = gray[y:h-y, x:w-x]
    if photo in corners:
        area = straighten(gray, corners[photo])

    paper = cv2.GaussianBlur(area, (51, 51), 0)
    if preset == "Shadows":
        paper = cv2.morphologyEx(area, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    light = cv2.divide(area, np.maximum(paper, 1), scale=245)

    clean = light
    if noise == "Median":
        clean = cv2.medianBlur(light, 3)
    if noise == "Gaussian":
        clean = cv2.GaussianBlur(light, (3, 3), 0)

    blur = cv2.GaussianBlur(clean, (5, 5), 1.5)
    sharp = cv2.addWeighted(clean, 1 + strength, blur, -strength, 0)
    if sharp.shape[1] < 1100:
        sharp = cv2.resize(sharp, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)

    _, final = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if preset == "Adaptive":
        final = cv2.adaptiveThreshold(sharp, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 35, 12)
    if preset == "Grayscale":
        final = sharp
    return area, light, clean, sharp, final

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

def ink_f1(image, target):
    ink = image < 128
    reference = target < 128
    common = np.sum(ink & reference)
    return 2 * common / (ink.sum() + reference.sum())

style = """
<style>
.stMainBlockContainer {max-width:1360px;padding:4rem 3vw 3rem}
[data-testid="stAppViewContainer"] {background:light-dark(#f5f6fb,#101320)}
.banner {background:radial-gradient(ellipse at 85% 110%,#5846c7,transparent 61%),#171737;
 color:white;border-radius:22px;display:flex;align-items:center;justify-content:space-between;
 padding:25px 34px;overflow:hidden;margin-bottom:2px}
.banner b {font-size:34px;letter-spacing:-1.5px;color:white}
.banner small {font:600 11px monospace;color:#9af2da;letter-spacing:2px}
.banner p {color:#dfdff9;margin:2px 0 0;font-size:15px}

.orbit {position:relative;width:215px;height:95px;margin-right:40px;border-radius:50%;
 border:1px solid #ffffff52;transform:rotate(-12deg);box-shadow:0 0 0 18px #ffffff09,0 0 0 44px #ffffff08}
.paper {position:absolute;left:90px;top:1px;width:70px;height:91px;transform:rotate(22deg);
 border:12px solid #edeaff;border-radius:8px;box-shadow:-26px 9px #8b7aff;
 background:repeating-linear-gradient(#aaa0dc 0 3px,#edeaff 3px 10px)}
.laser {position:absolute;left:40px;top:47px;width:145px;height:3px;transform:rotate(12deg);
 background:#5fffd4;box-shadow:0 0 8px 2px #44fcd2}
button[kind="segmented_controlActive"]{border-color:#8276dd!important;color:light-dark(#4e36bf,#c3bcff)!important;background:#8370ff21!important}

.st-key-tools,.st-key-preview,.st-key-text {border:1px solid #8586ab40;border-radius:20px;
 background:light-dark(white,#191c2b);padding:20px}
.st-key-preview [data-testid="stImage"] img {height:349px;object-fit:contain;
 background:light-dark(#eeeff6,#10121c);border-radius:13px;padding:10px}
[data-testid="stFileUploaderDropzone"] {border:1.5px dashed #8d81de;
 background:#8675ff10;border-radius:15px;padding:16px;min-height:92px}
button[kind="primary"] {background:#5845cd;border-color:#5845cd;min-height:45px;color:white}
button[kind="primary"]:hover {background:#4630b8;border-color:#4630b8;color:white}
[data-testid="stMetric"] {background:#8375f512;padding:14px;border-radius:14px}
.label {font-size:11px;letter-spacing:1.4px;font-weight:700;color:light-dark(#5140b6,#b8b2ff)}
@media(max-width:760px){.orbit{display:none}.banner{padding:20px}
.stMainBlockContainer{padding:3.8rem 14px 2rem}.st-key-preview [data-testid="stImage"] img{height:270px}}
</style>
"""

banner = """
<div class="banner">
 <div><small>DOCUMENT STUDIO</small><br><b>PageLab</b>
 <p>Clean up a scan. Compare the text. Save the result.</p></div>
 <div class="orbit"><div class="paper"></div><div class="laser"></div></div>
</div>
"""

def reader(st):
    controls, canvas = st.columns([1, 2.2], gap="medium")
    with controls, st.container(key="tools"):
        st.markdown('<span class="label">01 &nbsp; INPUT</span>', unsafe_allow_html=True)
        mode = st.radio("Source", ["Upload", "Camera"], horizontal=True, label_visibility="collapsed")
        if mode == "Camera":
            file = st.camera_input("Take a photo")
        else:
            file = st.file_uploader("Upload a page", label_visibility="collapsed",
                                    type=["jpg","jpeg","png","bmp","tif","tiff","webp","gif","jfif"])
        if file is None:
            samples = {"Cookbook · Perspective":"boston_cooking_a.jpg",
                       "Cookbook · Curved lines":"boston_cooking_b.jpg",
                       "Thesis · Deep shadow":"linguistics_thesis_a.jpg",
                       "Table · Sideways":"linguistics_thesis_b.jpg",
                       "Play · Red frame":"B0024.jpg", "Play · Faded ink":"B0075.jpg",
                       "Story · Illustration":"A0034.jpg", "Poem · Thin text":"A0014.jpg"}
            choices = [s for s in samples if Path("raw", samples[s]).exists()]
            name = samples[st.selectbox("Try a sample", choices)]
            source = Path("raw", name)
        else:
            name = file.file_id
            source = file
        try:
            picture = ImageOps.exif_transpose(Image.open(source))
            if min(picture.size) < 32 or picture.width * picture.height > 40000000:
                st.error("Choose a page with at least 32 pixels per side and up to 40 MP.")
                return
            picture.thumbnail((2500,2500))
            if "A" in picture.getbands() or "transparency" in picture.info:
                rgba = picture.convert("RGBA")
                picture = Image.new("RGB", rgba.size, "white")
                picture.paste(rgba, mask=rgba.getchannel("A"))
            img = np.array(picture.convert("RGB"))
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Cannot open this image. Try a JPG or PNG.")
            return

        photo = name in corners
        language = st.selectbox("Text language", ["English","Arabic","English + Arabic"])
        lang = {"English":"eng","Arabic":"ara","English + Arabic":"eng+ara"}[language]
        preset = st.selectbox("Page filter", ["Book","Shadows","Adaptive","Grayscale"],
                              index=int(photo), key="filter"+name)
        with st.expander("Fine adjustments"):
            frame = st.checkbox("Trim red book frame", value=name.startswith("B") and file is None, key="frame"+name)
            align = st.checkbox("Use sample corners", value=True) if photo else False
            crop = st.slider("Trim each edge (%)", 0, 15, 0 if file else 1, disabled=align or frame, key="crop"+name)
            turns = st.selectbox("Rotate left", [0,90,180,270], index=int(name=="linguistics_thesis_b.jpg"),key="turn"+name)
            tilt = st.slider("Fine rotation", -12.0, 12.0, 0.0, 0.25, key="tilt"+name)
            noise = st.selectbox("Smoothing", ["None","Gaussian","Median"], index=int(photo), key="noise"+name)
            amount = st.slider("Sharpening", 0.0, 1.5, 0.5, 0.1)
        run = st.button("Extract text", type="primary", icon=":material/document_scanner:", width="stretch")

    stages = enhance(img, preset, frame, crop, noise, amount, name if align else "")
    final = np.rot90(stages[-1], turns // 90).copy()
    if tilt:
        final = np.array(Image.fromarray(final).rotate(tilt, expand=True, fillcolor=255))
    with canvas, st.container(key="preview"):
        st.markdown('<span class="label">02 &nbsp; PAGE PREVIEW</span>', unsafe_allow_html=True)
        left, right = st.columns(2)
        left.markdown("**Original**")
        right.markdown("**Enhanced**")
        left.image(img, width="stretch")
        right.image(final, width="stretch")
        left.caption(f"{img.shape[1]} × {img.shape[0]} px   ·   RGB")
        right.caption(f"{final.shape[1]} × {final.shape[0]} px   ·   {preset}")
        st.download_button("Save enhanced page", cv2.imencode(".png",final)[1].tobytes(),
                           "enhanced.png","image/png",icon=":material/download:",width="stretch")
    key = (name, lang, preset, frame, align, crop, turns, tilt, noise, amount)
    if run:
        try:
            with st.spinner("Reading the original and enhanced pages..."):
                st.session_state.reading = (key, read_text(img,lang), read_text(final,lang))
        except (OSError,RuntimeError) as error:
            st.error("Check Tesseract and the selected language. " + str(error))
    result = st.session_state.get("reading")
    if result and result[0] == key:
        with st.container(key="text"):
            st.markdown('<span class="label">03 &nbsp; EXTRACTED TEXT</span>', unsafe_allow_html=True)
            for col, label, output in zip(st.columns(2), ["Original","Enhanced"], result[1:]):
                text, score = output
                col.caption(f"{len(text.split())} words   ·   Confidence {score:.2f} / 100")
                if not text:
                    col.warning("No text found. Try another filter or language.")
                edited = col.text_area(label, text, height=240, key=str(key)+label)
                col.download_button("Save "+label.lower()+" text", edited, label+".txt","text/plain")
    with st.expander("See the processing steps"):
        labels = ["Reading area","Lighting","Smoothing","Sharpening","Threshold"]
        stage = st.selectbox("Step",labels)
        st.image(stages[labels.index(stage)],width="stretch")

def ink_test(st):
    st.subheader("DIBCO 2009 · Ink separation")
    st.caption("Compare each mask with the reference. A higher F1 means better overlap.")
    name = st.selectbox("Printed sample", ["P01","P02","P03","P04","P05"], index=3)
    scan = np.array(Image.open("DIBCO2009/" + name + ".bmp").convert("L"))
    target = np.array(Image.open("DIBCO2009/" + name + ".tiff").convert("L"))
    st.image(scan, caption="Original", width="stretch")
    for method in ["Otsu","Adaptive","Clean paper"]:
        result = threshold(scan, method)
        score = ink_f1(result, target)
        st.image(result, caption=f"{method}  ·  F1 {score:.4f}", width="stretch")
    st.image(target, caption="Reference",width="stretch")

def show_results(st):
    scores = pd.read_csv("scores.csv")
    errors = pd.read_csv("errors.csv")
    st.subheader("Book scans")
    st.caption("Confidence covers 103 scans. Error rates use 12 checked transcripts.")
    a, b, c = st.columns(3)
    a.metric("Scans", len(scores))
    b.metric("Original confidence", f"{scores.raw_conf.mean():.2f}")
    c.metric("Enhanced confidence", f"{scores.final_conf.mean():.2f}")
    for unit, label in [("char","Character"), ("word","Word")]:
        count = errors[unit + "s"].sum()
        raw = errors["raw_" + unit + "_edits"].sum() / count
        final = errors["final_" + unit + "_edits"].sum() / count
        st.write(f"{label} error rate: {raw:.2%} → {final:.2%}")
    with st.expander("All 103 scans"):
        st.dataframe(scores, hide_index=True)
    if Path("raw/camera.csv").exists():
        st.subheader("Camera photos")
        st.caption("Four extra examples. Curved lines and tables can still confuse the reader.")
        st.dataframe(pd.read_csv("raw/camera.csv"), hide_index=True)

def web_app():
    import streamlit as st
    st.set_page_config(page_title="PageLab · Document Studio", layout="wide", page_icon="📖")
    st.html(style + banner)
    view = st.segmented_control("Workspace", ["Studio", "Ink test", "Results"], default="Studio",
                                label_visibility="collapsed", width="stretch")
    if view == "Ink test":
        ink_test(st)
    elif view == "Results":
        show_results(st)
    else:
        reader(st)

web_app()

from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import pytesseract
from PIL import Image, ImageOps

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

def fix_light(page, method="Book", scale=245):
    if method == "Shadows":
        kernel = np.ones((31, 31), np.uint8)
        paper = cv2.morphologyEx(page, cv2.MORPH_CLOSE, kernel)
    else:
        paper = cv2.GaussianBlur(page, (51, 51), 0)
    return cv2.divide(page, np.maximum(paper, 1), scale=scale)

def smooth(image, method):
    if method == "Median":
        return cv2.medianBlur(image, 3)
    if method == "Gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0)
    return image

def sharpen(image, amount=0.5):
    blur = cv2.GaussianBlur(image, (5, 5), 1.5)
    sharp = cv2.addWeighted(image, 1 + amount, blur, -amount, 0)
    if sharp.shape[1] < 1100:
        sharp = cv2.resize(sharp, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    return sharp

def threshold(gray, method):
    if method == "Adaptive":
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 35, 12)
    if method == "Clean paper":
        gray = fix_light(gray, "Shadows", scale=255)
    if method == "Grayscale":
        return gray
    # Book and Shadows both use Otsu.
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary

import os
import shutil

exe = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if not shutil.which("tesseract") and exe.exists():
    pytesseract.pytesseract.tesseract_cmd = str(exe)
_ = os.environ.setdefault("OMP_THREAD_LIMIT", "1")

def read_text(image, lang="eng"):
    data = pytesseract.image_to_data(image, lang=lang, config="--psm 3",
                                     output_type=pytesseract.Output.DICT, timeout=90)
    # Keep words from the same line together.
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

def reading_area(img, frame=False, margin=0, photo=""):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if photo in corners:
        return straighten(gray, corners[photo])
    h, w = gray.shape
    if frame:
        gray = img[:, :, 0]
        x, y = int(w * 0.09), int(h * 0.11)
    else:
        x, y = int(w * margin / 100), int(h * margin / 100)
    return gray[y:h-y, x:w-x]

def enhance(img, preset="Book", frame=False, margin=0, noise="None", strength=0.5, photo=""):
    area = reading_area(img, frame, margin, photo)
    light = fix_light(area, preset)
    clean = smooth(light, noise)
    sharp = sharpen(clean, strength)
    final = threshold(sharp, preset)
    return area, light, clean, sharp, final

def error_rates(errors, unit):
    total = errors[unit + "s"].sum()
    before = errors["raw_" + unit + "_edits"].sum()
    after = errors["final_" + unit + "_edits"].sum()
    return before / total, after / total

def ink_sample(name):
    scan = np.array(Image.open(f"DIBCO2009/{name}.bmp").convert("L"))
    mask = np.array(Image.open(f"DIBCO2009/{name}.tiff").convert("L"))
    return scan, mask

def ink_f1(image, target):
    ink = image < 128
    reference = target < 128
    common = np.sum(ink & reference)
    return 2 * common / (ink.sum() + reference.sum())

def find_page(gray):
    # Find a large, bright four-sided page inside the photo.
    h, w = gray.shape
    scale = 700 / max(h, w)
    small = cv2.resize(gray, None, fx=scale, fy=scale)
    blur = cv2.GaussianBlur(small, (9, 9), 0)
    mask = threshold(blur, "Otsu")
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    edge = max(contours, key=cv2.contourArea)
    quad = cv2.approxPolyDP(edge, 0.025 * cv2.arcLength(edge, True), True)
    fraction = cv2.contourArea(quad) / mask.size
    if len(quad) != 4 or not cv2.isContourConvex(quad) or not 0.55 < fraction < 0.965:
        return None
    points = quad.reshape(4, 2)
    start = np.argmin(points.sum(axis=1))
    points = np.roll(points, -start, axis=0)
    return points[[0,3,2,1]] / [mask.shape[1], mask.shape[0]]

def deskew(gray):
    # A horizontal line of text makes a strong peak in the row sums.
    h, w = gray.shape
    scale = min(1, 800 / max(h, w))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(small, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 31, 12)
    rows, cols = ink.shape
    ink[:rows//10] = 0
    ink[-rows//10:] = 0
    ink[:, :cols//10] = 0
    ink[:, -cols//10:] = 0
    best_score = 0
    best_angle = 0
    for angle in np.arange(-10, 10.1, 0.25):
        matrix = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
        test = cv2.warpAffine(ink, matrix, (cols, rows), flags=cv2.INTER_NEAREST)
        row_counts = test.sum(axis=1, dtype=float)
        score = np.mean(np.diff(row_counts)**2)
        if score > best_score:
            best_angle, best_score = angle, score
    if abs(best_angle) < 0.5 or abs(best_angle) == 10:
        return gray, 0
    rotated = Image.fromarray(gray).rotate(float(best_angle), resample=Image.Resampling.BICUBIC,
                                           expand=True, fillcolor=255)
    return np.array(rotated), float(best_angle)

def auto_align(gray):
    points = find_page(gray)
    if points is not None:
        gray = straighten(gray, points)
    page, angle = deskew(gray)
    return page, angle, points is not None

# Offsets from the center of each cropped spectrum.
peaks = {"B0077": (374, 250), "B0085": (366, 236)}

def filter_print(name, radius=6):
    gray = cv2.imread("raw/texture/" + name + ".jpg", 0)
    h, w = gray.shape
    patch = gray[h//8:-h//8, w//8:-w//8]
    spectrum = np.fft.fftshift(np.fft.fft2(patch))

    h, w = patch.shape
    y, x = np.ogrid[:h, :w]
    dx, dy = peaks[name]
    for sign in [-1, 1]:
        col = w//2 + sign * dx
        row = h//2 + sign * dy
        distance = (x - col)**2 + (y - row)**2
        spectrum *= 1 - np.exp(-distance / (2 * radius**2))

    result = np.fft.ifft2(np.fft.ifftshift(spectrum)).real
    return patch, np.clip(result.round(), 0, 255).astype("uint8")

def peak_view(image, name):
    dx, dy = peaks[name]
    h, w = image.shape
    x, y = w//2 - dx, h//2 - dy
    power = np.abs(np.fft.fftshift(np.fft.fft2(image)))
    return power[y-32:y+33, x-32:x+33]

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

def choose_page(st):
    mode = st.radio("Source", ["Upload", "Camera"], horizontal=True, label_visibility="collapsed")
    if mode == "Camera":
        file = st.camera_input("Take a photo")
    else:
        file = st.file_uploader("Upload a page", label_visibility="collapsed",
                                type=["jpg","jpeg","png","bmp","tif","tiff","webp","gif","jfif"])
    if file is not None:
        return file, file.file_id, True
    samples = pd.read_csv("raw/samples.csv", index_col="label")
    label = st.selectbox("Try a sample", samples.index)
    name = samples.loc[label, "file"]
    return Path("raw", name), name, False

def load_image(source):
    picture = ImageOps.exif_transpose(Image.open(source))
    if min(picture.size) < 32 or picture.width * picture.height > 40000000:
        raise ValueError("Choose a page with at least 32 pixels per side and up to 40 MP.")
    picture.thumbnail((2500,2500))
    if "A" in picture.getbands() or "transparency" in picture.info:
        rgba = picture.convert("RGBA")
        picture = Image.new("RGB", rgba.size, "white")
        picture.paste(rgba, mask=rgba.getchannel("A"))
    return np.array(picture.convert("RGB"))

def preview(st, img, final, preset, note):
    with st.container(key="preview"):
        st.markdown('<span class="label">02 &nbsp; PAGE PREVIEW</span>', unsafe_allow_html=True)
        left, right = st.columns(2)
        left.markdown("**Original**")
        right.markdown("**Enhanced**")
        left.image(img, width="stretch")
        right.image(final, width="stretch")
        left.caption(f"{img.shape[1]} × {img.shape[0]} px   ·   RGB")
        right.caption(f"{final.shape[1]} × {final.shape[0]} px   ·   {preset}")
        if note:
            st.caption(note)
        png = cv2.imencode(".png", final)[1].tobytes()
        st.download_button("Save enhanced page", png,
                           "enhanced.png","image/png",icon=":material/download:",width="stretch")
    return png

def show_text(st, key, png, result):
    with st.container(key="text"):
        st.markdown('<span class="label">03 &nbsp; EXTRACTED TEXT</span>', unsafe_allow_html=True)
        from io import BytesIO
        from zipfile import ZipFile
        bundle = BytesIO()
        archive = ZipFile(bundle, "w")
        archive.writestr("enhanced.png", png)
        for col, label, output in zip(st.columns(2), ["Original","Enhanced"], result[1:]):
            text, score = output
            col.caption(f"{len(text.split())} words   ·   Confidence {score:.2f} / 100")
            if not text:
                col.warning("No text found. Try another filter or language.")
            edited = col.text_area(label, text, height=240, key=str(key)+label)
            col.download_button("Save "+label.lower()+" text", edited, label+".txt","text/plain")
            archive.writestr(label + ".txt", edited)
        archive.close()
        st.download_button("Download page and both texts", bundle.getvalue(), "PageLab.zip", "application/zip",
                           icon=":material/folder_zip:", width="stretch")

def reader(st):
    controls, canvas = st.columns([1, 2.2], gap="medium")
    with controls, st.container(key="tools"):
        st.markdown('<span class="label">01 &nbsp; INPUT</span>', unsafe_allow_html=True)
        source, name, uploaded = choose_page(st)
        try:
            img = load_image(source)
        except (OSError, ValueError, Image.DecompressionBombError):
            st.error("Use a valid image up to 40 MP with at least 32 pixels per side.")
            return

        photo = name in corners
        languages = {"English":"eng", "Arabic":"ara", "English + Arabic":"eng+ara"}
        lang = languages[st.selectbox("Text language", list(languages))]
        preset = st.selectbox("Page filter", ["Book","Shadows","Adaptive","Grayscale"],
                              index=int(photo or uploaded), key="filter"+name)
        options = ["Auto", "Off", "Sample corners"] if photo else ["Auto", "Off"]
        default = "Sample corners" if photo else "Off"
        if uploaded:
            default = "Auto"
        choice = st.selectbox("Alignment", options, index=options.index(default), key="align"+name)
        align = choice == "Sample corners"
        with st.expander("Fine adjustments"):
            frame = st.checkbox("Trim red book frame", value=name.startswith("B") and not uploaded, disabled=align, key="frame"+name)
            crop = st.slider("Trim each edge (%)", 0, 15, 0 if uploaded or photo else 1, disabled=align or frame, key="crop"+name)
            turns = st.selectbox("Rotate left", [0,90,180,270], index=int(name=="linguistics_thesis_b.jpg"),key="turn"+name)
            tilt = st.slider("Fine rotation", -12.0, 12.0, 0.0, 0.25, key="tilt"+name)
            noise = st.selectbox("Smoothing", ["None","Gaussian","Median"], index=int(photo), key="noise"+name)
            amount = st.slider("Sharpening", 0.0, 1.5, 0.5, 0.1)
        run = st.button("Extract text", type="primary", icon=":material/document_scanner:", width="stretch")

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
        work = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    stages = enhance(work, preset, frame, crop, noise, amount, name if align else "")
    final = stages[-1]
    if choice != "Auto":
        final = np.rot90(final, turns // 90).copy()
    if tilt:
        final = np.array(Image.fromarray(final).rotate(tilt, expand=True, fillcolor=255))
    with canvas:
        png = preview(st, img, final, preset, note)
    key = (name, lang, preset, frame, choice, crop, turns, tilt, noise, amount)
    if run:
        try:
            with st.spinner("Reading the original and enhanced pages..."):
                st.session_state.reading = (key, read_text(img,lang), read_text(final,lang))
        except (OSError,RuntimeError) as error:
            st.error("Check Tesseract and the selected language. " + str(error))
    result = st.session_state.get("reading")
    if result and result[0] == key:
        show_text(st, key, png, result)
    with st.expander("See the processing steps"):
        labels = ["Reading area", "Lighting", "Smoothing", "Sharpening", "Output"]
        stage = st.selectbox("Step",labels)
        image = final if stage == "Output" else stages[labels.index(stage)]
        st.image(image, width="stretch")

def ink_test(st):
    st.subheader("DIBCO 2009 · Ink separation")
    st.caption("Compare each mask with the reference. A higher F1 means better overlap.")
    name = st.selectbox("Printed sample", ["P01","P02","P03","P04","P05"], index=3)
    scan, target = ink_sample(name)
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
    st.caption(f"Confidence covers {len(scores)} scans. Error rates use {len(errors)} checked transcripts.")
    a, b, c = st.columns(3)
    a.metric("Scans", len(scores))
    b.metric("Original confidence", f"{scores.raw_conf.mean():.2f}")
    c.metric("Enhanced confidence", f"{scores.final_conf.mean():.2f}")
    for unit, label in [("char","Character"), ("word","Word")]:
        raw, final = error_rates(errors, unit)
        st.write(f"{label} error rate: {raw:.2%} → {final:.2%}")
    st.caption("Lower error rates are better. Illustrations can add false words. Check both readings.")
    st.download_button("Download edit counts", errors.to_csv(index=False), "errors.csv", "text/csv")
    with st.expander("All 103 scans"):
        st.dataframe(scores, hide_index=True)
    st.subheader("Camera photos")
    st.dataframe(pd.read_csv("raw/camera.csv"), hide_index=True)

def web_app():
    import streamlit as st
    st.set_page_config(page_title="PageLab · Document Studio", layout="wide", page_icon="📖")
    st.html(style + banner)
    view = st.segmented_control("Workspace", ["Studio", "Ink test", "Print pattern", "Results"], default="Studio",
                                label_visibility="collapsed", width="stretch")
    if view == "Ink test":
        ink_test(st)
    elif view == "Print pattern":
        st.subheader("Repeated patterns in print")
        st.write("A narrow filter reduces one pair of peaks in a scanned illustration.")
        name = st.selectbox("Illustration", list(peaks))
        radius = st.slider("Filter width", 2, 12, 6)
        a, b = filter_print(name, radius)
        for col, image, label in zip(st.columns(2), [a, b], ["Original", "Filtered"]):
            peak = peak_view(image, name)
            col.metric(label + " peak magnitude", f"{peak[32,32]:,.0f}")
            col.image(np.clip(peak / 200000, 0, 1), caption="Frequency detail", width=210)
            col.image(image, width="stretch")
        st.caption("The change is subtle. A smaller peak does not prove better OCR.")
        st.download_button("Save filtered crop", cv2.imencode(".png", b)[1].tobytes(), name+".png", "image/png")
    elif view == "Results":
        show_results(st)
    else:
        reader(st)

web_app()

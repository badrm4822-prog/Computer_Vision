# PageLab — Book Page Enhancement and OCR

A computer-vision workflow that enhances scanned and camera-captured pages, then compares OCR before and after processing.

## Final project contents

- `PageLab.ipynb` — full notebook, processing demonstrations, saved evaluation, supplementary SmartDoc examples, and the original PageLab Studio GUI source.
- `app.py` — standalone Streamlit application with the same ivory-and-gold PageLab Studio interface.
- `Report.pdf` — concise technical report using the measured results from the included CSV files.
- `raw/` — 107 primary OCR source images: 103 physically scanned book pages and 4 supplementary camera photos.
- `enhanced/` — 107 corresponding enhanced outputs.
- `results/` — raw and enhanced OCR text for the 107 primary images.
- `references/` — 24 manually verified English reference transcripts used for CER/WER.
- `DIBCO2009/` — five printed benchmark images with ground-truth masks.
- `degradation_examples/` — 12 labelled synthetic stress tests across six degradation types; not counted as real images.
- `smartdoc_examples/` — three real camera-video frames and their three rectified versions, using XML ground-truth corners. These are supplementary geometry demonstrations, not part of the OCR dataset.
- `dataset_inventory.csv`, `DATASET_SOURCES.md`, and `results_manifest.json` — dataset and results documentation.
- `validate_project.py` — consistency validator for counts, saved outputs, metrics, notebook, and app syntax.

## Dataset accounting — keep these groups separate

| Group | Count | Role |
|---|---:|---|
| Physically scanned English book pages | **103** | Main qualifying dataset; meets the 100-page minimum |
| Supplementary camera photographs | **4** | Real-world perspective/lighting examples |
| **Primary OCR sources** | **107** | 103 scans + 4 camera photos |
| Synthetic degradation examples | 12 | Controlled demonstrations only; not real source images |
| DIBCO 2009 pages | 5 | Separate binarization benchmark |
| SmartDoc original video frames | 3 | Supplementary perspective examples; excluded from OCR metrics |

Do not describe the primary dataset as 113 images or 10 camera photos. The files and CSVs included in this package contain 103 scanned pages and 4 camera photos.

## Run the notebook and app

1. Install Python 3.10+ and run `pip install -r requirements.txt`.
2. Install the Tesseract OCR executable separately. English (`eng`) and Arabic (`ara`) language data are supported when installed.
3. Open `PageLab.ipynb` from this project root and run the cells in order. `run_batch = False` is the safe default because the saved outputs and evaluation CSVs are included. Set it to `True` only to regenerate the 107 primary image outputs and OCR text.
4. Run `streamlit run app.py` to launch PageLab Studio.
5. On Streamlit Community Cloud, keep `packages.txt` as system package names only.

## Main measured results

- CER: 2.04% → 1.11%.
- WER: 2.68% → 2.37%.
- Light preset: 0.88% CER / 1.47% WER (exploratory; same 24 references).
- DIBCO mean F1: Otsu 0.9127, Adaptive 0.8201, Clean paper 0.9347.

Run `python validate_project.py` before submission. It checks that all recorded counts and metrics match the included data.

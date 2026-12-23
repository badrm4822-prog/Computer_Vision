# PageLab – Dataset Notes and Sources

## 1. Main dataset already included

| Part | Count | Source / role |
|---|---:|---|
| A book scans | 40 | Internet Archive – *Alice's Adventures in Wonderland* / *Through the Looking-Glass* (1901 edition) |
| B book scans | 63 | Internet Archive – *Alice in Wonderland* (1915 stage play) |
| **Qualifying book-page set** | **103** | Scanned English book pages; alone meets the 100-page minimum |
| Supplementary camera pages | 4 | Matt Zucker, `page_dewarp/example_input`; two cookbook pages and two thesis pages for geometry/lighting examples |
| Total original examples | 107 | 103 qualifying book pages + 4 supplementary camera pages |
| DIBCO 2009 printed benchmark | 5 | Separate binarization benchmark with ground-truth masks; not part of the 107 |
| Halftone/print crops | 2 | Separate frequency-domain demonstration; not part of the 107 |

The 103-page qualifying book corpus is English and alone meets the minimum. The four camera pages are supplementary (two cookbook and two thesis pages). The original 107 images are not synthetically corrupted.

## 2. Supplementary controlled degradation examples

`degradation_examples/` contains 12 generated test images based on the original pages:

- Uneven lighting / soft shadow
- Low contrast
- Gaussian noise
- Salt & Pepper noise
- Periodic / sinusoidal noise
- Perspective distortion

Every item is labelled `synthetic=True` in `degradation_examples/manifest.csv`. These examples are useful for demonstrating and testing the matching filter, but **must not be described as naturally degraded camera captures and must not be counted toward the 100 real-image requirement**.

Recreate them with:

```bash
python create_degradation_samples.py
```

## 3. Recommended additional real book dataset: Book100

Book100 is a real-world book-image benchmark with 100 camera-captured book images and corresponding reference scans. It was designed for book rectification and includes varied capture conditions, lighting and viewing angles.

- Dataset page: https://huggingface.co/datasets/skliu520/Book100
- Official project/code page: https://github.com/Liu-Shaokai/BookNet
- Paper: https://arxiv.org/abs/2601.21938

To avoid downloading the full 1.66 GB dataset, this project includes a small downloader for 10 paired samples (10 camera photos + 10 reference scans):

```bash
python download_book100_subset.py
```

The photos are downloaded to `external/Book100/distorted/` and their reference scans to `external/Book100/scan/`. They are deliberately **not copied into `raw/` automatically**. First inspect the page language and keep only English or Arabic pages for the main OCR dataset. Other language samples may still be useful for visual/geometric testing, but not for English OCR scoring.

**Usage note:** the BookNet project page states that Book100 is released for non-commercial scientific research use. Follow the dataset authors' terms, give attribution, and do not redistribute the downloaded images as a public dataset or use them commercially.

## 4. Recommended geometric/lighting benchmark: WarpDoc

WarpDoc contains 1,020 camera images of documents collected in different scenes and lighting conditions. The authors describe six distortion types: Fold, Curved, Random, Rotating, Incomplete and Perspective.

- Official dataset page: https://sg-vilab.github.io/event/warpdoc/
- Dataset download link is provided on the official page.
- Paper: *Fourier Document Restoration for Robust Document Dewarping and Recognition*, CVPR 2022.

WarpDoc is excellent for testing perspective, curvature and illumination, but it contains scientific papers, magazines and envelopes, so it should be treated as a supplementary document benchmark rather than automatically counted as English/Arabic book pages.

## 5. DIBCO benchmark extensions

The included `DIBCO2009/` folder currently contains five printed samples with ground-truth masks. Additional DIBCO / H-DIBCO editions provide more degraded printed and handwritten documents with reference masks. They are useful for evaluating binarization (F1), but are separate from the book-page OCR corpus.

- DIBCO 2017: https://vc.ee.duth.gr/dibco2017/benchmark/
- H-DIBCO 2018: https://vc.ee.duth.gr/h-dibco2018/benchmark/
- DIBCO 2019: https://vc.ee.duth.gr/dibco2019/
- Collection index: https://huggingface.co/datasets/LutingWang/dibco

## 6. Dataset reporting rule

In the report, always separate these three groups:

1. **Real primary book pages** – count toward the 100-image requirement.
2. **Real external benchmark images** – report their source and use them for the specific task they support (e.g. geometric correction or binarization).
3. **Synthetic degradation examples** – label them as controlled experiments; do not mix them into the real-image count or the main OCR accuracy claim.


## 7. Supplied SmartDoc Challenge 1 video frames

The supplied `sampleDataset.tar.gz` archive contains annotated AVI videos and XML page-corner annotations. Three representative frames (one per video: datasheet, letter, magazine) are included in `smartdoc_examples/`, each paired with a rectified image. The rectification uses the four XML ground-truth corners. These are real camera-video frames used as supplementary geometry demonstrations; they are not counted as book pages, are not included in the primary OCR image count, and are excluded from CER/WER. The archive did not contain an explicit redistribution licence, so check the challenge terms before redistributing extracted frames publicly.

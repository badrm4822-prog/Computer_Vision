# PageLab final update notes

## Corrections and additions

- Preserved the existing PageLab Studio layout and processing pipeline.
- Added three real SmartDoc camera-video frames to the Studio sample picker. The app uses their XML ground-truth corners for known-corner perspective correction.
- Kept SmartDoc frames separate from the main OCR dataset and evaluation.
- Updated the notebook with side-by-side visual evidence, SmartDoc examples, a final measured-results summary, and a data consistency check.
- Updated the report to match the actual project files and saved CSV metrics.
- Corrected the dataset count: 103 scanned book pages + 4 supplementary camera photos = 107 primary OCR sources.
- Added a validator to prevent stale or incorrect dataset counts and metrics from reaching the final report.

## Measured OCR results from included CSV files

| Metric | Raw | Full pipeline | Light preset |
|---|---:|---:|---:|
| CER | 2.04% | 1.11% | 0.88% |
| WER | 2.68% | 2.37% | 1.47% |

The Light preset uses the same 24 reference pages and is exploratory, not a held-out test result.

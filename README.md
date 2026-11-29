# Land Cover Mapping Using Semantic Segmentation

Fontys ICT Semester 3 — Main Challenge.

**Research question:** How accurately can CNN-based semantic segmentation models classify land-cover types, and how well do they generalize to unseen geographical regions?

## Project Overview

This project investigates how deep learning can identify land-cover types in aerial and satellite images. Using the OpenEarthMap dataset, it focuses on semantic segmentation: assigning a class, such as building, road, tree or water, to each pixel in an image.

## Problem

Manually mapping land cover is time-consuming. Automatic classification is also challenging because different surfaces can look similar, while landscapes, lighting and image resolution vary between locations. A model that performs well on familiar regions may struggle in a new geographical area.

## Proposed Solution

The project aims to train and compare CNN-based segmentation models, starting with U-Net, and evaluate their predictions using overall and per-class metrics. Separate geographical regions will be used for training, validation and testing to assess performance on unseen locations.

A simple application is planned to let users upload an aerial image and view its predicted land-cover mask and class percentages.

## Why It Matters

Land-cover information can support environmental research and urban planning, for example by helping identify the distribution of vegetation and built surfaces. This project explores the potential and limitations of automating that analysis, with particular attention to reliability across geographical regions. Its predictions are estimates from an academic prototype, rather than validated planning evidence.

## Current work and notebook order

Iteration 0 is complete. The lightweight U-Net uses 256 x 256 inputs and starts
with 16 channels. Its best saved validation mIoU is 30.81%. Test regions remain
reserved for final evaluation. Optimization is planned; it has not started.

1. `notebooks/01_EDA_loading.ipynb`: dataset analysis.
2. `notebooks/02_data_preprocessing.ipynb`: data checks and saved splits.
3. `notebooks/03_baseline.ipynb`: original baseline development.
4. `notebooks/03_baseline_experiment.ipynb`: baseline training and validation.
5. `notebooks/03_baseline_evaluation.ipynb`: baseline evaluation.

The current plans are `docs/Design Document.docx` and
`docs/Improvements and Optimization Plan.docx`. The earlier ResNet34 proposal
is preserved in [docs/archive/2026-11-25-unet-resnet34-design.md](docs/archive/2026-11-25-unet-resnet34-design.md).
Its settings and notebook names are historical.

### Saved results

Evaluation loads checkpoints from `results/models/fontys_backup/` and CSV tables
from `results/models/`. Keep both locations. The experiment notebook writes to
the root `results/models/` folder, so rerunning it can replace those CSV tables.
Before another run, choose separate output paths and keep its tables with its
checkpoint. Do not mix a new history with an older checkpoint.

The demo notebook and `results/vibecode-test1/` are separate historical work.
Keep their saved outputs. Current demo code uses the shared 256 x 256 loader;
embedded outputs from older runs may show 512 x 512.

## Continue on another Windows PC

Install Git, Python and VS Code with the Python and Jupyter extensions. The source
PC uses Python 3.14.5 and a CPU build of PyTorch; its package versions are recorded
in [docs/environment-local.txt](docs/environment-local.txt). This is an environment
record, not a portable lockfile. `requirements.txt` lists the direct dependencies;
a fresh installation may resolve different versions and must pass the checks below.

Clone the project and create a new environment from PowerShell:

```powershell
git clone https://github.com/jarimbafrancisco-arch/Land-Cover-Segmentation-Mapping.git
cd Land-Cover-Segmentation-Mapping
py -3.14 -m venv .venv
```

Choose the PyTorch build before installing the remaining packages. For a CPU-only
environment:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

For an NVIDIA GPU, use the [official PyTorch installation selector](https://pytorch.org/get-started/locally/)
to choose Windows, Pip and the appropriate CUDA build. Run its command using
`.\.venv\Scripts\python.exe -m pip` so it installs into this environment. The
current notebooks require `torch`; `torchvision` and `torchaudio` are not used.
Then install the remaining dependencies and check the environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Select `.venv\Scripts\python.exe` as the notebook kernel in VS Code. Do not copy
the old `.venv`: recreate it on the destination PC. The synthetic tests do not
require OpenEarthMap and do not start a dataset training run.

### Files to transfer separately

Git contains the notebooks, reusable dataset code and the saved split manifest.
The following local files are deliberately excluded and must be copied separately
if needed:

- `data/OpenEarthMap_wo_xBD/`: original dataset, keeping its region/image/label folders.
- `.pt`/`.pth`/`.ckpt` files in `results/models/` and `checkpoints/`: existing weights. Small CSV result tables are tracked in Git.
- `results/vibecode-test1/`: local experiment evidence and historical backups.
- `AGENTS.md` and `CODEX_PROJECT_BRIEF.md`: local project instructions for Codex.

Copy the extracted dataset to preserve all original files and metadata.
`data/kaggle_baseline.zip` is an older transfer bundle with the 2,687 usable pairs,
not a full copy of the original dataset. Its bundled `dataset.py` uses the old
512 x 512 size; do not replace `src/dataset.py` with it. Keep the versioned
`results/tables/split_manifest.csv`; do not regenerate the geographical splits
just because the computer changed.

Expected layout:

```text
Land-Cover-Segmentation-Mapping/
  data/OpenEarthMap_wo_xBD/<region>/images/*.tif
  data/OpenEarthMap_wo_xBD/<region>/labels/*.tif
  notebooks/03_baseline.ipynb
  src/dataset.py
  results/tables/split_manifest.csv
```

### First notebook checks

The numbered notebooks use paths relative to `notebooks/`. Check `Path.cwd()`
before running them; if the kernel starts in the repository root, run `%cd notebooks`
once. The saved manifest uses Windows paths; Linux/Kaggle requires the path
conversion discussed separately, while the same relative layout works on Windows.

Open `03_baseline.ipynb`, restart its kernel and run only through **Optimizer and
Backpropagation**. Check the batch shapes, finite logits of shape `(1, 8, 256, 256)`
and finite loss. Saved outputs are historical evidence, not a fresh environment
check. Do not use **Run All**: subsequent cells train the model and save a
checkpoint. This original notebook reports training metrics only. Validation
is in `03_baseline_experiment.ipynb`; analysis is in `03_baseline_evaluation.ipynb`.
Keep test regions held out. The synthetic test suite covers the separate
demo and shared preprocessing, not the complete U-Net training workflow.

`vibecode-test1.ipynb` is a separate experimental demonstration. Its current tests
are in `tests/test_vibecode_test1.py`; tests for its retired implementation are
preserved in `tests/archive/` and are not part of test discovery. Running
`tests/run_vibecode_notebook.py` executes that whole experimental notebook,
including its training cells; it is not an environment smoke test.

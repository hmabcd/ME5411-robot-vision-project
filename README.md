# Reading the characters on a microchip label

Group project of **ME5411 Robot Vision and AI** (National University of Singapore, AY2026/27).
An image-processing pipeline isolates the characters on a noisy chip label, and a
convolutional neural network is compared with three classical classifiers that we
implemented ourselves (an SVM with our own SMO solver, an MLP with hand-derived
back-propagation and a self-organising map).

<p align="center"><img src="docs/images/pipeline.gif" width="760" alt="Animation of the processing steps from the original chip image to the recognised characters"></p>

**Highlights**

- Segmentation without assuming equal character spacing: Gaussian-smoothed adaptive
  threshold, morphology and a geometric component filter, then connected-component
  labelling. It yields exactly the ten characters of `HD44780A00` over a wide range of
  threshold settings.
- A synthetic **chip-degradation model** turns the clean training glyphs into
  chip-like characters, both to augment the training set and to build a validation
  set that actually predicts performance on the chip (Spearman ρ = 0.81, against 0.17
  for clean validation accuracy).
- The CNN and the SVM read all ten characters of the chip correctly. With a confidence
  threshold the CNN also rejects `M` and `2` of the first line, which are not classes of
  the training set.
- A sensitivity study of 279 training runs covers input size, padding versus resizing,
  augmentation and the hyperparameters of every method.

## Results

Stratified 75 / 25 split of the 7112-image character dataset (seed 5411). The degraded
test set is the test split passed through the chip-degradation model.

| Method | Test accuracy | Degraded test | Chip line 2 | Chip line 1, with rejection | Training time |
|---|---:|---:|---|---|---:|
| **CNN** (3 conv blocks) | **99.66 %** | **98.31 %** | `HD44780A00` ✔ | `7??` ✔ | 9.7 s (GPU) |
| HOG + SVM (RBF, own SMO) | 99.49 % | 96.63 % | `HD44780A00` ✔ | `787` | 7.8 s + 62 s grid search |
| HOG + MLP (NumPy) | 99.33 % | 96.63 % | `4D44780A00` | `787` | 16.2 s (CPU) |
| HOG + SOM (20 × 20) | 95.33 % | 89.20 % | `H044780A00` | `7H7` | 2.9 s |

`?` marks a rejected character. The correct readings are `HD44780A00` and `7??`
(M and 2 are not dataset classes). The dataset contains pixel-identical duplicates;
without the 416 test images that also occur in the training set the CNN reaches
99.56 % (Section 4.4 of the report).

<p align="center"><img src="docs/images/target_predictions.png" width="760" alt="Classification of the ten chip characters by every method"></p>

## Method

### Part 1 – Image processing (Tasks 1–6)

Contrast stretch, averaging filters, crop of the line, adaptive binarisation,
outlines and segmentation, each shown on the chip image:

<p align="center"><img src="docs/images/flow_tasks_1_to_6.png" width="700" alt="Flow chart of Tasks 1 to 6 with the result of every step"></p>

### Part 2 – Character classification (Task 7)

<p align="center"><img src="docs/images/flow_task7_pipeline.png" width="700" alt="Task 7 data flow"></p>

The dataset glyphs are clean printed fonts, while the chip characters are bright,
dotted and noisy. The degradation model renders each training glyph as a chip-like
character and normalises it exactly like the chip characters, without using any
pixel of the chip image:

<p align="center"><img src="docs/images/degradation_steps.png" width="700" alt="Chip-degradation model applied to a training glyph"></p>

| CNN (Subtask 7-1) | SVM with our own SMO solver (Subtask 7-2) |
|---|---|
| <img src="docs/images/cnn_architecture.png" alt="CNN architecture"> | <img src="docs/images/svm_smo_flow.png" alt="SMO flow chart and toy example"> |

### Which validation score predicts the chip?

Clean validation and test accuracies are compressed into 98–100 % and say little about
the chip; accuracy on the degraded validation set ranks the 117 tested configurations in
the order of their success on the chip:

<p align="center"><img src="docs/images/sens_proxy.png" width="700" alt="Spearman correlation of three validation scores with the characters read correctly"></p>

More figures are in [`docs/images/`](docs/images), all numbers in [`results/`](results),
and the full write-up in the [report](report/ME5411_report.pdf).

## Quick start

Tested on Windows 11 with Python 3.8.10, NumPy 1.24.4 and PyTorch 2.4.1.

```bash
python -m pip install -r requirements.txt
# NVIDIA GPU (CUDA 12.4 driver or newer):
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
# or CPU only:
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
```

Conda users can run `conda env create -f environment.yml` instead.

### Data

The course data is **not included** in this repository. Put the unzipped
`dataset_2026.zip` from the course page into `dataset_2026/`:

```text
dataset_2026/
├── 0/  4/  7/  8/  A/  D/  H/    # 1016 PNG glyphs per class, 128 × 128
└── Test_Image_2026.bmp           # the chip image (990 × 367)
```

### Demo with the pretrained models

Only the chip image is needed; the trained CNN, SVM, MLP and SOM are in
[`pretrained/`](pretrained):

```bash
python demo.py --image dataset_2026/Test_Image_2026.bmp --gif
```

```text
method    line 2        line 1 (? = rejected)
CNN       HD44780A00    7??
HOG+SVM   HD44780A00    787
HOG+MLP   4D44780A00    787
HOG+SOM   H044780A00    7H7
```

The figures of every step, the readings of both lines and the animation above are
written to `demo_output/`.

### Full pipeline

```bash
python run_all.py --data-root dataset_2026      # Tasks 1-7, about 3 min on a laptop GPU, 4 min on the CPU
python image_pipeline.py --show                 # Tasks 1-6 only, displays every step on screen
python sensitivity.py                           # sensitivity study, 279 training runs, about 15 min
python verify_svm.py                            # compares our SMO solver with scikit-learn (needs scikit-learn)
```

`run_all.py` reproduces the numbers above exactly on the same machine; on another GPU
or on the CPU the CNN results can differ in the second decimal place (on our CPU:
99.72 % test, same chip readings). Results go to `outputs/`.

The report figures are drawn by `pipeline_figures.py` / `flowcharts.py` (the CNN
diagram additionally needs pdflatex and PyMuPDF) and `report_figures.py`.

## Repository structure

| Path | Content |
|---|---|
| `run_all.py` | Runs Tasks 1–6, trains and evaluates all classifiers, reads both chip lines |
| `image_pipeline.py` | Tasks 1–6: contrast stretch, averaging filters, adaptive threshold, component filter, outlines, labelling |
| `preprocess.py` | Input framing and offline augmentation, including the chip-degradation model |
| `models.py` | CNN, HOG descriptor, RBF kernel, SMO solver, one-vs-rest SVM, NumPy MLP, SOM |
| `train_compare.py` | Data split, training, SVM model selection, evaluation, confusion matrices |
| `predict_chip.py` | Reads both chip lines with every model, rejection of unknown characters |
| `sensitivity.py` | One-factor-at-a-time sensitivity study and threshold study |
| `verify_svm.py` | Checks our SVM against scikit-learn |
| `demo.py` | Demo with the pretrained models |
| `pipeline_figures.py`, `flowcharts.py`, `report_figures.py` | Figures of the report |
| `pretrained/` | Trained CNN (`cnn.pt`), SVM / MLP / SOM (`hog_classifiers.pkl`), rejection thresholds |
| `results/` | Metrics, chip readings, data split and the complete sensitivity results of our run |
| `docs/images/` | Figures used in this README |
| `report/ME5411_report.pdf` | Project report (41 pages) |
| `third_party/PlotNeuralNet/` | TikZ layer styles for the CNN diagram (MIT licence) |

## Team

ME5411 Group 13: HE Chenyu, LIU Zijun, YAN Haoming, ZHAO Kefan.

## Acknowledgements

Project brief and data: ME5411 Robot Vision and AI, National University of Singapore.
The image-processing operators, HOG, SMO solver, one-vs-rest SVM, MLP, SOM, degradation
model and CNN training loop are our own; NumPy, SciPy, Pillow, PyTorch and Matplotlib
provide array operations, convolution, image I/O, network layers and plotting.
scikit-learn is used only in `verify_svm.py`. The CNN diagram uses the TikZ styles of
[PlotNeuralNet](https://github.com/HarisIqbal88/PlotNeuralNet) (MIT licence).

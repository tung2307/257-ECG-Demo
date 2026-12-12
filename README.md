# ECG-Based Atrial Fibrillation Detection

**CMPE 257 — Machine Learning | San José State University**

An end-to-end machine learning project for classifying single-lead electrocardiogram (ECG) recordings using three models:

- Random Forest (traditional ML baseline)
- CNN + Transformer (deep learning baseline)
- CTRhythm (research paper implementation)

The project evaluates classification performance and provides an interactive web interface for ECG analysis.

**Team Members:** Tung Nguyen, Angie Do, Neel Patel

**Live Demo:** https://257-ecg-demo.vercel.app/

## Contents

1. [Research Objective](#research-objective)
2. [Reference Paper](#reference-paper)
3. [Model Architectures](#model-architectures)
4. [Repository Structure](#repository-structure)
5. [Quick Start](#quick-start)
6. [Reproducing the Experiments](#reproducing-the-experiments)
7. [Running the Demo Locally](#running-the-demo-locally)
8. [Experimental Results](#experimental-results)
9. [Reproducing Evaluation Metrics](#reproducing-evaluation-metrics)
10. [Troubleshooting](#troubleshooting)
11. [Limitations](#limitations)

## Research Objective

Atrial Fibrillation (AFib) is a cardiac rhythm abnormality characterized by irregular electrical activity.

Our goal is to compare traditional machine learning and deep learning approaches for classifying ECG recordings into four categories:

| Class  | Description                    |
| ------ | ------------------------------ |
| Normal | Normal heart rhythm            |
| AFib   | Atrial fibrillation            |
| Other  | Other cardiac rhythms          |
| Noisy  | Unclear or noisy ECG recording |

The research investigates whether combining convolutional feature extraction with Transformer-based temporal modeling improves classification performance.

## Reference Paper

Liang et al. (2024).

_CTRhythm: Accurate Atrial Fibrillation Detection from Single-Lead ECG by Convolutional Neural Network and Transformer Integration._

IEEE International Conference on Bioinformatics and Biomedicine (BIBM).

Paper: https://doi.org/10.1109/BIBM62325.2024.10822563

Official Implementation:
https://github.com/labxscut/CTRhythm

## Model Architectures

### Random Forest

A conventional supervised learning baseline using engineered ECG features.

### CNN + Transformer

A hybrid deep learning architecture combining:

1. CNN layers for local signal feature extraction.
2. Transformer layers for temporal relationships.
3. Classification layers for ECG rhythm prediction.

### CTRhythm

The paper-based architecture integrates CNN feature extraction and Transformer encoders to model both local and long-range ECG characteristics.

The deployed CTRhythm checkpoint uses Fold 1 validation results.

## Repository Structure

```text
257-ECG-Demo/
├── api/                        # FastAPI backend and trained model checkpoints
│   ├── main.py
│   ├── models/                 # Checkpoints loaded by the demo
│   └── requirements.txt
├── web/                        # Next.js frontend
├── data_preprocessing/
│   ├── CMPE_257.ipynb          # Data exploration and preprocessing
│   └── CMPE_257_Model.ipynb    # Preprocessing + model training and evaluation (run this one)
├── data/
│   ├── training2017.zip        # PhysioNet/CinC 2017 training set (unzip it, see Step 2)
│   └── raw/
│       └── training2017/       # Created when you unzip the dataset
├── outputs/                    # Created by the notebooks (not committed)
├── configs/                    # Experiment settings
├── docs/                       # Research documentation
├── scripts/                    # Evaluation utilities
├── tests/                      # Automated tests
├── .github/workflows/          # Continuous integration
└── README.md
```

## Quick Start

| I want to...                         | Go to                                                       |
| ------------------------------------ | ----------------------------------------------------------- |
| Train the models and see the results | [Reproducing the Experiments](#reproducing-the-experiments) |
| Run the web demo on my computer      | [Running the Demo Locally](#running-the-demo-locally)       |
| Use the demo without installing      | https://257-ecg-demo.vercel.app/                            |

## Reproducing the Experiments

The notebook `data_preprocessing/CMPE_257_Model.ipynb` runs the full pipeline from start to finish:

1. Load and check the dataset.
2. Preprocess each ECG: resample from 300 Hz to 150 Hz, z-score normalize, and pad or truncate to 60 seconds (9,000 samples).
3. Make a stratified 5-fold split (seed 42) and use Fold 1 for validation.
4. Train and evaluate the Random Forest, the 1D CNN baselines, the CNN embeddings + Random Forest model, and the CNN + Transformer.

The notebook `data_preprocessing/CMPE_257.ipynb` contains only the data exploration and preprocessing steps. You do not need to run it before the model notebook.

### Requirements

- Python 3.13 (the notebook was last run with Python 3.13 and scikit-learn 1.7.2)
- Free disk space for the PhysioNet ZIP file, plus about 0.5 GB for the files the notebook creates
- A GPU is optional. The notebook uses CUDA or Apple Silicon (MPS) if available, and otherwise the CPU. Training on a CPU is much slower.

### Step 1: Clone the repository

```bash
git clone https://github.com/tung2307/257-ECG-Demo.git
cd 257-ECG-Demo
```

### Step 2: Get the dataset

The project uses the **PhysioNet/Computing in Cardiology Challenge 2017** training set (8,528 single-lead ECG recordings).

The dataset is included in this repository as `data/training2017.zip`. Unzip it into `data/raw/`.

macOS / Linux:

```bash
unzip data/training2017.zip -d data/raw/
```

Windows (PowerShell):

```powershell
Expand-Archive data\training2017.zip -DestinationPath data\raw
```

You can also download the dataset from PhysioNet instead:

1. Open https://physionet.org/content/challenge-2017/1.0.0/
2. Click **Download the ZIP file** and unzip it.
3. Copy the `training2017` folder from the unzipped files to `data/raw/` in this repository.

When you are done, the folder must look like this:

```text
data/raw/training2017/
├── A00001.hea
├── A00001.mat
├── ...
├── REFERENCE.csv
└── REFERENCE-original.csv
```

To keep the dataset in a different location, set the `ECG_DATA_DIR` environment variable to that folder before you start Jupyter:

```bash
export ECG_DATA_DIR="/path/to/training2017"        # macOS / Linux
```

```powershell
$env:ECG_DATA_DIR = "C:\path\to\training2017"       # Windows PowerShell
```

### Step 3: Create a Python environment

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install numpy pandas scipy matplotlib scikit-learn torch jupyter
```

Use a separate environment from the demo backend. The backend pins `scikit-learn==1.7.2` to load the saved Random Forest checkpoint.

### Step 4: Run the notebook

```bash
jupyter notebook data_preprocessing/CMPE_257_Model.ipynb
```

In Jupyter, select **Run > Run All Cells**.

The first code cell prints the data folder check. Make sure it shows:

```text
Folder exists: True
MAT files: 8528
HEA files: 8528
REFERENCE.csv exists: True
```

If it shows `False` or `0`, see [Troubleshooting](#troubleshooting).

### Step 5: Find the results

The notebook prints the metrics, classification reports, confusion matrices, and training curves for each model. The last cell prints a summary table of all models.

The notebook writes these files to `outputs/` in the repository root:

| File                      | Contents                                       |
| ------------------------- | ---------------------------------------------- |
| `ecg_quality_results.csv` | Signal quality check for every recording       |
| `X.npy`                   | Preprocessed signals, 8,528 × 9,000 (~300 MB)  |
| `y.npy`                   | Class labels                                   |
| `record_ids.npy`          | Recording IDs in the same order as `X` and `y` |
| `ecg_cnn_best.pth`        | Best 1D CNN checkpoint                         |

Do not commit `outputs/`. `X.npy` is larger than GitHub's 100 MB file limit.

### Note on repeated runs

The fold split and the scikit-learn models use seed 42. The PyTorch models do not set a seed, so the neural network results can change slightly between runs. In our two runs, the CNN + Transformer CinC F1 differed by about 0.013.

## Running the Demo Locally

The demo has two parts: a FastAPI backend (`api/`) and a Next.js frontend (`web/`). Run each one in its own terminal.

### Requirements

- Python 3.12
- Node.js 22 and npm
- Optional: an OpenAI API key for the AI-assisted summary. All model predictions work without it.

### Backend

From the repository root:

```bash
cd api
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install torch
```

Optional: to turn on the AI-assisted summary, create the file `api/.env`:

```env
OPENAI_API_KEY=your-key-here
```

Do not commit `api/.env`. It is listed in `.gitignore`.

Start the backend:

```bash
uvicorn main:app --reload
```

Backend URL: http://localhost:8000

The model checkpoints in `api/models/` are already in the repository. The backend loads them when it starts.

### Frontend

Open a second terminal. From the repository root:

```bash
cd web
npm ci
```

Create the file `web/.env.local`:

```env
ECG_API_URL=http://127.0.0.1:8000
```

Start the frontend:

```bash
npm run dev
```

Open http://localhost:3000

### Try it

1. Open the **Analyze** page.
2. Upload one or more ECG recordings in `.mat` or `.csv` format. You can use any `.mat` file from `data/raw/training2017/`, for example `A00001.mat`.
3. Compare the predictions of the three models.

## Experimental Results

| Model             | Accuracy | Macro F1 | AFib Recall | AFib F1 |
| ----------------- | -------: | -------: | ----------: | ------: |
| Random Forest     |   0.5955 |   0.2505 |        0.00 |    0.00 |
| CNN + Transformer |   0.8535 |   0.7963 |        0.76 |    0.78 |
| CTRhythm (Fold 1) |   0.8658 |   0.7709 |         N/A |  0.8121 |

Macro F1 represents the unweighted average across all four classes.

The reported CTRhythm Fold 1 paper-style F1 score is 0.8427, excluding the Noisy class.

See `docs/RESULTS.md` for additional interpretation and limitations.

## Technology Stack

| Component           | Technology                        |
| ------------------- | --------------------------------- |
| Machine Learning    | PyTorch, Scikit-learn             |
| Backend             | Python, FastAPI                   |
| Frontend            | Next.js, TypeScript, Tailwind CSS |
| Frontend Deployment | Vercel                            |
| Backend Deployment  | Render                            |

## Reproducing Evaluation Metrics

Install the evaluation dependencies:

```bash
pip install scikit-learn pytest
```

Create a CSV file of validation predictions with these columns:

```text
true_label,pred_label
```

Then run:

```bash
python scripts/evaluate_predictions.py \
  --input results/predictions.csv \
  --output results/evaluation.json
```

The script produces accuracy, macro F1, AFib recall, AFib F1, paper-style F1, and a confusion matrix.

To run the automated tests:

```bash
python -m pytest tests -v
```

## Troubleshooting

| Problem                                                  | Solution                                                                                                                                                                          |
| -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The notebook shows `Folder exists: False` or `0` files   | Make sure the `.mat` files are directly in `data/raw/training2017/`, not in a subfolder. Or set `ECG_DATA_DIR` to the folder that contains `REFERENCE.csv`, then restart Jupyter. |
| `FileNotFoundError: REFERENCE-original.csv`              | Copy the complete `training2017` folder from the PhysioNet ZIP file. It contains both label files.                                                                                |
| The notebook stops with an out-of-memory error           | Close other programs. The preprocessed data needs about 300 MB, and training needs more.                                                                                          |
| The backend cannot load `ecg_random_forest.pkl`          | Install the pinned version: `pip install scikit-learn==1.7.2` in the backend environment.                                                                                         |
| The backend shows `OPENAI_API_KEY is not configured`     | This affects only the AI-assisted summary. Add the key to `api/.env`, or ignore the message.                                                                                      |
| The frontend cannot reach the backend                    | Make sure the backend is running and `web/.env.local` contains `ECG_API_URL=http://127.0.0.1:8000`. Restart `npm run dev` after you change the file.                              |

## Documentation

- `docs/EXPERIMENTS.md` — Experimental methodology
- `docs/RESULTS.md` — Model comparison and findings
- `configs/experiment_plan.yaml` — Experiment configuration
- `scripts/evaluate_predictions.py` — Evaluation implementation
- `data_preprocessing/CMPE_257_Model.ipynb` — Full training and evaluation pipeline

## Limitations

- Model predictions are for research and educational purposes.
- The system is not validated as a clinical diagnostic device.
- CTRhythm results are from a selected Fold 1 checkpoint, while the reference paper uses five-fold cross-validation.
- The PyTorch training runs do not set a random seed, so neural network results can vary slightly between runs.
- Model confidence is not equivalent to clinical certainty.

## License and Attribution

This project was developed for CMPE 257 at San José State University.

CTRhythm is based on the referenced IEEE BIBM 2024 publication. Original research and implementation remain attributed to their respective authors.

The PhysioNet/CinC Challenge 2017 dataset is provided by PhysioNet: https://physionet.org/content/challenge-2017/1.0.0/

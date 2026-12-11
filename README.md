# Application of Machine Learning in Gravitational Lens Modeling

A pipeline for generating mock gravitational lens data and training neural networks to constrain the Hubble Constant ($H_0$).

## Project Overview

This project develops a machine learning approach to gravitational lens modeling, with the goal of determining the Hubble Constant. The workflow consists of three main phases:

1. **Mock Lens Generation**: Create realistic training data using gravitational lensing physics
2. **Neural Network Training**: Train models to predict lens parameters from observable features
3. **Hubble Constant Estimation**: Apply trained models to real lens systems to constrain H₀

## Scientific Motivation

Gravitational lens time delays provide one of the most direct methods for measuring $H_0$, but traditional modeling approaches are computationally inefficient. This project explores machine learning as a faster, more scalable alternative for extracting cosmological parameters from lensed systems.

## Project Structure

| Folder / File | Description |
|---------------|-------------|
| **Notebooks/** | Jupyter notebooks for analysis, testing, and learning |
| &nbsp;&nbsp;&nbsp;`lensingBasics.ipynb` | Educational introduction to gravitational lensing concepts |
| &nbsp;&nbsp;&nbsp;`MockLensTests.ipynb` | Validates the dictionary structure and functionality of generated mock lenses |
| &nbsp;&nbsp;&nbsp;`analysis.ipynb` | Analyzes mock lens data (distributions, correlations, etc.) |
| &nbsp;&nbsp;&nbsp;`corner_plot_analysis.ipynb` | Creates corner plots to visualize parameter correlations |
| &nbsp;&nbsp;&nbsp;`timedelays.ipynb` | Explores time delay calculations and their relation to $H_0$ |
| &nbsp;&nbsp;&nbsp;`toy_model.ipynb` | Simple toy model for testing machine learning concepts before scaling up |
| &nbsp;&nbsp;&nbsp;`analysis_v2.ipynb` | Trains the doubles and quads networks on the new data, then analyzes the residuals and the $H_0$ result |
| &nbsp;&nbsp;&nbsp;`view_mock_lenses.ipynb` | Plots the generated mock lenses: image and source positions, single lenses with pygravlens, a gallery, and corner plots |
| **Scripts/** | Python scripts for data generation, combination, and modeling |
| &nbsp;&nbsp;&nbsp;`pygravlens.py` | Core gravitational lensing software (Dr. Keeton’s code) – provides lens plane and lens model classes, deflection calculations, image finding, etc. |
| &nbsp;&nbsp;&nbsp;`gen_lenses.py` | Generates the mock lenses with pygravlens. One mock lens is one random lens plus one random source. Saves the doubles and quads as `.npz` files. On Amarel, it uses `SLURM_ARRAY_TASK_ID` like before. |
| &nbsp;&nbsp;&nbsp;`lensdata.py` | Combines the output files from Amarel, loads the data, splits it into train/validation/test, builds the network inputs and targets, and rescales them. |
| &nbsp;&nbsp;&nbsp;`lens_torch.py` | PyTorch network (plain sequential by default), training loop, predictions, and evaluation in physical units. |
| &nbsp;&nbsp;&nbsp;`train.py` | Trains one network (doubles or quads) from the command line. Saves the model, metrics, and test predictions. |
| &nbsp;&nbsp;&nbsp;`selfcheck.py` | Checks a combined data file (time delays, deflections, time delay equation, splits) before training. |
| **old_scripts/** | Scripts from the previous pipeline. Replaced by the scripts above. |
| &nbsp;&nbsp;&nbsp;`constants.py` | Configuration parameters and constants used across scripts: number of mock lenses, distributions for ellipticity/shear, Einstein radii, redshifts, and pre‑computed arrays for lens and source positions. |
| &nbsp;&nbsp;&nbsp;`generateMockLens.py` | Main generation script. Produces mock lenses (shear‑only, ellipticity‑only, and combined) and saves them as NumPy arrays. On Amarel, it uses `SLURM_ARRAY_TASK_ID` to parallelize output. |
| &nbsp;&nbsp;&nbsp;`combineMockLens.py` | Combines the parallelized output files from Amarel (e.g., `valShear_*.npy`) into single arrays (`valShear.npy`, etc.) saved in `combined_arrays/`. |
| &nbsp;&nbsp;&nbsp;`extract_data.py` | Extracts and normalizes features from the mock lens dictionaries for neural network input. Separate functions for singles, doubles, and quads, each returning input/output arrays and fitted scalers. |
| &nbsp;&nbsp;&nbsp;`normalize_test_data.py` | Uses the scalers fitted during extraction to normalize new (test) data. Provides functions for singles, doubles, and quads to ensure consistent preprocessing. |
| **AmarelOutput/** | Output folder created by `generateMockLens.py` on the cluster. Contains parallelized arrays (e.g., `valShear_0.npy`, `valShear_1.npy`, …). |
| **combined_arrays/** | Output folder created by `combineMockLens.py` after merging the parallelized arrays. Contains the final datasets: `valShear.npy`, `valEllip.npy`, `valBoth.npy`. |
| **local_gen_test/** | Small local test folder used to verify `generateMockLens.py` produces the expected output. Contains test arrays generated during development. |
| **data/** | Output of small local runs. `raw/` holds the files written by `gen_lenses.py`. |
| **runs/** | Trained networks and metrics saved by `train.py` and `analysis_v2.ipynb`. |
| **requirements.txt** | List of required Python libraries; install with `pip install -r requirements.txt`. Includes scientific packages (NumPy, SciPy, astropy, matplotlib, etc.) and PyTorch. |
| **Honors in Astronomy Project Outline.pdf** | Project proposal and documentation from September 2024 to present (originally for undergraduate honors, now continued as a post‑baccalaureate researcher). |
| **README.md** | This file. |

## Project Pipeline

### Phase 1: Data Generation (Completed)
- **Input**: Cosmological parameters, lens/source redshifts, mass distributions
- **Process**: Physical lens modeling using `pygravlens.py`
- **Output**: Mock lens systems with known parameters (our training data for ML model)

### Phase 2: Machine Learning Training (Current)
- **Input**: Mock lens data (image positions, magnifications, time delays)
- **Process**: Neural network training to learn parameter → observables mapping
- **Output**: Trained models that can predict parameters from observables

### Phase 3: Hubble Constant Application (Future)
- **Input**: Real lens systems (e.g., from H0LiCOW, TDCOSMO)
- **Process**: Apply trained ML models to infer $H_0$
- **Output**: Hubble Constant constraints with uncertainty estimates

## New Pipeline (PyTorch)

The mock lenses are now generated, stored, and used by `gen_lenses.py`, `lensdata.py`, `lens_torch.py`, `train.py`, and `selfcheck.py`. `pygravlens.py` is unchanged.

```
gen_lenses.py  ->  lensdata.py combine  ->  selfcheck.py  ->  train.py / analysis_v2.ipynb
```

1. `gen_lenses.py` generates the mock lenses with pygravlens and writes one `.npz` file per run.
2. `lensdata.py combine` merges those files into one `.npz`.
3. `selfcheck.py` checks the merged file.
4. `train.py` (or `analysis_v2.ipynb`) trains one network for doubles and one for quads.
5. `view_mock_lenses.ipynb` plots the mock lenses.

### Network
- **Input**: image positions, time delays (the first one is always 0 and is dropped), $z_{lens}$ and $z_{source}$. 7 numbers for doubles, 13 for quads.
- **Output**: lens potential and deflection at each image, and $D_t$ in Gpc. 7 numbers for doubles, 13 for quads.
- $D_t$ is proportional to $1/h$, so the fractional error in $D_t$ is the fractional error in $H_0$.

## Requirements

### Core Dependencies
- Python 3.13.12
- Scientific Libraries (see `requirements.txt`)
- jupyter (for analysis notebooks)

### ML Dependencies
- pytorch (`lens_torch.py`, `train.py`)
- pandas

### Lens Modeling Implementation
- `pygravlens.py` - Dr. Keeton's gravlens software

## Quick Start

### 1. Generate Training Data
```bash
# Generate mock lenses for ML training
python generateMockLenses.py
```

### 2. Analyze Data Properties
```
jupyter notebook analysis.ipynb
```

### 3. Validate Data Structure
```
jupyter notebook MockLensTests.ipynb
```

## Quick Start (New Pipeline)

Run these from `Scripts/`.

### 1. Generate Mock Lenses
```
python gen_lenses.py --model sie_shear --n-mock 500 --out ../data/raw
```
`--model` is `sis_shear`, `sie`, or `sie_shear` (the old shear only, ellipticity only, and both). `--n-mock` is the number of mock lenses. `--workers N` uses N CPU cores. On Amarel, run it as a SLURM job array, each task writes its own file.

### 2. Combine
```
mkdir ../data/combined
python lensdata.py combine ../data/raw ../data/combined/sie_shear.npz
```

### 3. Check the Data
```
python selfcheck.py ../data/combined/sie_shear.npz
```

### 4. Train
```
python train.py --data ../data/combined/sie_shear.npz --n-img 2 --out ../runs/double
python train.py --data ../data/combined/sie_shear.npz --n-img 4 --out ../runs/quad
```
`--n-img 2` is doubles and `--n-img 4` is quads. `analysis_v2.ipynb` does the same training and the analysis.

## Features (Network Input)
```
{
    'img': array,          # Image positions [RA, Dec] × N_images
    'mu': array,           # Magnifications for each image
    'time': array,         # Relative time delays
    # Derived features: image separation, magnification ratios, etc.
}
```

## Labels (Network Targets)
```
{
    'ellipc': float,       # Ellipticity component 1
    'ellips': float,       # Ellipticity component 2  
    'gammc': float,        # External shear component 1
    'gamms': float,        # External shear component 2
    'einrad': float,       # Einstein radius
    'zLens': float,        # Lens redshift
    'zSrc': float,         # Source redshift
    # H₀ is derived from these parameters + time delays
}
```

## Data File (`.npz`)

A `.npz` is a zip of named arrays. Names ending in `2` are doubles and names ending in `4` are quads.

| Name | Shape | Contents |
|------|-------|----------|
| `x2`, `x4` | (N, n, 2) | Image positions (arcsec) |
| `dt2`, `dt4` | (N, n) | Time delays in days. The first column is always 0. |
| `mu2`, `mu4` | (N, n) | Magnifications |
| `phi2`, `phi4` | (N, n) | Lens potential at each image (arcsec$^2$) |
| `alpha2`, `alpha4` | (N, n, 2) | Deflection at each image (arcsec) |
| `par2`, `par4` | (N, 14) | b, eta, e, ec, es, gam, gc, gs, zl, zs, h, Dt_Gpc, beta_x, beta_y |
| `mockid2`, `mockid4` | (N,) | ID of the mock lens each row came from, used for the train/validation/test split |

## Notes
- One mock lens is one random lens and one random source. `--n-mock` counts mock lenses, but only the ones with 2 or 4 images are saved. For example, 3000 mock lenses gave 1416 doubles and 49 quads.
- Single image lenses are not saved. One image has no time delay.
- Sources that give 3 or 5 images are dropped. The number is printed when `gen_lenses.py` finishes.
- $h$ is drawn for each mock lens (0.5 to 0.9). With a fixed cosmology, $D_t$ would only depend on the redshifts.
- Doubles and quads are kept in separate arrays, so nothing is padded.
- The new `.npz` files cannot be read by the old notebooks, which expect the dictionary `.npy` files.
- Off by default: `--sources-per-lens K` and `--src-density` (several sources behind each mock lens), `--source-sampling image_plane` (the original way of picking the source), `--augment` (rotation and mirroring), `--phys-weight` (physics loss), and `--arch resmlp` or `--arch wide`.

## Research Context
This work contributes to the Hubble tension. Machine learning approaches could help resolve systematic uncertainties in lens modeling.

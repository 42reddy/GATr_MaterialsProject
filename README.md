# GATr for Materials

An E(3) equivariant Geometric Algebra Transformer (GATr) that predicts the formation energy of crystals from the Materials Project, with experiments in crystal generation.

## Overview

Predicts formation energy per atom from a crystal's atoms and their 3D positions. Rotating, shifting or mirroring the crystal does not change the prediction.

## Project structure

```
gatr/             model layers, geometric algebra helpers, flow matching
data_pipelines/   download and preprocess datasets
training/         pretraining, evaluation, flow training, visualization
na_electrolyte/   fine-tuning DiffCSP on Na-ion electrolytes
tests/            equivariance tests
docs/             notes and plans
scratch/          one-off scripts
data/             datasets (not in git)
checkpoints/      model weights (not in git)
results/          predictions and plots (not in git)
```

## How to run

Run everything from the project root. Install the dependencies with `pip install -r requirements.txt`, and set your Materials Project API key with `export MP_API_KEY=your_key`. Download the dataset with `python -m data_pipelines.mp_data`, which writes `data/mp_data.pt`. Then train the model with `python -m training.pretraining`, which saves its weights to `checkpoints/`, and score it on the validation split with `python -m training.evaluation`. To check that the model is equivariant, run `python -m tests.test_equivariance`; it needs no data or weights. Run the pretraining step on Linux or Kaggle, since it currently crashes on macOS.

## Method

- **Input:** each atom is represented on a 16 dim vector in projective geometric algebra, plus 7 chemical features (atomic number, electronegativity, radii, etc).
- **Model:** 2 GATr blocks with distance aware attention, mean pooling and a small MLP. About 200k parameters.
- **Training:** 12 epochs on about 126k Materials Project crystals (90/10 split), using Adam and MSE loss.

## Results

Formation energy on 14,041 validation crystals:

| MAE (eV/atom) | RMSE (eV/atom) | R² |
|---|---|---|
| 0.119 | 0.211 | 0.961 |

The best checkpoint was picked on this same split, so these are validation scores, not test scores.

## References

- [Geometric Algebra Transformer](https://arxiv.org/abs/2305.18415) (Brehmer et al., 2023)
- [DiffCSP](https://github.com/jiaor17/DiffCSP) (Jiao et al., 2023)
- [Materials Project](https://materialsproject.org)

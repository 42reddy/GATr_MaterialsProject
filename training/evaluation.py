"""Score the model from pretraining.py on its 10 % validation split.

    python -m training.evaluation

Needs data/mp_data.pt, checkpoints/full_model.pt and checkpoints/mp_y_stats.pt. The split repeats
pretraining.py (seed 42, last 10 %), so mp_data.pt must be the file that was trained on.
That split also picked the best checkpoint: report these as validation scores.

Writes results/val_predictions.npz (true and predicted formation energy, eV/atom).
"""
import os
import random

import numpy as np
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from gatr.GATr import GATrModel
from gatr.pga import upgrade_graphs

data = upgrade_graphs(torch.load('data/mp_data.pt', weights_only=False))
random.seed(42)
random.shuffle(data)
cut = int(len(data) * 0.9)
train_data, val_data = data[:cut], data[cut:]

stats = torch.load('checkpoints/mp_y_stats.pt', map_location='cpu', weights_only=False)
train_mean = torch.stack([d.y.reshape(-1) for d in train_data]).mean().item()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = GATrModel(mv_channels=32, scalar_channels=48, n_heads=8, n_layers=2, n_tasks=1)  # as trained
model.load_state_dict(torch.load('checkpoints/full_model.pt', map_location='cpu', weights_only=True))
model.to(device).eval()

preds = []
with torch.no_grad():
    for batch in tqdm(DataLoader(val_data, batch_size=64), desc='Evaluating'):
        batch = batch.to(device)
        preds.append(model(batch.node_mvs, batch.x, batch.batch).cpu())

pred = (torch.cat(preds) * stats['std'] + stats['mean']).reshape(-1).numpy()
true = np.array([float(d.y.reshape(-1)[0]) for d in val_data])
error = pred - true

os.makedirs('results', exist_ok=True)
np.savez('results/val_predictions.npz', true=true, pred=pred)
print(f"Validation crystals: {len(true):,}")
print(f"MAE  {np.abs(error).mean():.3f} eV/atom  (guessing the training mean: {np.abs(true - train_mean).mean():.3f})")
print(f"RMSE {np.sqrt((error ** 2).mean()):.3f} eV/atom")
print(f"R2   {1 - (error ** 2).sum() / ((true - true.mean()) ** 2).sum():.3f}")

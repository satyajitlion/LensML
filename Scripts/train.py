"""
===============================================================================
train.py   --   STEP 4: TRAIN ONE NETWORK FROM THE COMMAND LINE
===============================================================================

WHAT THIS SCRIPT DOES (in plain words)
--------------------------------------
Trains ONE neural network (either the doubles network or the quads network),
grades it on data it has never seen, and saves everything to a folder.
It is the command-line alternative to training inside analysis_v2.ipynb, and is
the better choice for long jobs on Amarel.

HOW TO RUN IT
-------------
    python train.py --data combined_arrays/sie_shear.npz --n-img 4 --out runs/quad
    python train.py --data combined_arrays/sie_shear.npz --n-img 2 --out runs/double
    Quick smoke test (does everything, in seconds):
    python train.py --data data/test_combined.npz --n-img 2 --out data/smoke --epochs 5

    --n-img 2 trains on DOUBLES, --n-img 4 on QUADS. I run it once for each.
    All the other options have sensible defaults (python train.py --help lists them).

WHAT IT DOES, STEP BY STEP
--------------------------
    1. read the data file, keep only lenses with the requested number of images
    2. split into train / validation / test by mock lens ID (80/10/10)
    3. train the network (lens_torch.fit), keeping the epoch with the best validation loss
    4. grade it on validation and test data in physical units (lens_torch.evaluate)
    5. save into the --out folder:
         model.pt               the trained network weights
         scalers.npz            input rescaling numbers
         scalers_y.npz          output rescaling numbers
         run.json               the settings used, the metrics, the training curve
         test_predictions.npz   predictions vs truth on the test set (for plotting)
"""
import argparse, json, os
import numpy as np, torch
import lensdata as L, lens_torch as T

# ----------------------------------------------------------------------------
# COMMAND-LINE OPTIONS
# ----------------------------------------------------------------------------
ap = argparse.ArgumentParser(description="Train a lens network on doubles or quads.")
ap.add_argument("--data", required=True, help="the combined .npz file made by lensdata.py combine")
ap.add_argument("--n-img", type=int, choices=[2, 4], required=True, help="2 = doubles, 4 = quads")
ap.add_argument("--out", required=True, help="folder to save the results in")
ap.add_argument("--epochs", type=int, default=200, help="passes over the training data")
ap.add_argument("--batch-size", type=int, default=512, help="lenses per training step")
ap.add_argument("--lr", type=float, default=1e-3, help="learning rate (peak)")
ap.add_argument("--wd", type=float, default=1e-4, help="weight decay (mild regularisation)")
ap.add_argument("--width", type=int, default=256, help="neurons per hidden layer")
ap.add_argument("--depth", type=int, default=4, help="number of hidden layers")
ap.add_argument("--dropout", type=float, default=0.0, help="only used by arch=resmlp")
ap.add_argument("--arch", choices=["plain", "resmlp", "wide"], default="plain",
                help="plain = ordinary sequential network (default)")
ap.add_argument("--augment", action="store_true", help="optional rotation/mirror augmentation (OFF by default)")
ap.add_argument("--phys-weight", type=float, default=0.0, help="optional physics-loss weight (0 = off)")
ap.add_argument("--seed", type=int, default=0, help="random seed")
a = ap.parse_args()

cfg = dict(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, wd=a.wd, width=a.width, depth=a.depth,
           dropout=a.dropout, arch=a.arch, augment=a.augment, phys_weight=a.phys_weight, seed=a.seed)
dev = "cuda" if torch.cuda.is_available() else "cpu"        # use the GPU if there is one
os.makedirs(a.out, exist_ok=True)

# ----------------------------------------------------------------------------
# 1-2. LOAD AND SPLIT
# ----------------------------------------------------------------------------
data = L.load(a.data, a.n_img)
sp = L.split_by_mock(data, 0.1, 0.1, seed=a.seed)             # 10% validation, 10% test, rest train
print({k: len(v["mockid"]) for k, v in sp.items()}, "device:", dev)

# ----------------------------------------------------------------------------
# 3. TRAIN
# ----------------------------------------------------------------------------
model, sx, sy, hist = T.fit(sp["train"], sp["val"], a.n_img, cfg, dev)

# ----------------------------------------------------------------------------
# 4. GRADE (in real units, see lens_torch.evaluate for what each number means)
# ----------------------------------------------------------------------------
metrics = {k: T.evaluate(T.predict(model, sx, sy, sp[k], dev), sp[k]) for k in ("val", "test")}
print(json.dumps(metrics["test"], indent=2))

# ----------------------------------------------------------------------------
# 5. SAVE
# ----------------------------------------------------------------------------
torch.save(model.state_dict(), f"{a.out}/model.pt")
sx.save(f"{a.out}/scalers.npz", "x"); np.savez(f"{a.out}/scalers_y.npz", y_mu=sy.mu, y_sd=sy.sd)
json.dump(dict(cfg=cfg, metrics=metrics, history=hist), open(f"{a.out}/run.json", "w"), indent=1)

# Predictions vs truth on the test set, stored in the layout analysis_funcs.py expects:
# (N, n) potentials and (N, n, 2) deflections.
P = T.predict(model, sx, sy, sp["test"], dev); _, Yt = L.featurize(sp["test"])
ph, al, Dt = L.split_targets(P, a.n_img); th, tal, tDt = L.split_targets(Yt, a.n_img)
np.savez(f"{a.out}/test_predictions.npz", pred_potent=ph, true_potent=th, pred_deflec=al, true_deflec=tal, pred_Dt=Dt, true_Dt=tDt)

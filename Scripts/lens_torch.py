"""
WHAT THIS SCRIPT DOES
--------------------------------------
I keep the neural network and the code that trains and grades it in this file. It
replaces the old Keras file NetworkModel.py. I do not run it directly; it is
imported by train.py (command line) and by analysis_v2.ipynb (notebook).

What the network learns (same as the grant proposal, eq. 9):
    INPUT : where the lensed images appear, their time delays, and the two redshifts
    OUTPUT: the lens potential and deflection at each image, plus D_t
One network is trained for doubles and a separate one for quads.

THE FUNCTIONS, IN ORDER
-----------------------
    ResBlock / LensNet          the network itself (default: a plain sequential net)
    physics_residual_torch()    OPTIONAL extra loss term (off by default)
    fit()                       trains a network and returns the best version
    predict()                   run a trained network on data, answers in real units
    evaluate()                  grade predictions in physical units (arcsec, Gpc, ...)

DEFAULTS (matching "just a working sequential neural network")
-------------------------------------------------------------
    arch      = "plain"  : [Linear -> ReLU] x 4 -> Linear, 256 neurons per layer
    augment   = False    : no rotating/mirroring of the training data
    phys_weight = 0      : the optional physics loss is switched off
Other options exist ("resmlp", "wide", augment, phys_weight) but nothing uses them
unless requested.
"""

import copy, json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import lensdata as L


# ============================================================================
# THE NETWORK
# ============================================================================
################################################################################

"""
One 'residual' block, used only by the optional arch='resmlp': a small two-layer
network whose result is ADDED to its own input, which makes deeper networks easier to
train. It is not used by the default plain network.
- w = width (neurons per layer)
- p = dropout probability
"""
class ResBlock(nn.Module):

    ##################################################################
    # build the two-layer block (LayerNorm, Linear, GELU, Dropout, Linear)
    ##################################################################

    def __init__(self, w, p):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.GELU(), nn.Dropout(p), nn.Linear(w, w))

    ##################################################################
    # run the block: output = input + block(input)
    ##################################################################

    def forward(self, x):
        return x + self.f(x)

################################################################################

"""
The neural network. `arch` (architecture) picks its shape:
    "plain"  (DEFAULT) an ordinary sequential network: [Linear -> ReLU] repeated `depth`
             times, then one Linear output layer. With depth=4, width=256 that is four
             hidden layers of 256 neurons.
    "wide"   the pilot network from the proposal: ONE hidden layer of 5000 ReLU neurons.
    "resmlp" a deeper network built from ResBlocks (optional experiment).
- n_in / n_out = number of input / output columns (7/7 for doubles, 13/13 for quads)
- width, depth = neurons per hidden layer, number of hidden layers
- dropout      = only used by arch="resmlp"
- arch         = "plain", "wide" or "resmlp" 
"""
class LensNet(nn.Module):

    ##################################################################
    # build the layers according to arch (see the description above the class)
    ##################################################################

    def __init__(self, n_in, n_out, width=256, depth=4, dropout=0.0, arch="plain"):
        super().__init__()
        if arch == "plain":
            layers, d = [], n_in
            for _ in range(depth):
                layers += [nn.Linear(d, width), nn.ReLU()]
                d = width
            self.net = nn.Sequential(*layers, nn.Linear(d, n_out))
        elif arch == "wide":
            self.net = nn.Sequential(nn.Linear(n_in, 5000), nn.ReLU(), nn.Linear(5000, n_out))
        else:
            self.net = nn.Sequential(nn.Linear(n_in, width),
                                     *[ResBlock(width, dropout) for _ in range(depth)],
                                     nn.LayerNorm(width), nn.GELU(), nn.Linear(width, n_out))

    ##################################################################
    # run the network: input columns in, predicted output columns out
    ##################################################################

    def forward(self, x):
        return self.net(x)


################################################################################
"""
Small helper: turn a numpy array into a float32 torch tensor on the chosen device.
- a   = numpy array
- dev = "cpu" or "cuda" 
"""
def _t(a, dev):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


# ============================================================================
# (OPTIONAL) PHYSICS LOSS (off unless phys_weight > 0)
# ============================================================================
################################################################################
"""
OPTIONAL extra training penalty (off unless cfg['phys_weight'] > 0). The network's
predicted potential, deflection and D_t must, through the time-delay equation,
reproduce the time delays that went IN to the network. Same maths as
lensdata.physics_dt, written so PyTorch can learn from it.
- pred_std  = network output in rescaled units
- sy_mu, sy_sd = means/stds used to rescale the outputs (to get back to real units)
- dt_true   = the observed time delays in days
- n         = number of images
- dt_scale  = typical size of the delays, to make the penalty dimensionless
Returns a single number (the penalty).
"""
def physics_residual_torch(pred_std, sy_mu, sy_sd, dt_true, n, dt_scale):
    y = pred_std * sy_sd + sy_mu                                  # back to real units
    phi, alpha, Dt = y[:, :n], y[:, n:3 * n].reshape(-1, n, 2), y[:, 3 * n]
    tau = L.DT_FAC * Dt[:, None] * (0.5 * (alpha ** 2).sum(-1) - phi)
    dt_pred = tau - tau[:, :1]
    return (((dt_pred[:, 1:] - dt_true[:, 1:]) / dt_scale) ** 2).mean()


# ============================================================================
# TRAINING
# ============================================================================
################################################################################
"""
Train a network.
- train, val = data dictionaries (from lensdata.split_by_mock)
- n          = 2 for doubles, 4 for quads
- cfg        = dictionary of settings: epochs, batch_size, lr, wd, width, depth, dropout,
               arch, augment, phys_weight, seed
- dev        = "cuda" (GPU) or "cpu"
Returns (model, input_scaler, output_scaler, history). `history` is a list of
(train loss, validation loss) per epoch, and `model` is the epoch with the LOWEST
validation loss (not just the last one).
"""
def fit(train, val, n, cfg, dev):
    rng = np.random.default_rng(cfg["seed"]); torch.manual_seed(cfg["seed"])

    # Build inputs/targets and learn the rescaling from TRAINING data only.
    Xa, Ya = L.featurize(L.augment(train, rng) if cfg["augment"] else train)
    sx, sy = L.Standardizer().fit(Xa), L.Standardizer().fit(Ya)
    Xv, Yv = L.featurize(val)                                       # validation is never augmented
    Xv_t, Yv_t = _t(sx.transform(Xv), dev), _t(sy.transform(Yv), dev)

    model = LensNet(Xa.shape[1], Ya.shape[1], cfg["width"], cfg["depth"], cfg["dropout"], cfg["arch"]).to(dev)
    N, bs = len(Xa), cfg["batch_size"]
    spe = int(np.ceil(N / bs))                                       # batches per epoch

    # AdamW = the optimiser. OneCycleLR = learning rate that rises briefly then decays.
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * spe, pct_start=0.1)

    # Only needed for the optional physics loss.
    mu_t, sd_t = _t(sy.mu, dev), _t(sy.sd, dev)
    dt_true_all = _t(train["dt"], dev)
    dt_scale = float(train["dt"][:, 1:].std())

    best, best_state, hist = np.inf, None, []
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        # Each epoch = one pass through all the training lenses.
        a = L.augment(train, rng) if cfg["augment"] else train       # (augment is OFF by default)
        X, Y = L.featurize(a)
        Xt, Yt = _t(sx.transform(X), dev), _t(sy.transform(Y), dev)
        perm = torch.randperm(N, device=dev)                         # shuffle the lenses
        model.train(); tot = 0.0
        for i in range(0, N, bs):                                    # go through in mini-batches
            idx = perm[i:i + bs]
            pred = model(Xt[idx])                                    # network's guess
            loss = F.mse_loss(pred, Yt[idx])                         # mean-squared error vs truth
            if cfg["phys_weight"] > 0:                               # optional physics penalty
                loss = loss + cfg["phys_weight"] * physics_residual_torch(pred, mu_t, sd_t, dt_true_all[idx], n, dt_scale)
            opt.zero_grad(set_to_none=True); loss.backward()         # learn from the mistake
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)        # safety: cap huge updates
            opt.step(); sched.step(); tot += loss.item() * len(idx)

        # Grade the network on data it is NOT trained on, and remember the best epoch.
        model.eval()
        with torch.no_grad():
            vl = F.mse_loss(model(Xv_t), Yv_t).item()
        hist.append((tot / N, vl))
        if vl < best:
            best, best_state = vl, copy.deepcopy(model.state_dict())
        if ep % 10 == 0 or ep == cfg["epochs"] - 1:
            print(f"epoch {ep+1:4d}/{cfg['epochs']}  train {tot/N:.5f}  val {vl:.5f}  best {best:.5f}  [{time.time()-t0:.0f}s]")

    model.load_state_dict(best_state)                                # restore the best epoch
    return model, sx, sy, hist


# ============================================================================
# USING A TRAINED NETWORK
# ============================================================================
################################################################################
"""
Run a trained network on a data dictionary and return predictions in REAL units,
with the same layout as the targets (potentials, deflections, D_t).
- model  = trained LensNet
- sx, sy = input and output Standardizers returned by fit()
- d      = data dictionary
- dev    = "cpu" or "cuda" 
"""
@torch.no_grad()
def predict(model, sx, sy, d, dev):
    model.eval()
    X, _ = L.featurize(d)
    P = sy.inverse(model(_t(sx.transform(X), dev)).cpu().numpy().astype(np.float64))
    return P


################################################################################
"""
Grade predictions P against the truth in data dictionary d. Everything is in PHYSICAL
units, not the rescaled units used inside the training loop:
    phi_rmse_arcsec2             typical potential error
    alpha_rmse_arcsec            typical deflection error (length of the error vector)
    alpha_median_abs_err_arcsec  median deflection error (ignores outliers)
    Dt_frac_err_*                fractional error in D_t; since D_t is proportional to 1/h,
                                 this is (minus) the fractional error in H0
    *_r2                         R^2 scores (1.0 = perfect)
    time_delay_consistency_...   do the predicted outputs reproduce the observed delays?
- P = predictions from predict()
- d = the matching data dictionary (the truth)
Returns a dictionary of numbers.
"""
def evaluate(P, d):
    n = d["n"]
    _, Y = L.featurize(d)
    phi_p, al_p, Dt_p = L.split_targets(P, n); phi_t, al_t, Dt_t = L.split_targets(Y, n)
    r2 = lambda p, t: float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2))
    frac = Dt_p / Dt_t - 1.0
    amag = np.linalg.norm(al_p - al_t, axis=-1)                      # true vector error of the deflection
    dt_phys = L.physics_dt(phi_p, al_p, Dt_p)[:, 1:]
    return {
        "N": int(len(Y)),
        "phi_rmse_arcsec2": float(np.sqrt(np.mean((phi_p - phi_t) ** 2))), "phi_r2": r2(phi_p, phi_t),
        "alpha_rmse_arcsec": float(np.sqrt(np.mean(amag ** 2))), "alpha_median_abs_err_arcsec": float(np.median(amag)),
        "alpha_r2": r2(al_p, al_t),
        "Dt_frac_err_median": float(np.median(frac)), "Dt_frac_err_68pct_halfwidth": float(np.subtract(*np.percentile(frac, [84, 16])) / 2),
        "Dt_frac_err_rms": float(np.sqrt(np.mean(frac ** 2))), "Dt_r2": r2(Dt_p, Dt_t),
        "time_delay_consistency_median_rel": float(np.median(np.abs(dt_phys - d["dt"][:, 1:]) / np.clip(d["dt"][:, 1:], 1e-3, None))),
    }

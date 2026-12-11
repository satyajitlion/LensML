"""
WHAT THIS SCRIPT DOES 
--------------------------------------
Opens a combined data file and tests every assumption the neural network relies
on. It takes a few seconds and catches a broken data-generation run before hours
are wasted training on it.

HOW TO RUN IT
-------------
    python selfcheck.py combined_arrays/sie_shear.npz

WHAT TO LOOK FOR IN THE OUTPUT (for both the 2-image and 4-image sections)
--------------------------------------------------------------------------
    dt[:,0]==0 for all        -> must be True  (first image is the time-delay reference)
    dt sorted ascending       -> must be True  (images are ordered by arrival time)
    max|alpha-(x-beta)|       -> should be ~1e-7 (deflection obeys the lens equation)
    time-delay eq. vs pygravlens
                              -> median relative error should be ~1e-4
                                 (the stored potentials/deflections/D_t reproduce the delays)
    h range / Dt range        -> h should span the chosen range (default 0.5-0.9)
    augmented: ...            -> True/True (the OPTIONAL augmentation keeps physics intact;
                                 it is not used in training unless it is switched on)
    feature shapes            -> doubles (N,7)/(N,7), quads (N,13)/(N,13)
    split sizes / overlap      -> mock-lens overlap must be 0 (no train/test leakage)
"""
import sys, numpy as np, lensdata as L

path = sys.argv[1]                                  # the combined .npz file to check
for n in (2, 4):                                    # check doubles, then quads
    try:
        d = L.load(path, n)
    except KeyError:
        continue                                    # this file has no lenses with n images
    N = len(d["x"]); print(f"\n=== {n}-image lenses: N={N}")

    print("dt[:,0]==0 for all        :", bool(np.all(d["dt"][:, 0] == 0)))
    print("dt sorted ascending       :", bool(np.all(np.diff(d["dt"], axis=1) >= 0)))

    # Deflection must equal (image position - source position).
    beta = np.stack([d["beta_x"], d["beta_y"]], -1)[:, None, :]
    print("max|alpha-(x-beta)| arcsec:", np.abs(d["alpha"] - (d["x"] - beta)).max())

    # Do the stored potential/deflection/D_t give back the pygravlens time delays?
    rel = np.abs(L.physics_dt(d["phi"], d["alpha"], d["Dt_Gpc"])[:, 1:] - d["dt"][:, 1:]) / d["dt"][:, 1:].clip(1e-3)
    print(f"time-delay eq. vs pygravlens: median rel err {np.median(rel):.2e}, 99% {np.percentile(rel,99):.2e}")
    print("h range / Dt range [Gpc]  :", d["h"].min().round(2), d["h"].max().round(2),
          d["Dt_Gpc"].min().round(2), d["Dt_Gpc"].max().round(2))

    # The optional augmentation must keep the physics intact (only matters if it is used).
    rng = np.random.default_rng(0); a = L.augment(d, rng)
    ba = (a["x"] - a["alpha"])
    print("augmented: beta identical across images:", float(np.abs(ba - ba[:, :1]).max()) < 1e-5,
          "| |x| preserved:", np.allclose(np.linalg.norm(a["x"], axis=-1), np.linalg.norm(d["x"], axis=-1)))

    X, Y = L.featurize(d); print("feature shapes X,Y:", X.shape, Y.shape)

    # Train/val/test must not share any mock lens.
    sp = L.split_by_mock(d); g = {k: set(v["mockid"]) for k, v in sp.items()}
    print("split sizes:", {k: len(v["mockid"]) for k, v in sp.items()},
          "| mock-lens overlap:", len(g["train"] & g["test"]) + len(g["train"] & g["val"]) + len(g["val"] & g["test"]))

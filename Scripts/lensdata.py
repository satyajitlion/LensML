"""
WHAT THIS SCRIPT DOES
--------------------------------------
gen_lenses.py creates the raw lens data. This file is the "data handling" toolbox
that sits between that raw data and the neural network. It never runs pygravlens
and never does any lensing physics, it only moves arrays around:
    1. combine()        glue the many Amarel output files into one big file
    2. load()           read that big file back into Python
    3. split_by_mock()  divide it into TRAIN / VALIDATION / TEST sets
    4. featurize()      turn a lens into "network inputs" and "network targets"
    5. Standardizer     rescale numbers so the network trains well (mean 0, std 1)
    6. split_targets()  take a network output vector apart into its named pieces
    7. physics_dt()     check that potentials/deflections/D_t reproduce the time delays
    8. augment()        OPTIONAL rotate/mirror trick (OFF by default, only used if asked)

This replaces these earlier files of mine:
    combineMockLens.py
    extract_data.py
    normalize_test_data.py

ABOUT THE TIME DELAYS
-----------------------------------------
pygravlens gives time delays as [0, dt_2, ...] in days, with the first image always
at 0 (it is the reference). I simply DROP that constant 0, because it carries no
information (and scaling a column of zeros is meaningless). So: doubles keep 1 delay,  quads keep 3 delays.
Doubles and quads are never mixed into one array, so NOTHING IS EVER PADDED.

HOW TO USE IT FROM THE COMMAND LINE
-----------------------------------
    python lensdata.py combine  <folder with task files>  <output file.npz>

Everything else is imported by other scripts / the notebook:
    import lensdata as L

"""

import glob, os, sys
import numpy as np

# One conversion number used by the time-delay equation:
#   1 Gpc / c, in days, times (arcsec -> radians)^2.
# It turns  D_t[Gpc] * (arcsec^2 quantity)  directly into days (~28 days).
_GPC_M, _C, _DAY, _ARCSEC = 3.0856775814913673e25, 299792458.0, 86400.0, np.pi / 648000.0
DT_FAC = _GPC_M / _C / _DAY * _ARCSEC**2


# ============================================================================
# 1-2. READING AND WRITING FILES
# ============================================================================
################################################################################

"""
Glue together all the per-task files written by gen_lenses.py (names like
sie_shear_task0.npz, sie_shear_task1.npz, ...) into ONE file. Replaces combineMockLens.py.
- raw_dir  = folder containing the *_task*.npz files
- out_path = file to write, e.g. combined_arrays/sie_shear.npz
"""

def combine(raw_dir, out_path):
    files = sorted(glob.glob(os.path.join(raw_dir, "*_task*.npz")))
    if not files:
        raise FileNotFoundError(raw_dir)
    parts = [dict(np.load(f)) for f in files]

    # Every array name that appears in any file (except the two bookkeeping entries).
    keys = set().union(*[p.keys() for p in parts]) - {"param_names", "model"}
    out = {"param_names": parts[0]["param_names"], "model": parts[0]["model"]}
    # Stack each named array from all the files on top of each other.
    for k in sorted(keys):
        out[k] = np.concatenate([p[k] for p in parts if k in p], axis=0)

    np.savez_compressed(out_path, **out)
    print(f"combined {len(files)} files -> {out_path}: " +
          ", ".join(f"{n}-image: {len(out[f'x{n}'])}" for n in (2, 4) if f"x{n}" in out))


################################################################################
"""
Read the combined file and return ONLY the lenses with n images (n=2 doubles,
n=4 quads) as a dictionary of numpy arrays:
    x      (N,n,2)  image positions in arcsec
    dt     (N,n)    time delays in days (first column is 0)
    mu     (N,n)    magnifications
    phi    (N,n)    lens potential at each image
    alpha  (N,n,2)  deflection at each image
    mockid (N,)     ID of the mock lens this row came from (used to split)
    plus one (N,) array per lens parameter: b, e, gam, zl, zs, h, Dt_Gpc, ...
    n               the number of images (stored for convenience)
- path = the combined .npz file
- n    = 2 or 4
"""
def load(path, n):
    d = np.load(path)
    names = list(d["param_names"])
    par = d[f"par{n}"]
    out = {k: d[f"{k}{n}"].astype(np.float64) for k in ("x", "dt", "mu", "phi", "alpha")}
    out["mockid"] = d[f"mockid{n}"]
    for i, nm in enumerate(names):          # unpack the parameter table into named columns
        out[nm] = par[:, i]
    out["n"] = n
    return out


################################################################################
"""
Pick the rows at positions idx out of a data dictionary (used by the splitter).
- d   = data dictionary from load()
- idx = array of row positions to keep
"""
def take(d, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in d.items()}


# ============================================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ============================================================================
################################################################################

"""
Split the lenses into train / validation / test sets by MOCK LENS ID.
In the default setting (one source per mock lens) every row is its own mock lens,
so this is just a random split. If several sources are generated behind each mock
lens (--sources-per-lens K or --src-density), those rows share the same lens and
would be nearly identical examples; splitting by mock lens ID keeps them together
so the test set never contains a lens the network has already seen.
- d         = data dictionary from load()
- frac_val  = fraction of mock lenses for validation
- frac_test = fraction of mock lenses for testing (everything else is training)
- seed      = random seed for the shuffle
Returns {"train": ..., "val": ..., "test": ...}, each a data dictionary.

"""
def split_by_mock(d, frac_val=0.1, frac_test=0.1, seed=0):
    rng = np.random.default_rng(seed)
    g = np.unique(d["mockid"]); rng.shuffle(g)         # shuffle the list of mock lens IDs
    nv, nt = int(len(g) * frac_val), int(len(g) * frac_test)
    sets = {"test": set(g[:nt]), "val": set(g[nt:nt + nv])}   # first chunk -> test, next -> val
    which = np.array(["train"] * len(d["mockid"]), dtype=object)  # everyone else is training data
    for name, st in sets.items():
        which[np.isin(d["mockid"], list(st))] = name
    return {k: take(d, np.where(which == k)[0]) for k in ("train", "val", "test")}


# ============================================================================
# 4. WHAT THE NETWORK SEES (INPUTS) AND MUST PREDICT (TARGETS)
# ============================================================================
################################################################################

"""
Build the network's input matrix X and target matrix Y from a data dictionary.
One row per lens. This follows eq. (9) of the grant proposal:
    {image positions, time delays}, z_lens, z_source  ->  {potentials, deflections}, D_t
INPUTS  X: image positions (2n numbers), time delays after the leading 0 (n-1 numbers,
           log-scaled because they span orders of magnitude), z_lens, z_source
           -> 7 columns for doubles, 13 for quads
TARGETS Y: potential at each image (n), deflection at each image (2n: x and y), D_t in Gpc (1)
           -> 7 columns for doubles, 13 for quads
To add another input later (e.g. magnifications), this is the one place to edit.
- d = data dictionary from load()
"""

def featurize(d):
    N, n = d["x"].shape[0], d["n"]
    X = np.concatenate([d["x"].reshape(N, -1), np.log1p(d["dt"][:, 1:]), d["zl"][:, None], d["zs"][:, None]], 1)
    Y = np.concatenate([d["phi"], d["alpha"].reshape(N, -1), d["Dt_Gpc"][:, None]], 1)
    return X, Y


################################################################################

"""
Take a target/prediction matrix apart into its named pieces.
- Y = matrix with 3n+1 columns (potentials, deflections, D_t), in real units
- n = number of images
Returns potentials (N,n), deflections (N,n,2), D_t (N,).

"""
def split_targets(Y, n):
    return Y[:, :n], Y[:, n:3 * n].reshape(len(Y), n, 2), Y[:, 3 * n]


# ============================================================================
# 8. OPTIONAL AUGMENTATION (OFF BY DEFAULT)
# ============================================================================
################################################################################

"""
OPTIONAL. Not used unless it is turned on (--augment in train.py, or augment=True in
the notebook config); I left this out of the research.
Rotates each whole lens by a random angle about its centre and randomly mirrors it.
These are exact symmetries (a rotated lens is another valid lens), so it gives the
network "new" examples for free. Positions and deflections rotate/mirror; potentials,
time delays, magnifications, redshifts and D_t do not change. Lenses are NOT
translated: the lens sits at the origin, so shifting breaks the physics.
- d   = data dictionary from load()
- rng = numpy random generator
Returns a new data dictionary (the input is not modified).

"""
def augment(d, rng):
    N = len(d["x"])
    th = rng.uniform(0, 2 * np.pi, N)
    c, s = np.cos(th)[:, None], np.sin(th)[:, None]
    flip = np.where(rng.uniform(size=N) < 0.5, -1.0, 1.0)[:, None]
    out = dict(d)
    for k in ("x", "alpha"):
        v = d[k]
        vx, vy = v[..., 0], v[..., 1] * flip
        out[k] = np.stack([c * vx - s * vy, s * vx + c * vy], -1)
    return out


# ============================================================================
# 7. PHYSICS CHECK: DO POTENTIAL + DEFLECTION + D_t GIVE THE RIGHT TIME DELAYS?
# ============================================================================
################################################################################

"""
Compute the time delays implied by (potential, deflection, D_t) using the
time-delay equation:
    arrival time_i = (D_t / c) * [ |alpha_i|^2 / 2  -  phi_i ]
    delay_i        = arrival time_i - arrival time of the first image
(This uses beta = x_i - alpha_i, so the source position drops out.)
Used two ways: on the TRUE values, to prove the generated data are self-consistent
(selfcheck.py does this; agreement is ~1e-4), and on the network's PREDICTIONS, to see
whether the network obeys the physics.
- phi    = potentials, shape (N,n), arcsec^2
- alpha  = deflections, shape (N,n,2), arcsec
- Dt_Gpc = time-delay distance, shape (N,), Gpc
Returns delays in days, shape (N,n); the first column is 0.
"""

def physics_dt(phi, alpha, Dt_Gpc):
    tau = DT_FAC * Dt_Gpc[:, None] * (0.5 * np.sum(alpha**2, -1) - phi)
    return tau - tau[:, :1]


# ============================================================================
# 5. RESCALING NUMBERS (replaces sklearn's StandardScaler)
# ============================================================================
################################################################################

"""
Rescales numbers so every column has mean 0 and standard deviation 1 (neural networks
train best that way). Replaces sklearn's StandardScaler.
    fit(A)        learn each column's mean and std (fit on TRAIN data only)
    transform(A)  rescale numbers to mean 0, std 1
    inverse(A)    undo it, getting real units (arcsec, days, Gpc) back
    save(...)     write the means and stds to a file
Only plain arrays are stored, so there are no pickles and no sklearn version issues.
"""

class Standardizer:

    ##################################################################
    # learn each column's mean and standard deviation from A (TRAIN data only)
    ##################################################################

    def fit(self, A):
        self.mu, self.sd = A.mean(0), A.std(0) + 1e-12   # tiny number avoids dividing by zero
        return self

    ##################################################################
    # rescale A to mean 0, std 1 using the learned numbers
    ##################################################################

    def transform(self, A): return (A - self.mu) / self.sd

    ##################################################################
    # undo transform(): get real units back
    ##################################################################

    def inverse(self, A): return A * self.sd + self.mu

    ##################################################################
    # write the means and stds to an .npz file (prefix names them, e.g. x_mu, x_sd)
    ##################################################################

    def save(self, path, prefix): np.savez(path, **{f"{prefix}_mu": self.mu, f"{prefix}_sd": self.sd})


# ============================================================================
# COMMAND-LINE: python lensdata.py combine RAW_DIR OUT.npz
# ============================================================================

if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "combine":
        combine(sys.argv[2], sys.argv[3])
    else:
        print("usage: python lensdata.py combine RAW_DIR OUT.npz")

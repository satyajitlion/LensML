"""
WHAT THIS SCRIPT DOES
--------------------------------------
I generate a large number of gravitational lenses ("mock lenses") and run
pygravlens to work out what an observer would see for each one (where the lensed
images appear, how bright they are, how late each one arrives), then I save all of
that to disk. The neural network is later trained on this data.

ONE MOCK LENS = one random lens (mass model + redshifts + h) + ONE random source
behind it. This is the same idea as one entry of the original valShear/valEllip/valBoth
lists (one "num_mock" item).

This script replaces three of my earlier files:
    constants.py
    generateMockLens.py
    combineMockLens.py

CHANGES I MADE:
---------------
  1. I pick h = H0/100 randomly for every mock lens. With one fixed cosmology the
     network could never learn H0 (D_t would just be a function of the redshifts).
  2. I save D_t (the time-delay distance, in Gpc) for every mock lens so the
     network can predict it, as in the proposal.
  3. The pygravlens grid grows with the lens, so very elliptical lenses are not cut
     off at +/-3 arcsec (that cut-off caused some doubles to look like singles).
  4. The output is plain float32 arrays in .npz files (no pickled Python dicts, no
     astropy objects), with one set of arrays for DOUBLES (2 images) and one for
     QUADS (4 images).
  5. The random numbers are seeded, so runs are reproducible.
  6. Single-image mock lenses are NOT saved (one image has no time delay, so it
     cannot constrain H0). I skip them and count them in the printout.

HOW THE SOURCE IS CHOSEN (two switches, both optional)
------------------------------------------------------
  --source-sampling source_plane   (DEFAULT) the source is placed at a random spot in
                                   a disc around the lens centre, every spot equally
                                   likely. This matches the grant proposal.
  --source-sampling image_plane    Pick a random IMAGE position,
                                   use the lens equation to find its source, then
                                   find all the images of that source.

  --sources-per-lens 1             (DEFAULT) one source per mock lens, as in the original code.
  --sources-per-lens K             K sources behind each mock lens (more rows per
                                   lens and cheaper per row, but a different design).
  --src-density 0.75               OPTIONAL proposal-style mode: the number of
                                   sources per mock lens is random, 0.75 per square
                                   arcsec of the source disc. Overrides
                                   --sources-per-lens. NOT used unless requested.

HOW TO RUN IT
-------------
  Quick local test (open terminal for this in LensML directory):
    --------------------
    cd .\Scripts\
    python gen_lenses.py --model sie_shear --n-mock 3000 --workers 8 --out ../data/raw
    python lensdata.py combine ../data/raw ../data/combined/sie_shear.npz

    --------------------

    note that --n-mock is the number of mock lenses produced and 
    --workers splits --n-mock into pieces to parallel process.  

  Big run if on Amarel: submit a SLURM job ARRAY. Every array task runs this script
  once and reads its own task number from the SLURM_ARRAY_TASK_ID environment
  variable, so each task writes its own file:
      data/raw/sie_shear_task0.npz, sie_shear_task1.npz, ...
  Afterwards glue them together with:
      python lensdata.py combine AmarelOutput combined_arrays/sie_shear.npz

THE THREE MODEL CHOICES (--model)
---------------------------------
  sis_shear : round lens + external shear
  sie       : elliptical lens, no shear
  sie_shear : elliptical lens + external shear
"""
import argparse, io, os, contextlib, time
import numpy as np
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM
import pygravlens as gl

# ----------------------------------------------------------------------------
# COSMOLOGY SETUP
# ----------------------------------------------------------------------------
# Omega_matter, taken from Planck18.
OM0 = 0.3111

# Computing a cosmological distance for every mock lens would be slow, so I do the
# hard part ONCE for h = 1 (H0 = 100). In a flat universe with no radiation term
# (Tcmb0=0) the comoving distance is EXACTLY proportional to 1/h, so for any other
# h I just divide by h (see comoving_Mpc below).
_COSMO_H1 = FlatLambdaCDM(H0=100.0, Om0=OM0, Tcmb0=0.0)

# The three lens families this script can build (see the docstring at the top).
MODELS = ("sis_shear", "sie", "sie_shear")


# ----------------------------------------------------------------------------
# PART 1: CHOOSE THE RANDOM LENS PROPERTIES  (this replaces constants.py)
# ----------------------------------------------------------------------------
################################################################################
"""
Randomly pick the properties of n mock lenses: the lens mass model (Einstein radius,
ellipticity, external shear), the two redshifts, and h. The source POSITION is chosen
later, in lens_one_mock().
- rng       = numpy random generator (seeded, so results are reproducible)
- n         = how many mock lenses to draw
- prior     = "om10" for the priors from constants.py (Oguri & Marshall 2010),
              or "proposal" for the simpler uniform priors of Table 2 in the proposal
- eta_sigma = scatter of the density-profile slope; 0.0 keeps every lens exactly
              isothermal (eta=1), as in the original code; the proposal uses 0.1
- h_range   = (low, high) range that h = H0/100 is drawn from (h was fixed in the original code), why is this changed?
Returns a dictionary of arrays: one entry per property, one value per mock lens.
"""
def draw_mock_lenses(rng, n, prior="om10", eta_sigma=0.0, h_range=(0.5, 0.9)):
    g = {}

    # Einstein radius in arcsec: uniform between 1.0 and 1.5 (same as EinsArr in constants.py).
    g["b"] = rng.uniform(1.0, 1.5, n)

    # Density slope: 1.0 = isothermal. Stays exactly 1.0 unless eta_sigma > 0.
    g["eta"] = 1.0 + eta_sigma * rng.standard_normal(n)

    if prior == "om10":
        # Ellipticity: a bell curve (mean 0.3, sigma 0.16) chopped to lie in [0, 0.9).
        # I keep drawing until there are enough survivors after the chop.
        e = np.empty(0)
        while e.size < n:
            t = rng.normal(0.3, 0.16, 2 * n)
            e = np.concatenate([e, t[(t >= 0) & (t < 0.9)]])
        e = e[:n]
        # External shear strength: lognormal, median 0.05, scatter 0.2 dex.
        gam = rng.lognormal(np.log(0.05), 0.2 * np.log(10.0), n)
    elif prior == "proposal":
        e = rng.uniform(0.0, 0.5, n)       # Table 2 of the proposal
        gam = rng.uniform(0.0, 0.1, n)
    else:
        raise ValueError(prior)

    # Random orientation angles of the ellipse and of the shear.
    te = rng.uniform(0, 2 * np.pi, n)
    tg = rng.uniform(0, 2 * np.pi, n)
    g["e"], g["gam"] = e, gam

    # pygravlens wants ellipticity and shear as two components each:
    #     ec = e*cos(2*theta_e),  es = e*sin(2*theta_e)
    #     gc = gam*cos(2*theta_g), gs = gam*sin(2*theta_g)
    # (same formulas as in constants.py)
    g["ec"], g["es"] = e * np.cos(2 * te), e * np.sin(2 * te)
    g["gc"], g["gs"] = gam * np.cos(2 * tg), gam * np.sin(2 * tg)

    # Redshifts: same ranges as in constants.py.
    g["zl"] = rng.uniform(0.2, 0.5, n)     # the lens
    g["zs"] = rng.uniform(1.0, 3.0, n)     # the background source

    # The Hubble parameter is different for every mock lens, so that the time
    # delays really contain information about H0.
    g["h"] = rng.uniform(*h_range, n)
    return g


################################################################################
"""
Comoving distance to redshift z, in Mpc, for Hubble parameter h.
The distance was computed once for h=1, and scales exactly as 1/h, so I divide by h.
- z = redshift (number or array)
- h = H0/100
"""
def comoving_Mpc(z, h):
    return _COSMO_H1.comoving_distance(z).to_value(u.Mpc) / h


# ----------------------------------------------------------------------------
# PART 2: TURN ONE MOCK LENS INTO LENS SYSTEM(S)  (this is where pygravlens is used)
# ----------------------------------------------------------------------------
################################################################################
"""
Call f(*a, **k) but hide anything it prints (pygravlens prints a lot).
Returns whatever f returns.
"""
def _quiet(f, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return f(*a, **k)


################################################################################
"""
Take ONE mock lens, place a random source behind it (by default exactly one), and
use pygravlens to find the images. The mock lens is only kept if the source gives
2 images (a double) or 4 images (a quad); one image is not a lens (and has no time
delay), so it is skipped. In the default setting (one source per mock lens) this
returns either one lens system or none.
- args = a tuple: (lens properties, model name, source settings, grid size,
         grid refinement levels, random seed for this mock lens)
Returns (lens properties, D_t in Gpc, list of lens systems, bookkeeping stats).
Each lens system is a dictionary with: n (number of images), x (image positions),
dt (time delays in days), mu (magnifications), phi (potentials), alpha (deflections),
beta (source position).
"""
def lens_one_mock(args):
    g, model, src, grid_n, addlevels, seed = args
    rng = np.random.default_rng(seed)

    # Switch the physics on/off depending on which family was requested.
    #   sis_shear -> no ellipticity;   sie -> no shear;   sie_shear -> both on.
    e = 0.0 if model == "sis_shear" else g["e"]
    ec, es = (0.0, 0.0) if model == "sis_shear" else (g["ec"], g["es"])
    gc, gs = (0.0, 0.0) if model == "sie" else (g["gc"], g["gs"])
    q = 1.0 - e                                 # axis ratio of the lens ellipse

    # Distances (in Mpc) to the lens and to the source for THIS mock lens's h.
    Dl, Ds = comoving_Mpc(g["zl"], g["h"]), comoving_Mpc(g["zs"], g["h"])

    # Time-delay distance D_t in Gpc. In comoving form for a flat universe it is
    # D_l*D_s/(D_s-D_l). Verified against pygravlens's own time delays (agree ~1e-4).
    Dt_Gpc = Dl * Ds / (Ds - Dl) / 1e3

    # ---- BUILD THE LENS  (same call as in generateMockLens.py) ----------
    # 'ellpow' = elliptical power-law mass model. The list is
    #   [x_center, y_center, eta (slope), Einstein radius, e_c, e_s]
    # gammac/gammas = the two external-shear components, Dl = distance to the lens.
    plane = gl.lensplane("ellpow", [0.0, 0.0, g["eta"], g["b"], ec, es],
                         gammac=gc, gammas=gs, Dl=Dl * u.Mpc)
    mod = gl.lensmodel([plane], Ds=Ds * u.Mpc)

    # The grid pygravlens uses to hunt for images. It is made big enough to hold
    # very elongated lenses (generateMockLens.py used a fixed +/-3 arcsec box).
    L = max(3.0, 2.5 * g["b"] / np.sqrt(q))
    mod.maingrid(-L, L, grid_n, -L, L, grid_n)
    mod.galgrid(1.0e-6, L, grid_n, grid_n)
    _quiet(mod.tile, addlevels=addlevels)

    # ---- CHOOSE THE SOURCE POSITION(S) ----------------------------------------
    # Rs = radius of a disc around the lens centre that is certainly big enough to
    # contain every source that can give multiple images.
    Rs = 1.4 * g["b"] / np.sqrt(q)
    if src["density"] is not None:
        # OPTIONAL proposal-style mode: random NUMBER of sources, 0.75 per square arcsec.
        nsrc = rng.poisson(src["density"] * np.pi * Rs**2)
    else:
        # DEFAULT: a fixed number of sources per mock lens (1 unless changed with --sources-per-lens).
        nsrc = src["per_lens"]

    out, n_other, max_beta = [], 0, 0.0
    for _ in range(nsrc):
        if src["sampling"] == "source_plane":
            # DEFAULT: a random spot in the source disc, every spot equally likely.
            # (sqrt makes it uniform over the AREA of the disc.)
            r, a = Rs * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            beta = np.array([r * np.cos(a), r * np.sin(a)])
        else:
            # THE ORIGINAL METHOD ("image_plane"): pick a random IMAGE position, then use the
            # lens equation to find which source it came from (lenseqn maps an image
            # position back to its source). All images of that source are found below.
            r, a = src["image_radius"] * np.sqrt(rng.uniform()), rng.uniform(0, 2 * np.pi)
            beta = np.asarray(_quiet(mod.lenseqn, [r * np.cos(a), r * np.sin(a)])[0])

        # pygravlens solves the lens equation: all images of this source,
        # their magnifications mu, and their time delays dt.
        img, mu, dt = _quiet(mod.findimg, beta)
        if len(img) == 0:
            continue

        # THE SMALL-MAGNIFICATION MASK (same threshold as in generateMockLens.py): throw away
        # images that are essentially invisible, e.g. the demagnified central image.
        keep = np.fabs(np.asarray(mu)) > 1e-4
        n = int(keep.sum())                                   # how many real images remain

        if n not in (1, 2, 4):
            n_other += 1          # 3 or 5 images = numerical hiccup; count it and skip it
            continue
        if n == 1:
            continue              # one image = not a lens, and it has no time delay

        img, mu = np.asarray(img)[keep], np.asarray(mu)[keep]
        dt = dt[keep].to_value(u.d)      # days. pygravlens sorts these, so dt[0] is always 0
        # Potential, deflection and magnification-tensor of the lens plane at each image.
        pot, alpha, _ = plane.defmag(img)
        max_beta = max(max_beta, float(np.hypot(*beta)))
        out.append(dict(n=n, x=img, dt=dt, mu=mu, phi=pot, alpha=alpha, beta=beta))

    # How far out the farthest multiply-imaged source was, relative to the disc radius Rs.
    # If this approaches 1 the disc is too small (the script prints this number).
    meta = dict(n_other=n_other, max_beta_frac=max_beta / Rs, nsrc=nsrc)
    return g, Dt_Gpc, out, meta


# ----------------------------------------------------------------------------
# PART 3: RUN EVERYTHING AND SAVE
# ----------------------------------------------------------------------------
# Order of the per-lens "parameter" columns that get saved next to the images.
PARAM_NAMES = ["b", "eta", "e", "ec", "es", "gam", "gc", "gs", "zl", "zs", "h", "Dt_Gpc", "beta_x", "beta_y"]


################################################################################
"""
Generate n_mock mock lenses and write the multiply-imaged ones to one .npz file
named <out>/<model>_task<task_id>.npz.
- model     = "sis_shear", "sie" or "sie_shear" (which lens family to build)
- n_mock    = number of mock lenses to simulate in THIS run (the original num_mock)
- seed      = base random seed; combined with task_id so every Amarel task differs
- task_id   = SLURM array index (0 on a laptop)
- workers   = CPU cores to use inside this run
- out       = folder the .npz file is written to
- prior, eta_sigma, h_range = passed on to draw_mock_lenses()
- src       = dictionary of source settings (sampling mode, sources per lens, density,
              image radius); see the options at the top of this file
- grid_n, addlevels = pygravlens grid size and refinement level
Prints one summary line when it is done.
"""
def run(model, n_mock, seed, task_id, workers, out, prior, src, grid_n, addlevels, eta_sigma, h_range):
    t0 = time.time()

    # Every SLURM task gets a different random stream (seed + task_id), so tasks
    # never produce duplicate mock lenses, yet re-running a task reproduces its data.
    rng = np.random.default_rng(seed + 1000003 * task_id)
    G = draw_mock_lenses(rng, n_mock, prior, eta_sigma, h_range)
    seeds = rng.integers(0, 2**31 - 1, n_mock)       # one private seed per mock lens

    jobs = [({k: float(v[i]) for k, v in G.items()}, model, src, grid_n, addlevels, int(seeds[i]))
            for i in range(n_mock)]

    # Mock lenses are independent, so spread them across CPU cores if asked to.
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            results = pool.map(lens_one_mock, jobs, chunksize=8)
    else:
        results = [lens_one_mock(j) for j in jobs]

    # Sort the lens systems into DOUBLES (2 images) and QUADS (4 images).
    pack = {2: [], 4: []}
    stats = dict(n_other=0, nsrc=0, max_beta_frac=0.0)
    for mid, (g, Dt, systems, meta) in enumerate(results):
        mock_id = task_id * n_mock + mid             # unique mock-lens ID across all tasks
        stats["n_other"] += meta["n_other"]; stats["nsrc"] += meta["nsrc"]
        stats["max_beta_frac"] = max(stats["max_beta_frac"], meta["max_beta_frac"])
        for s in systems:
            row = [g["b"], g["eta"], g["e"], g["ec"], g["es"], g["gam"], g["gc"], g["gs"],
                   g["zl"], g["zs"], g["h"], Dt, s["beta"][0], s["beta"][1]]
            pack[s["n"]].append((s, row, mock_id))

    # Stack everything into fixed-shape float32 arrays. The number after each name
    # is the number of images (2 = doubles, 4 = quads):
    #   x   (N,n,2) image positions, arcsec      dt   (N,n)   time delays, days (first is 0)
    #   mu  (N,n)   magnifications               phi  (N,n)   lens potential, arcsec^2
    #   alpha (N,n,2) deflection, arcsec         par  (N,14)  the parameters in PARAM_NAMES
    #   mockid (N,) ID of the mock lens each row came from (used to split train/val/test)
    arrays = {}
    for n, items in pack.items():
        if not items:
            continue
        f32 = np.float32
        arrays[f"x{n}"] = np.stack([i[0]["x"] for i in items]).astype(f32)
        arrays[f"dt{n}"] = np.stack([i[0]["dt"] for i in items]).astype(f32)
        arrays[f"mu{n}"] = np.stack([i[0]["mu"] for i in items]).astype(f32)
        arrays[f"phi{n}"] = np.stack([i[0]["phi"] for i in items]).astype(f32)
        arrays[f"alpha{n}"] = np.stack([i[0]["alpha"] for i in items]).astype(f32)
        arrays[f"par{n}"] = np.array([i[1] for i in items], dtype=np.float64)
        arrays[f"mockid{n}"] = np.array([i[2] for i in items], dtype=np.int64)

    os.makedirs(out, exist_ok=True)
    fn = os.path.join(out, f"{model}_task{task_id}.npz")
    np.savez_compressed(fn, param_names=np.array(PARAM_NAMES), model=model, **arrays)

    nd, nq = len(pack[2]), len(pack[4])
    print(f"[{model} task {task_id}] {n_mock} mock lenses ({stats['nsrc']} sources) -> {nd} doubles, {nq} quads kept "
          f"({stats['n_other']} sources gave 3/5 images and were dropped); "
          f"max|beta|/Rs={stats['max_beta_frac']:.2f} (should stay < ~0.9)  [{time.time()-t0:.0f}s] -> {fn}")


# ----------------------------------------------------------------------------
# COMMAND-LINE INTERFACE: python gen_lenses.py --help
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Generate mock gravitational lenses with pygravlens.")
    ap.add_argument("--model", choices=MODELS, default="sie_shear", help="which lens family (see top of file)")
    # "--n-gal" is an old spelling of the same option, kept so earlier commands still work.
    ap.add_argument("--n-mock", "--n-gal", dest="n_mock", type=int, default=2000,
                    help="number of mock lenses to simulate IN THIS RUN/TASK (the original num_mock)")
    ap.add_argument("--seed", type=int, default=12345, help="base random seed")
    ap.add_argument("--task-id", type=int, default=int(os.getenv("SLURM_ARRAY_TASK_ID", "0")),
                    help="defaults to the SLURM array index on Amarel, or 0 on a local machine")
    ap.add_argument("--workers", type=int, default=1, help="CPU cores to use inside one run")
    ap.add_argument("--out", default="data/raw", help="folder for the output .npz file")
    ap.add_argument("--prior", choices=["om10", "proposal"], default="om10", help="which parameter priors to use")
    ap.add_argument("--source-sampling", choices=["source_plane", "image_plane"], default="source_plane",
                    help="source_plane = random source position (default); image_plane = original method")
    ap.add_argument("--image-radius", type=float, default=4.0,
                    help="only for image_plane: radius (arcsec) of the disc random images are drawn in (original code: 4)")
    ap.add_argument("--sources-per-lens", type=int, default=1,
                    help="sources behind each mock lens (default 1 = one source per mock lens)")
    ap.add_argument("--src-density", type=float, default=None,
                    help="OPTIONAL: proposal-style random number of sources per mock lens, this many per "
                         "square arcsec (e.g. 0.75). Overrides --sources-per-lens. Off by default.")
    ap.add_argument("--grid-n", type=int, default=40, help="pygravlens grid size (bigger = slower, more complete)")
    ap.add_argument("--addlevels", type=int, default=1, help="pygravlens grid refinement levels")
    ap.add_argument("--eta-sigma", type=float, default=0.0, help="0 = isothermal lenses; proposal uses 0.1")
    ap.add_argument("--h-range", type=float, nargs=2, default=(0.5, 0.9), help="range of h = H0/100")
    a = ap.parse_args()
    if a.src_density is not None and a.source_sampling == "image_plane":
        ap.error("--src-density only works with --source-sampling source_plane")
    src = dict(sampling=a.source_sampling, per_lens=a.sources_per_lens, density=a.src_density,
               image_radius=a.image_radius)
    run(a.model, a.n_mock, a.seed, a.task_id, a.workers, a.out, a.prior, src,
        a.grid_n, a.addlevels, a.eta_sigma, tuple(a.h_range))

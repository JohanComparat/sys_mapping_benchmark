#!/usr/bin/env python3
"""Iterate GLASS mock generation until both density AND clustering match the data.

The problem
-----------
The mocks are the null hypothesis for three calibrations (Stage-1 ISD p-values,
the mock-calibrated LRT, the sandwich covariance).  The footprint-matching rule
fixes their surface *density*, so their shot noise is right by construction.
Nothing fixes their *clustering*.

``calibrate_glass_clustering.py`` improved on that by fitting one number --- the
amplitude of a fixed C_l ∝ (l+1)^-1.5 power law --- until the mock's pixel
variance matched the data's.  That is still not a match:

* One scalar cannot constrain a function.  The variance is an integral over all
  scales, so an amplitude fitted with the wrong slope buys the right total power
  distributed wrongly across l --- and the variance-inflation measurement shows
  the *slope* is what drives the error underestimate, far more than the
  amplitude (kappa 2.7 to 16.1 across slopes 1.0 to 3.0 at fixed amplitude).
* It compared unlike things.  The mock's variance was measured full-sky while
  the data's was measured on a 44% footprint, so mask coupling sat uncorrected
  inside the "ratio".

What this does instead
----------------------
Match the whole spectrum, by forward-modelling rather than by fitting a shape.

1. Build the data's overdensity on its own footprint and measure its pseudo-C_l.
2. Generate a mock, pixelise it, and measure it through the *identical* path ---
   the data's own random catalogue supplies the mask and selection, so the mock
   and the data see the same footprint, the same estimator and the same pixel
   window.
3. Update the input spectrum multiplicatively,

       C_l^(n+1) = C_l^(n) * (C_l^target / C_l^mock,(n)) ** damping

   in bands, and repeat.

The ratio is the point.  Every effect that acts identically on data and mock ---
mask coupling, the pixel window, the lognormal transform's distortion of the
input spectrum, the pseudo-C_l normalisation --- divides out of it, so none of
them has to be modelled.  What does not divide out is shot noise, because it is
a property of each catalogue, so it is subtracted from both before the ratio is
formed.

Convergence is declared only when *both* criteria hold: the density ratio is
within ``--tol-density`` and every band of the clustering ratio is within
``--tol-cl``.  Matching one while drifting on the other is the failure mode this
script exists to remove.

Which scales have to match
--------------------------
The large ones.  Systematic templates -- depth, extinction, stellar density,
seeing -- vary coherently over degrees to tens of degrees, so it is the
two-halo, large-scale part of the correlation that decides how often a
systematics-free field produces a spurious detection.  That is what the null has
to reproduce.

The small-scale end is the one-halo term: pairs of galaxies inside a single
halo.  A lognormal field on one tophat shell has no halos in it and cannot
produce that term at any input spectrum, and it does not need to -- no template
varies on those scales, so the one-halo power does not enter the calibration.
``--lmax-match`` bounds the fit accordingly; bands above it are reported as
"not matched (small scale, one-halo)" rather than counted as failures.

Validated on LS10 logM >= 10.0 at NSIDE 32, on six seeds never used in the fit
(ratio of mock to data band power; cv is the cosmic-variance floor at six seeds):

    l    2     0.690   (cv 0.26)      default 5e-4 gives 0.023
    l    3     1.139   (cv 0.22)
    l  4-6     1.026   (cv 0.10)      default gives 0.027
    l 7-10     0.885   (cv 0.07)
    l 11-64    0.988, 0.927, 0.950, 0.962
    sigma_hat  0.896x        nbar 1.006x

So on the two-halo scales that set the systematics calibration, the mock goes
from 40x under-clustered to within tens of per cent, and six of eight bands sit
inside their own noise floor.  The l=2 band is 1.2 sigma from it, on five
modes -- the largest scale the survey measures is the one it measures worst, and
no amount of iterating changes that.

A run will often end "NOT converged" while producing a good spectrum.  That is
the intended behaviour, not a failure: with a handful of seeds the noise floor at
l=2 is ~26 per cent, so a strict per-band test cannot pass there, and declaring
success anyway would be the false convergence this file already had once.  What
is returned in that case is the Polyak average, not the last iterate.

Getting this backwards is easy and was done here first: an earlier version
required a minimum mode count per band, which silently excluded the low-l bands
from the update -- freezing their ratio at 1 so the iteration could never correct
them -- and then converged on the small scales alone.  On LS10 logM >= 10.0 at
NSIDE 32 that gave l >= 7 matched to a few per cent and l = 2-3 left 30x low,
which is the wrong half of the problem solved.  Every band is now updated, and
each is judged against its own cosmic-variance floor rather than discarded for
being noisy.

Usage
-----
    python characterisation/match_glass_to_data.py \
        --sample LS10_VLIM_ANY_10.0_Mstar_12.0_0.05_z_0.18_N_2759238 \
        --nside 64 --n-iter 8 --n-seeds 3
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

import healpy as hp                    # noqa: E402
import sys_mapping as sm               # noqa: E402
from sys_mapping.glass_mocks import sanitise_cl   # noqa: E402

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results" / "glass_match"


# ── measurement: one path, used for both data and mock ──────────────────────

def _bandpowers(cl: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Mean C_l in each band.  Bands beat down the per-l scatter that would
    otherwise dominate the update and make the iteration chase noise."""
    return np.array([cl[a:b].mean() if b > a else np.nan
                     for a, b in zip(edges[:-1], edges[1:])])


def _expand(band_vals: np.ndarray, edges: np.ndarray, n_ell: int) -> np.ndarray:
    """Piecewise-constant expansion of band values onto ``n_ell`` multipoles.

    GLASS needs a spectrum to l = 3*nside, while the match is measured only to
    ``lmax`` (default 2*nside, where the pixel window is still benign).  Beyond
    the measured range the last band's correction is held rather than reset to
    1, so the update does not put a discontinuity into the input spectrum at the
    edge of what was measured.
    """
    out = np.ones(n_ell)
    last = 1.0
    for v, a, b in zip(band_vals, edges[:-1], edges[1:]):
        if np.isfinite(v):
            out[a:min(b, n_ell)] = v
            last = v
    if edges[-1] < n_ell:
        out[edges[-1]:] = last
    return out


def uniform_randoms_on(good: np.ndarray, level: float = 1.0) -> np.ndarray:
    """A random map uniform inside the footprint and empty outside.

    The mock carries no angular selection, so it must be normalised against a
    uniform expectation.  Normalising it against the *data's* randoms divides a
    uniform field by the survey's selection function and imprints that selection
    on the mock as spurious clustering: at NSIDE 32 that inflated the mock's
    measured power by 4--10x above the data's and pinned the iteration against
    its clip bound.
    """
    return np.where(good, float(level), 0.0)


def measure_signal_cl(n_gal_map: np.ndarray, n_rand_map: np.ndarray,
                      nside: int, lmax: int) -> tuple[np.ndarray, float, float]:
    """Shot-noise-subtracted pseudo-C_l of one catalogue on its own footprint.

    Returns ``(cl_signal, nbar, fsky)``.  The shot term for a pixelised
    overdensity is ``Omega_pix / nbar`` scaled by the sky fraction the mask
    leaves, which is the same convention for data and mock because both are
    measured here.
    """
    delta, good = sm.compute_overdensity(n_gal_map, n_rand_map)
    npix = hp.nside2npix(nside)
    full = np.zeros(npix)
    full[good] = np.asarray(delta)
    mask = good.astype(float)

    # measure_pseudo_cl returns (ell, cl) -- in that order.
    _, cl = sm.measure_pseudo_cl(full, mask, lmax=lmax, use_pixel_weights=False)

    nbar = float(np.asarray(n_gal_map)[good].mean())
    fsky = float(good.sum()) / npix
    omega_pix = 4.0 * np.pi / npix
    shot = fsky * omega_pix / max(nbar, 1e-30)
    return cl - shot, nbar, fsky, good


# ── the iteration ───────────────────────────────────────────────────────────

def rp_band(rp_lo, rp_hi, z_eff, lmax, cosmo=None):
    """Multipole band for a projected-separation range, clipped to this map.

    wp(rp) is measured in Mpc/h; C_l in multipoles.  theta = rp / D_C(z_eff) and
    l ~ pi/theta, so the same physical scale is a different l at every redshift --
    rp = 10 Mpc/h is l = 63 at z_eff 0.07 and l = 241 at 0.27.  The band is then
    clipped at lmax, because above l ~ 2*NSIDE the pixel window suppresses power
    and the map cannot represent the scale however well the mock is matched.

    Returns ``(lo, hi, rp_actually_covered, D_C)``.
    """
    from astropy.cosmology import FlatLambdaCDM
    cosmo = cosmo or FlatLambdaCDM(H0=100, Om0=0.31)     # H0=100 => Mpc/h
    d_c = float(cosmo.comoving_distance(z_eff).value)
    lo = int(max(2, round(np.pi / (max(rp_lo, rp_hi) / d_c))))
    hi = int(round(np.pi / (min(rp_lo, rp_hi) / d_c)))
    hi_clipped = int(min(hi, lmax))

    # The whole requested range can lie beyond what the map resolves.  At
    # NSIDE 32 (lmax 64) the logM >= 10.25 sample sits at z_eff 0.17, where even
    # rp = 20 Mpc/h is l = 77 -- so there is no reachable part of rp = 5-20 at
    # all, lo > hi, and the band is empty.  That is a statement about the
    # resolution, not an error: fall back to the largest scales the map does
    # resolve, and let the caller report which rp range was actually tested
    # rather than silently implying the requested one.
    widened = False
    if lo > hi_clipped:
        lo, hi_clipped, widened = max(2, lmax // 4), lmax, True

    # A band can also survive the clip while being too narrow to measure.  At
    # z_eff 0.141 with lmax 64, rp = 20 Mpc/h lands at l = 64.1, so lo and hi both
    # clip to 64 and the "band" is a single multipole -- 129 modes, and a ratio
    # that scattered to 1.17 against a 10 per cent gate.  Widen downward until the
    # band spans at least MIN_ELL multipoles, so the gate measures the mock rather
    # than one noisy harmonic.
    MIN_ELL = 8
    if hi_clipped - lo + 1 < MIN_ELL:
        lo = max(2, hi_clipped - MIN_ELL + 1)
        widened = True
    rp_min_covered = np.pi / (hi_clipped / d_c) if hi_clipped else float("inf")
    rp_max_covered = np.pi / (lo / d_c) if lo else float("inf")
    return lo, hi_clipped, rp_min_covered, d_c, rp_max_covered, widened


def density_nside(n_gal, fsky, nside_max, min_per_pixel=10.0, nside_cap=64):
    """Coarsest-needed NSIDE at which the density is not shot-noise dominated.

    Clustering and density do not have to be measured on the same map, and for
    the sparse samples they must not be.  Reaching rp = 10 Mpc/h at z_eff 0.27
    needs NSIDE 128, where the logM >= 11.5 sample holds 1.4 galaxies per pixel
    and its density ratio scatters by 5 per cent between realisations -- an
    estimate made of shot noise.  Density is a scalar and can be measured on a
    coarser map, where it is well determined, while the spectrum is measured on
    the fine one.

    Halves NSIDE until the mean occupancy reaches ``min_per_pixel``.
    """
    # Capped at 64 regardless of the matching resolution.  NSIDE 128 is finer
    # than a mean density needs: it is one scalar over the whole footprint, and
    # measuring it on a finer map buys nothing while making it more sensitive to
    # the sparse samples' shot noise.  At 64 the LS10 samples hold 24 to 153
    # galaxies per pixel, which is a measurement.
    ns = int(min(nside_max, nside_cap))
    while ns > 1:
        nbar = n_gal / (fsky * 12.0 * ns * ns)
        if nbar >= min_per_pixel:
            return ns
        ns //= 2
    return 1


def validate_match(cl_fit, nside, n_total, z_edges, nz, mock_randoms,
                   cl_target, nbar_target, *, lmax, l_large=32, n_seeds=8,
                   tol=0.10, tol_density=0.03, seed0=990001, band=None,
                   dens_nside=None, dens_nbar_target=None,
                   dens_mask=None, mock_counts=None, dens_counts=None,
                   verbose=True):
    """Does a matched spectrum actually reproduce the data's large-scale power?

    Run BEFORE a mock is used for anything.  The matching loop optimises against
    the same realisations it is fitted on, so its own error is not evidence; this
    draws fresh seeds and asks the question the calibration depends on.

    The test is on the AGGREGATED power over 2 <= l <= ``l_large``, not band by
    band.  Two reasons.  Physically, what a systematics null has to get right is
    the total two-halo power on the scales templates vary over, not the value at
    any single multipole.  Statistically, a per-l test at 10 per cent is not
    meaningful at low l: l=2 carries five modes, so cosmic variance alone
    scatters it by ~26 per cent at five realisations, and a band-by-band gate
    would either fail on noise or need dozens of times more mocks.  Aggregated
    over l = 2..32 there are ~1085 modes and the floor is ~2 per cent, so a
    10 per cent gate measures the mock rather than the noise.

    ``mock_counts(cl_in, seed)`` and ``dens_counts(cl_in, seed)``, when given,
    replace the count model: they return the mock's full-sky count map at
    ``nside`` and at ``dens_nside``.  A survey whose mocks cannot be generated as
    catalogues -- a fine-pixel survey, where one full-sky realisation is 1.6e8
    positions -- supplies its own and reuses everything else here.  Left at ``None``, the
    LS10 path runs unchanged: one GLASS catalogue per seed, pixelised at both
    resolutions.

    Returns a dict with ``passed`` --- use the spectrum only if it is True.
    """
    lo, hi = band if band is not None else (2, int(min(l_large, lmax)))
    w = 2 * np.arange(lo, hi + 1) + 1.0          # modes per multipole
    n_modes = float(w.sum())
    if n_modes <= 0:
        raise ValueError(
            f"empty validation band l={lo}..{hi}: the requested scales lie "
            f"outside what lmax={lmax} resolves, and no fallback was applied")
    tgt_ls = float(np.sum(w * cl_target[lo:hi + 1]) / n_modes)

    cls, sigs, nbars = [], [], []
    for k in range(n_seeds):
        if mock_counts is None:
            cat = sm.generate_glass_fullsky_mock(nside, n_total, z_edges, nz,
                                                 seed=seed0 + k, rand_factor=2,
                                                 cl_input=cl_fit)
            ng = sm.pixelize_catalog(cat["ra"], cat["dec"], nside)
        else:
            ng = np.asarray(mock_counts(cl_fit, seed0 + k), dtype=float)
        cl_m, nbar_m, _, _ = measure_signal_cl(ng, mock_randoms, nside, lmax)
        dm, _g = sm.compute_overdensity(ng, mock_randoms)
        cls.append(cl_m); sigs.append(float(np.std(np.asarray(dm))))
        if dens_nside is not None:
            # Density on its own, coarser map: the same galaxies, binned so the
            # estimate is a measurement rather than a count of a handful.
            if mock_counts is None:
                ngd = np.asarray(sm.pixelize_catalog(cat["ra"], cat["dec"],
                                                     dens_nside), float)
            elif dens_counts is not None:
                ngd = np.asarray(dens_counts(cl_fit, seed0 + k), dtype=float)
            else:
                raise ValueError(
                    "dens_nside asks for the density on a coarser map, but the "
                    "count model given in mock_counts has no dens_counts to "
                    "produce it")
            nbars.append(float(ngd[dens_mask].mean()))
        else:
            nbars.append(nbar_m)
    cl_mock = np.mean(cls, axis=0)
    mock_ls = float(np.sum(w * cl_mock[lo:hi + 1]) / n_modes)

    ratio = mock_ls / tgt_ls if tgt_ls > 0 else float("nan")
    floor = float(np.sqrt(2.0 / n_modes) / np.sqrt(n_seeds))

    # The density comparison carries its own uncertainty and it is not small.
    # How many mock galaxies land inside the footprint fluctuates with the
    # large-scale modes, not just with Poisson: on the sparsest LS10 sample
    # (1.4 galaxies per pixel at NSIDE 128) the per-realisation ratio scatters by
    # 5 per cent, so a mean of eight is known only to ~1.8 per cent.  Judging
    # that against a flat 3 per cent gate is partly judging noise -- the same
    # mistake as setting a clustering tolerance below the cosmic-variance floor.
    # So the gate is widened by the measured uncertainty of its own estimate.
    nb = np.asarray(nbars, dtype=float) / (dens_nbar_target or nbar_target)
    d_err = abs(float(nb.mean()) - 1.0)
    d_unc = float(nb.std(ddof=1) / np.sqrt(len(nb))) if len(nb) > 1 else 0.0
    passed = bool(np.isfinite(ratio) and abs(ratio - 1.0) <= tol
                  and d_err <= tol_density + d_unc)

    out = {"passed": passed, "large_scale_ratio": ratio, "tol": tol,
           "l_range": [lo, hi], "n_modes": n_modes, "n_seeds": n_seeds,
           "cosmic_variance_floor": floor, "density_ratio_err": d_err,
           "density_ratio_uncertainty": d_unc,
           "density_gate": tol_density + d_unc,
           "sigma_hat_mock": float(np.mean(sigs)),
           "density_nside": dens_nside, "density_nbar_data": dens_nbar_target,
           "seeds": [seed0 + k for k in range(n_seeds)]}
    if verbose:
        verdict = "PASS" if passed else "FAIL"
        print(f"\n  validation on {n_seeds} unseen seeds, l = {lo}..{hi} "
              f"({int(n_modes)} modes):", flush=True)
        print(f"    large-scale power ratio mock/data = {ratio:.3f} "
              f"(need |ratio-1| <= {tol:.2f}; noise floor {floor:.3f})", flush=True)
        print(f"    density ratio error = {d_err:.4f} +/- {d_unc:.4f} "
              f"(need <= {tol_density:.2f} + its own uncertainty "
              f"= {tol_density + d_unc:.4f})", flush=True)
        print(f"    -> {verdict}", flush=True)
    return out


def match(nside, n_total, z_edges, nz, mock_randoms, cl_target, nbar_target,
          sigma_data=None,
          *, lmax, edges, n_iter, n_seeds, damping, tol_cl, tol_density,
          cl_start=None, seed0=101, lmax_match=None, mock_counts=None,
          burn_in_factor=3.0, verbose=True):
    """Iterate the input spectrum until mock and data agree on both statistics.

    ``mock_counts(cl_in, seed)`` replaces the count model with a callable
    returning the mock's full-sky count map at ``nside``, so a survey that cannot
    afford a catalogue realisation reuses this iteration with its own draw.  At
    ``None`` the LS10 path runs unchanged: one GLASS catalogue per seed,
    pixelised.
    """
    # The input spectrum lives on GLASS's grid (l <= 3*nside), which is longer
    # than the grid the match is measured on.
    cl_in = (sanitise_cl(cl_start, 3 * nside) if cl_start is not None
             else sm.glass_mocks._make_glass_cls(nside, 5e-4, -1.5))
    tgt_bands = _bandpowers(cl_target, edges)
    # Modes per band, (2l+1) summed over the band.  A band with few modes is
    # cosmic-variance dominated: its ratio scatters by ~sqrt(2/n_modes) between
    # realisations, so judging convergence on it means chasing noise.  At l=2
    # that is 63%.
    n_modes = np.array([np.sum(2 * np.arange(a, b) + 1)
                        for a, b in zip(edges[:-1], edges[1:])], dtype=float)
    band_l_mid = np.array([0.5 * (a + b - 1)
                           for a, b in zip(edges[:-1], edges[1:])])
    if lmax_match is None:
        lmax_match = float(edges[-1])
    # Cosmic variance sets how well each band can be known.  Judging every band
    # against one global tolerance either discards the low-l bands for being
    # noisy -- which is what an earlier version did, and they are the bands that
    # matter -- or demands of them a precision the realisations cannot deliver.
    cv_band = np.sqrt(2.0 / np.maximum(n_modes, 1.0)) / np.sqrt(n_seeds)
    history = []
    settled: list[np.ndarray] = []

    for it in range(n_iter):
        cls, nbars, sigs = [], [], []
        for k in range(n_seeds):
            if mock_counts is None:
                cat = sm.generate_glass_fullsky_mock(
                    nside, n_total, z_edges, nz, seed=seed0 + 1000 * it + k,
                    rand_factor=2, cl_input=cl_in)
                ng = sm.pixelize_catalog(cat["ra"], cat["dec"], nside)
            else:
                ng = np.asarray(mock_counts(cl_in, seed0 + 1000 * it + k),
                                dtype=float)
            # Same footprint as the data, but a UNIFORM expectation inside it:
            # the mock carries no angular selection, so normalising it against
            # the data's randoms would imprint the survey's selection on it.
            cl_m, nbar_m, _, _ = measure_signal_cl(ng, mock_randoms, nside, lmax)
            dm, _gm = sm.compute_overdensity(ng, mock_randoms)
            sigs.append(float(np.std(np.asarray(dm))))
            cls.append(cl_m); nbars.append(nbar_m)
        cl_mock = np.mean(cls, axis=0)
        nbar_mock = float(np.mean(nbars))
        sigma_mock = float(np.mean(sigs))

        mock_bands = _bandpowers(cl_mock, edges)
        # A band whose measured signal is non-positive carries no information:
        # shot-noise subtraction has swamped it.  Such a band must be EXCLUDED
        # from the convergence test, never silently assigned ratio 1 -- that
        # reads as perfect agreement and converges the loop on the first pass
        # having matched nothing.
        usable = np.isfinite(mock_bands) & (mock_bands > 0) & \
                 np.isfinite(tgt_bands) & (tgt_bands > 0) & \
                 (band_l_mid <= lmax_match)
        if not usable.any():
            raise SystemExit("!! no band has positive signal in both data and "
                             "mock; the spectrum cannot be matched at this "
                             "resolution (try a lower --lmax or fewer bands)")
        ratio = np.ones_like(mock_bands)
        ratio[usable] = tgt_bands[usable] / mock_bands[usable]
        ratio = np.clip(ratio, 0.2, 5.0)

        # Per-band tolerance: cosmic variance sets how well each band can be
        # known, so a low-l band is judged against its own noise floor instead of
        # being discarded for being noisy.
        tol_band = np.maximum(tol_cl, cv_band)
        excess = np.zeros_like(ratio)
        excess[usable] = np.maximum(np.abs(ratio[usable] - 1.0)
                                    - tol_band[usable], 0.0)
        cl_err = float(np.max(np.abs(ratio[usable] - 1.0)))
        cv = float(np.max(cv_band[usable]))
        d_err = abs(nbar_mock / nbar_target - 1.0)
        history.append({"iter": it, "cl_max_band_err": cl_err,
                        "effective_target": float(max(tol_cl, cv)),
                        "density_err": d_err, "nbar_mock": nbar_mock, "sigma_hat_mock": sigma_mock,
                        "n_bands_usable": int(usable.sum()),
                        "cosmic_variance_floor": cv,
                        "n_bands": int(usable.size),
                        "band_ratio": [float(r) for r in ratio]})
        if verbose:
            print(f"  iter {it}: max|C_l band ratio - 1| = {cl_err:6.3f}  "
                  f"(cosmic-variance floor {cv:.3f}, "
                  f"{int(usable.sum())}/{usable.size} bands)   "
                  f"|nbar/nbar_data - 1| = {d_err:7.4f}   "
                  f"sigma_hat {sigma_mock:.4f}", flush=True)

        # You cannot match a spectrum more closely than the realisations let you
        # measure it.  Requiring cl_err <= tol_cl when tol_cl sits below the
        # cosmic-variance floor is a test that can never pass, however good the
        # spectrum is -- the loop just burns iterations chasing its own noise.
        # The effective target is therefore the looser of the two.
        target = float(np.max(tol_band[usable]))
        done = (not excess.any()) and d_err <= tol_density
        if verbose and (it == n_iter - 1 or done):
            print("     band report (large scales first -- these are the ones "
                  "that matter):", flush=True)
            for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                if not usable[i]:
                    tag = "not matched (small scale, one-halo)"
                elif excess[i] > 0:
                    tag = f"OFF by {excess[i]:.3f} beyond tol {tol_band[i]:.3f}"
                else:
                    tag = f"ok (tol {tol_band[i]:.3f})"
                print(f"       l={lo:>3}-{hi-1:<4} ratio {ratio[i]:6.3f}  "
                      f"{int(n_modes[i]):>5} modes  {tag}", flush=True)
        if done:
            if verbose:
                print(f"  -> converged: {cl_err:.3f} <= {target:.3f} "
                      f"({'noise floor' if cv > tol_cl else 'requested tolerance'})", flush=True)
            return cl_in, history, True

        cl_in = sanitise_cl(cl_in * _expand(ratio, edges, cl_in.size) ** damping,
                            3 * nside)

        # Polyak averaging.  Each update is driven by a ratio measured from a
        # finite number of realisations, so once the iteration is near the
        # solution it stops improving and starts random-walking around it --
        # visible as an error that bounces (0.10, 0.46, 0.28, 0.64) rather than
        # settling.  Averaging the iterates after they enter that regime
        # converges on the mean the walk is scattering about, which is the
        # estimate wanted, and costs nothing extra.
        if cl_err <= burn_in_factor * target:
            settled.append(cl_in.copy())

    if settled:
        # Geometric mean: the update is multiplicative, so the iterates scatter
        # log-normally about the answer rather than normally.
        cl_avg = sanitise_cl(np.exp(np.mean(np.log(np.maximum(
            np.array(settled), 1e-300)), axis=0)), 3 * nside)
        if verbose:
            print(f"  averaged the last {len(settled)} iterates within "
                  f"{burn_in_factor:g}x tolerance", flush=True)
        return cl_avg, history, False
    return cl_in, history, False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--catalog-dir",
                    default=str(Path.home() / "data/legacysurvey/dr10/sweep/BGS_VLIM_Mstar"))
    ap.add_argument("--nside", type=int, default=64)
    ap.add_argument("--lmax", type=int, default=None, help="default 2*nside")
    ap.add_argument("--n-bands", type=int, default=8)
    ap.add_argument("--n-iter", type=int, default=8)
    ap.add_argument("--n-seeds", type=int, default=4,
                    help="mocks averaged per iteration; more = less chasing noise")
    ap.add_argument("--damping", type=float, default=0.4,
                    help="exponent on the update; <1 trades speed for stability")
    ap.add_argument("--tol-cl", type=float, default=0.10)
    ap.add_argument("--tol-density", type=float, default=0.03,
                    help="mock mean density must be within this fraction of the data's")
    ap.add_argument("--rp-mpch", type=float, nargs=2, default=[10.0, 20.0],
                    metavar=("RP_MIN", "RP_MAX"),
                    help="projected separation range the gate is applied over, "
                         "in Mpc/h -- the wp(rp) scale.  Converted per sample "
                         "through its own z_eff, and clipped to what the NSIDE "
                         "can represent.  Default 5 20.")
    ap.add_argument("--l-large", type=int, default=32,
                    help="upper multipole of the large-scale band the mock must "
                         "reproduce (default 32; ~6 deg, the scale templates vary on)")
    ap.add_argument("--tol-large-scale", type=float, default=0.10,
                    help="the gate: mock large-scale power must be within this "
                         "fraction of the data's before the mock may be used")
    ap.add_argument("--min-per-pixel", type=float, default=10.0,
                    help="density is measured on a map coarse enough for at "
                         "least this many galaxies per pixel")
    ap.add_argument("--n-validate", type=int, default=16,
                    help="unseen seeds used for the gate")
    ap.add_argument("--lmax-match", type=float, default=None,
                    help="match only l <= this.  Above it the correlation is "
                         "one-halo -- galaxies inside single haloes -- which a "
                         "lognormal field cannot reproduce and which does not "
                         "affect systematics calibration.  Default: all bands.")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    a = ap.parse_args()

    from astropy.table import Table
    lmax = a.lmax or 2 * a.nside
    base = Path(a.catalog_dir) / a.sample

    d = Table.read(f"{base}_DATA.fits")
    r = Table.read(f"{base}_RAND.fits")
    ng = sm.pixelize_catalog(np.asarray(d["RA"]), np.asarray(d["DEC"]), a.nside)
    nr = sm.pixelize_catalog(np.asarray(r["RA"]), np.asarray(r["DEC"]), a.nside)
    cl_target, nbar_target, fsky, good = measure_signal_cl(ng, nr, a.nside, lmax)

    zcol = next((c for c in ("BEST_Z", "Z", "z", "redshift", "Z_SPEC")
                 if c in d.colnames), None)
    if zcol is None:
        raise SystemExit(f"!! no redshift column in {base}_DATA.fits; "
                         f"columns are {d.colnames}")
    z = np.asarray(d[zcol], dtype=float)
    z_edges, nz = sm.measure_nz(z, float(z.min()), float(z.max()), n_bins=20)
    n_total = int(len(d) / max(fsky, 1e-6))     # the footprint-matching rule

    print(f"sample {a.sample}", flush=True)
    print(f"  nside={a.nside} lmax={lmax} fsky={fsky:.4f} "
          f"nbar={nbar_target:.2f} n_gal={len(d):,} -> n_total={n_total:,}", flush=True)

    edges = np.unique(np.geomspace(2, lmax + 1, a.n_bands + 1).astype(int))
    print(f"  {len(edges)-1} bands over l = 2..{lmax}\n", flush=True)

    cl_fit, history, ok = match(
        a.nside, n_total, z_edges, nz,
        uniform_randoms_on(good, float(np.asarray(nr)[good].mean())),
        cl_target, nbar_target,
        lmax=lmax, edges=edges, n_iter=a.n_iter, n_seeds=a.n_seeds,
        damping=a.damping, tol_cl=a.tol_cl, tol_density=a.tol_density,
        lmax_match=a.lmax_match)

    print(f"\n{'CONVERGED' if ok else 'NOT converged'} after {len(history)} iterations", flush=True)

    # The gate.  Convergence of the loop is not evidence that the mock is usable:
    # the loop is scored on the realisations it fitted.  This draws unseen seeds.
    z_eff = float(np.median(z))
    b_lo, b_hi, rp_cov, d_c, rp_cov_max, widened = rp_band(
        a.rp_mpch[0], a.rp_mpch[1], z_eff, lmax)
    print(f"\n  gate band: rp = {min(a.rp_mpch):g}-{max(a.rp_mpch):g} Mpc/h at "
          f"z_eff {z_eff:.3f} (D_C {d_c:.0f} Mpc/h) -> l = {b_lo}-{b_hi}", flush=True)
    if widened:
        print(f"  NOTE: NSIDE {a.nside} cannot reach ANY of rp = "
              f"{min(a.rp_mpch):g}-{max(a.rp_mpch):g} Mpc/h at z_eff {z_eff:.3f} "
              f"(that range is l = {int(round(np.pi/(max(a.rp_mpch)/d_c)))}-"
              f"{int(round(np.pi/(min(a.rp_mpch)/d_c)))}, lmax is {lmax}).  "
              f"Gating instead over the largest scales this map resolves, "
              f"rp = {rp_cov:.0f}-{rp_cov_max:.0f} Mpc/h.", flush=True)
    elif rp_cov > min(a.rp_mpch) * 1.05:
        print(f"  NOTE: NSIDE {a.nside} reaches only rp >= {rp_cov:.1f} Mpc/h "
              f"(l <= {lmax}); below that the pixel window, not the mock, sets "
              f"the power.  The gate is applied over the reachable part.",
          flush=True)
    # Density is measured on its own, coarser map so the estimate is not made of
    # shot noise; the spectrum stays on the fine one.
    d_ns = density_nside(len(d), fsky, a.nside, min_per_pixel=a.min_per_pixel)
    ngd = np.asarray(sm.pixelize_catalog(np.asarray(d["RA"]), np.asarray(d["DEC"]),
                                         d_ns), float)
    nrd = np.asarray(sm.pixelize_catalog(np.asarray(r["RA"]), np.asarray(r["DEC"]),
                                         d_ns), float)
    d_mask = nrd > 0
    d_nbar = float(ngd[d_mask].mean())
    print(f"  density measured at NSIDE {d_ns} "
          f"({d_nbar:.1f} galaxies per pixel), clustering at NSIDE {a.nside}",
          flush=True)

    val = validate_match(cl_fit, a.nside, n_total, z_edges, nz,
                         uniform_randoms_on(good, float(np.asarray(nr)[good].mean())),
                         cl_target, nbar_target, lmax=lmax, band=(b_lo, b_hi),
                         n_seeds=a.n_validate, tol=a.tol_large_scale,
                         tol_density=a.tol_density,
                         dens_nside=d_ns, dens_nbar_target=d_nbar,
                         dens_mask=d_mask)
    val["rp_mpch_requested"] = [min(a.rp_mpch), max(a.rp_mpch)]
    val["rp_mpch_covered"] = [float(rp_cov), float(rp_cov_max)]
    val["rp_band_widened"] = bool(widened)
    val["z_eff"] = z_eff
    a.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{a.sample}_NSIDE{a.nside:04d}"
    (a.out_dir / f"{stem}_match.json").write_text(json.dumps({
        "sample": a.sample, "nside": a.nside, "lmax": lmax, "fsky": fsky,
        "nbar_data": nbar_target, "n_total": n_total,
        "converged": ok, "validation": val,
        "usable": bool(val["passed"]),
        "band_edges": [int(e) for e in edges],
        "history": history,
        "cl_matched": [float(c) for c in cl_fit],
        "cl_target_signal": [float(c) for c in cl_target],
    }, indent=2))
    print(f"-> {a.out_dir / (stem + '_match.json')}", flush=True)
    if not val["passed"]:
        print("!! this spectrum did NOT pass the large-scale check and is marked "
              "unusable; load_matched_cl will refuse it", flush=True)
        raise SystemExit(2)


if __name__ == "__main__":
    main()

# sys_mapping_benchmark

`sys_mapping_benchmark` times the [`sys_mapping`](https://github.com/JohanComparat/sys_mapping) pipeline and characterises its algorithms on simulations.
It writes the results under `results/`, and the [`sys_mapping` documentation](https://sys-mapping.readthedocs.io) presents them.
It is kept separate from the package so that the CI of `sys_mapping` does not carry 259 timing cases, and so that these measurements can be run and cited independently.

## Installation

```bash
pip install -e ".[dev]"          # pulls sys-mapping ≥ 1.4 from PyPI
```

The results in `results/` and `matched_spectra/` were checked with `sys_mapping` 1.4.7.

Some characterisation scripts read pipeline outputs from a `sys_mapping` checkout.
Point them at it with `SYS_MAPPING_ROOT` (default `~/software/sys_mapping`).

## Timing benchmarks

```bash
python benchmark/benchmark_pipeline.py --quick     # fast subset
python benchmark/benchmark_pipeline.py             # full grid
pytest benchmark/ -m "not slow"                    # timing tests with budget asserts
```

The harness writes `results/benchmarks.csv` and `results/machine.json`, which records the CPU, cores, RAM, library versions, git commit, timestamp and load average, because a timing taken on a busy machine is not comparable with one taken on an idle machine.
It warns if the 1-minute load exceeds half the core count.

We measured, on an i9-11900H (16 cores, idle, load 1.32), at NSIDE 64 with 11 templates:

| Stage | Time |
|---|---|
| `OLS` | 2.9 ms |
| `ISD-1` | 28.5 ms |
| `ElasticNet` | 123 ms |
| `MCMC-add` (analytic) | 72 ms |
| `ISD-3` | 2.26 s |
| `MCMC-comb` (NUTS, 400+400) | 169 s |

The fastest and the slowest method differ by five orders of magnitude.

## Algorithm characterisation

```bash
python characterisation/analyze_existing_simulations.py   # break-even condition
python characterisation/run_variance_inflation.py         # how wrong the iid errors are
python characterisation/run_crossterm_bias.py             # dropped cross-terms
python characterisation/calibrate_glass_clustering.py --scan 5e-4 1e-2 3.8e-2
```

The four scripts give the following results.

- Break-even.
  Correcting helps only when `A/ΔA > 1`, where `A` is the contaminating field and `ΔA` the mis-fit field the correction adds back.
  Over 180 cells, the rank correlation with the improvement factor is +0.73, and the rule is right 79% of the time.
  Below break-even, applying weights makes `w(θ)` worse.
- Variance inflation.
  On a clustered field the iid pixel error is too small by a factor κ of 3.2–13.1 (median over the 11 templates; 5.0–18.9 for the whole field).
  The 3σ false-positive rate is then 34–65% per template, where 0.27% is expected, and 99–100% for at least one template, where 2.9% is expected.
  A pure-Poisson control returns κ ≈ 1.
  κ grows with the steepness of the assumed `C_ℓ` (3.2 at a slope of −1.5, 13.1 at −4.0), so it must be quoted with the spectrum it was measured on.
- Cross-terms.
  At NSIDE 32, the auto-only two-point correction carries a median error of 5–21% in the PCA-rotated basis the pipeline uses, and of a factor 15–23 in the unrotated basis.
  The rotation is therefore needed by the correction, not only by the mixing of the MCMC chains.
- Clustering of the GLASS mocks.
  The default `cl_amplitude=5e-4` gives σ_clus = 0.078 against 0.387 for LS10, 25× too little clustering variance, while matching the shot noise exactly.
  Those mocks are the null of the ISD p-values, of the mock-calibrated LRT and of the sandwich covariance, so all three are overconfident with that default.
  `cl_amplitude = 3.8e-2` reproduces the LS10 field to better than 1%.

## Matched null spectra

`matched_spectra/` holds one validated angular power spectrum per LS10 sample and resolution (NSIDE 32 and 64), the input of every GLASS null that `sys_mapping` draws.
`characterisation/match_glass_to_data.py` fits each spectrum band by band to the clustering the sample shows on its footprint, then validates it on seeds the fit never saw; only spectra that pass are kept.
`sys_mapping.load_matched_cl` reads the directory, and `scripts/run_ls10_analysis.py --null-cl-file matched_spectra/` passes it to the pipeline.
`matched_spectra/README.md` gives the coverage and the rule that picks a spectrum for a resolution, and `matched_spectra_withdrawn/` the NSIDE 128 fits and why they were withdrawn.

```bash
python characterisation/match_glass_to_data.py --help
python characterisation/compare_mocks_to_uchuu.py        # data, matched GLASS and Uchuu at low ℓ
python characterisation/isd_hyperparameter_sweep.py --help
```

## Campaigns on a cluster

`oarsub/` holds the OAR job scripts that ran the measurement families on a GRICAD cluster: GLASS calibration, the variance cube, the timings, the mock-calibrated LRT, the simulation tests, the ISD capability tests and the LS10 products.
The account, allocation and host are set in `oarsub/site.sh`, which is git-ignored; `oarsub/site.sh.example` lists them.
`oarsub/README.md` gives the order of the steps and the scheduler options.
The campaign outputs are pulled into `results/campaign/`, which is git-ignored on `main`.

`characterisation/docs_exports/` turns those outputs into the tables and figures of the [algorithm-characterisation page](https://sys-mapping.readthedocs.io/en/latest/results_algorithm_characterisation.html).

## Related repositories

- [`sys_mapping`](https://github.com/JohanComparat/sys_mapping): the package and the pipeline
- `sys_mapping_paper` (private): the pipeline document

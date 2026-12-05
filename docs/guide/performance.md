# GPU and performance

## Where the time goes

| Stage | Cost driver | Typical |
|---|---|---|
| period search | least squares per trial period ([Speed](period-search.md#speed-cpu-and-gpu)) | seconds (single apparition); 15 min for ±5 % around a period with 25,000 points over 40 years |
| global layer | likelihood calls × (shape optimisation + Laplace step) | ~20 calls/s per core for 334 points; 4,000–60,000 calls |
| hybrid layer | NUTS gradients, 60–130 leapfrog steps per iteration | ~10 ms per gradient (16 × 32 mesh) |

On the 2-core machine used for the [examples](../examples/index.md), a 4,000-call global run of
K03Q21N took under five minutes, and finishing it to convergence took 19,000 calls in total.

## Devices

lcinv configures JAX before it is imported (`lcinv.jaxenv`):

- **Preallocation is off** (`XLA_PYTHON_CLIENT_PREALLOCATE=false`). By default JAX takes about
  75 % of GPU memory in every process, and the global layer's worker pool would fail with
  `CUDA_ERROR_OUT_OF_MEMORY`. `--gpu-preallocate` restores the JAX default.
- `--device {auto,cpu,gpu}` selects the platform of the main process; `--gpu-mem-fraction F`
  caps the memory per process.
- `--worker-device {cpu,gpu,auto}` (global layer and binary, default `cpu`) sets the platform of
  the pool workers. The convex likelihood is small, so CPU workers in parallel are usually faster
  than several processes queueing on one GPU.
- **CPU workers are single-threaded** (`--worker-threads`, default 1). Otherwise every worker
  starts XLA and BLAS thread pools as large as the machine, and `--npool 16` runs hundreds of
  threads that mostly wait on each other. Keep `npool × worker-threads` at or below the number of
  physical cores.
- **NUTS chains** run in parallel on CPU host devices, or vectorised on one GPU.

Recommended on a GPU workstation:

```bash
python run_target.py 45 --hybrid --npool 8 --device cpu --hybrid-args="--device gpu --chains 4"
```

The first line of every run shows what JAX is using:

```text
JAX 0.12.0.1 backend=cpu devices=1 [cpu] preallocate=false
```

## Making the global layer faster

- More workers (`--npool`): each `rslice` worker runs its own slice chain.
- Fewer live points for exploration, more for the final run: `--nlive 100` maps the spin states
  quickly; `--nlive 400 --dlogz 0.1` gives publication-grade results.
- Interrupted or limited runs are not lost: `--resume --extra-calls N` continues from the
  checkpoint.
- The period search runs with `--period-method grouped` by default; `--period-device gpu` moves
  it to the GPU ([Period search](period-search.md#speed-cpu-and-gpu)).
- Multi-apparition data: restrict the period search with `--search-window`
  ([Period search](period-search.md#data-spanning-several-apparitions)).

## Linear solver

Every likelihood evaluation marginalises the parameters that enter the magnitudes linearly: the
offset of every photometric group, and in absolute mode also size, albedo and colours. Two solvers
give the same result:

| `--linear-solver` | Method | Cost |
|---|---|---|
| `grouped` (default) | eliminates the group offsets from per-group sums (Schur complement) | about 1 ms for 25,000 points, whatever the number of groups |
| `dense` | full normal equations (generalised least squares) | 0.03 s with 100 groups, 0.16 s with 300, 1.1 s with 1000 |

The dense solver is the reference implementation. Use it to confirm that a result does not depend
on the elimination, or as the base for experiments that change the linear model; with more than
about 50 groups it makes runs several times slower. The option exists in `run_inversion.py`,
`run_hybrid.py` and `run_target.py`, is stored with the run and is reused when the model is
rebuilt for post-processing.

At a fixed shape the two solvers agree to rounding. A complete global-layer likelihood call can
still differ by more, because the inner shape optimisation runs for a fixed number of iterations
and amplifies rounding differences when it has not converged. If the two solvers give noticeably
different results, raise `--n-inner` rather than switching solvers. The
[third methods note](../papers.md#absolute-photometry-and-the-linear-solvers) has the derivation,
the numerical analysis and the benchmarks.

## Making the hybrid layer faster

- `--device gpu` with several `--chains` (vectorised on one GPU).
- A smaller mesh (`--nlat`) or `--lmax` for exploration; the mesh error is reported against a
  finer reference.

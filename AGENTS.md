# Repository Guidelines

## Project Structure & Module Organization
- `DOC/PRD.MD` holds the product and experiment requirements; skim it before touching code or configs.
- Code lives in `src/` (models, data, training) and Hydra configs in `conf/` (`experiment/`, `model/`, `train/`, `ema/`); keep overrides minimal.
- Store raw data under `data/ETT/` (not committed); training and sweep outputs should land in `outputs/` via Hydra’s `run.dir`/`sweep.dir`.
- Add helper scripts (download, metrics aggregation) under `scripts/`, and tests under `tests/` mirroring `src/` packages.

## Build, Test, and Development Commands
- Create an isolated env with uv (Python 3.10+): `uv venv .venv && source .venv/bin/activate && uv pip install -r requirements.txt`.
- Single run (example): `python train.py model=decomp_optcn train=horizon_96 ema=off` — hydrates defaults from `conf/` and writes logs/checkpoints to `outputs/...` (or `uv run python train.py ...` if you prefer).
- Multirun sweep: `python train.py -m train=horizon_96,train=horizon_192 model=decomp_optcn ema=on_default` — creates per-run folders under `outputs/multirun/...`.
- Current defaults tuned for ETTh1: `lr=3e-4`, `weight_decay=1e-4`, `StepLR(step_size=5, gamma=0.5)`, TCN dilation `[1,2,4,8,16,32,64]`, dropout `0.1`, channels `512`, operator bank seasonal period `168`, and a head that uses the last `horizon` timesteps (plus AR residual on last input) instead of only the final step. Override via Hydra when ablating.

## Coding Style & Naming Conventions
- Python: PEP 8 with 4-space indents; type-hint public functions; keep modules focused.
- Config keys use `snake_case`; experiment names lower-kebab (`etth1-base`, `decomp-optcn-ema`); Hydra overrides stay minimal and explicit.
- Log-friendly names for runs: include model, horizon, and whether EMA is on (e.g., `optcn-h720-ema`).

## Testing Guidelines
- Use `pytest`; name files `tests/test_*.py` and align package structure with `src/`.
- For data-heavy paths, add lightweight fixtures or small ETTh1 slices; seed deterministically (`seed: 2025`) to match the PRD.
- Add regression tests around metric computation, data windowing, and EMA application (shadow swap/restore).

## Commit & Pull Request Guidelines
- Commits: present tense, imperative, scoped (`Add EMA hook`, `Fix ETTh1 windowing`); keep them focused and rebased.
- PRs: include a short summary, linked issue/experiment, key commands run, and notable metrics (MSE/MAE by horizon). Attach run directory paths from `outputs/` and call out any Hydra overrides used.
- Screenshots or tables help when presenting metric deltas; note any changes to default configs or seeds.

## Reproducibility & Configuration Hygiene
- Keep secrets and API tokens out of configs; load via environment variables and document required names in `README` or config comments.
- Pin seeds in configs (`seed: 2025`) and prefer deterministic dataloaders when benchmarking.
- Don’t commit large artifacts; rely on `outputs/` paths plus summary tables checked in under `DOC/` when needed.

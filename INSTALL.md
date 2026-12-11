# Install and run

All installation and run commands for this project live here. The
README describes what the project does; this file is the one to follow
when actually running it.

> **Scaffold status (2026-12-10):** the `seed_oss` binding does not
> exist yet. The only runnable check today is the model-lock test
> below. The checkpoint and training sections describe the route,
> mirroring Qwen4, and become runnable as identity qualification and
> the binding land.

## Identity check (runnable today)

Use Python 3.12. This verifies the recorded base-model identity —
architecture, config facts, revision and file hashes in
`src/hermes43_sliders/model-lock.json` — with the standard library
only.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
python -m pytest -q tests/test_model_lock.py
```

## CPU check (pending the binding)

Once the binding lands, the suite will run a small native Hermes
model, train with ParticleGAN, reload RAW weights, and replay a
signed merge — the same shape as Qwen4's suite:

```bash
uv pip install --torch-backend cpu -e . pytest
python -m pytest -q
hermes-sliders inspect
hermes-sliders bind-check
```

## Native checkpoint and first run (pending qualification)

Install in a separate CUDA-enabled Python 3.12 environment. The
pinned BF16 checkpoint uses about 73 GiB of disk space. Sizing for
training (GPU class, host RAM, and whether an INT4-packed snapshot is
the training route, as it is for Qwen4) is settled at identity
qualification and recorded here when it is.

```bash
uv pip install --torch-backend auto .
export CUDA_VISIBLE_DEVICES=0
snapshot=$(hf download NousResearch/Hermes-4.3-36B --revision 3899db2b6c4b35f16bde3b570bb7dd2775d56161)
```

The training commands will use the same flags as Inkling and Qwen4.
Set `NANOGPT_API_KEY` for the prompt writer and judge.

```bash
hermes-vibe --snapshot "$snapshot" --vibe "short rhyming couplets" --out ./runs/couplets
hermes-vibe --snapshot "$snapshot" --prompt "Welcome a neighbor to the garden." \
  --adapter ./runs/couplets/slider.safetensors --strength 0
hermes-vibe --snapshot "$snapshot" --prompt "Welcome a neighbor to the garden." \
  --adapter ./runs/couplets/slider.safetensors
```

`particle-text-vibe --model hermes-4.3-36b` will use the same
workflow once the backend is registered.

## Alpha search (required before any publication)

Every fit runs the breaking-edge / best-strength search and records
the result in the adapter's safetensors metadata (`alpha`, with its
detail block), per the alpha-calibration spec in
HyperGAN/particle-sliders PR #665. Serving applies
effective dose = strength × alpha, so strength 1.0 is the searched
best. Adapters published before this rule, or without a recorded
alpha, are uncalibrated and are labelled as such.

## Merge trained Vibe sliders

```bash
particle-slider merge --model hermes-4.3-36b \
  --slider ./runs/first/slider.safetensors 1 \
  --slider ./runs/second/slider.safetensors -0.5 \
  --out ./runs/merged.safetensors
hermes-vibe --snapshot "$snapshot" --prompt "Name three colors." \
  --adapter ./runs/merged.safetensors --strength 1
```

Merged Vibe adapters preserve the two routed branches and their
signed scales. The export binds to the same native checkpoint and
targets.

# Hermes 4.3 Particle Slider

Strength-controlled Particle Sliders for
[Hermes-4.3-36B](https://huggingface.co/NousResearch/Hermes-4.3-36B),
Nous Research's 36B dense language model on the Seed-OSS architecture
(`SeedOssForCausalLM`). The text picker and `hermes-vibe` will use the
same shared Vibe workflow as
[Qwen4-35B-A3B](https://github.com/HyperGAN/qwen4-particle-slider) and
[Inkling 2 Mini](https://github.com/HyperGAN/inkling-particle-slider).
Fresh training will use the `particle-joint2-r16-v1` formulation, the
current leaderboard winner: a shared 256×4 particle bank and one shared
width-384 mixing net supplying rank-16 branches with alpha 8 and
zero-initialized up projections.

All installation and run commands live in [INSTALL.md](INSTALL.md);
this README describes what the project does and where its edges are.

## Status

**Scaffold — no trained slider exists yet.** This repo was created on
2026-12-10 to register the model line. The base checkpoint's identity
is recorded in `src/hermes43_sliders/model-lock.json` from the
published `config.json` and hub file hashes. Still ahead, in order:
identity qualification against a downloaded snapshot, the `seed_oss`
binding, and the first fit. Nothing in this repo has been trained,
and no adapter is published.

## Where the sliders will attach

Hermes 4.3 is a plain dense GQA transformer — no MoE, no linear
attention, no per-layer embeddings — so the planned binding is the
uniform one: fresh adapters attach to the four native attention
projections (`self_attn.{q_proj,k_proj,v_proj,o_proj}`) in each of the
64 decoder layers, 256 branches in total, all fed by the one shared
bank and mixing net. See [the binding design](docs/DESIGN.md) for the
verified architecture facts and the decisions still open.

## Training

Vibe judges native teacher replies, freezes the matched continuation
positions, and uses Core 0.17.0 and stock **ParticleGAN 0.17.0**,
preset `unified_v17`, to fit the distribution of continuous final-token
hidden states. The joint2 critic reads each [candidate, target,
neutral] triplet in one width-128 spectrally normalized encoder and
scores `0.5 * (J(c, t, n) - J(t, c, n))`, mean-pooled, so the target
itself scores exactly zero (σ = 0.15). Each sampled continuation
position contributes one native hidden vector. Training writes RAW
adapters and selects strength on held-out replies. KL divergence and
hidden-state distances are evaluation diagnostics.

Every fit must also run the alpha search and record its result in the
adapter's safetensors metadata (the `alpha` field), so that strength
1.0 serves the searched best — the alpha-calibration rule specified in
[HyperGAN/particle-sliders PR #665](https://github.com/HyperGAN/particle-sliders/pull/665)
and carried by the pinned core. An adapter without a recorded alpha
is uncalibrated and must be labelled as such wherever it is served.

## Merging and deployment

`particle-slider merge` keeps the signed contribution of each source
in one export. `hermes-vibe --adapter` will load the merged or single
adapter beside the pinned base checkpoint, in the native PyTorch
model, once the binding lands.

[MIT license](LICENSE)

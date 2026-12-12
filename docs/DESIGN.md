# Design — Hermes 4.3 particle sliders

## The architecture, as verified

Facts read from the published `NousResearch/Hermes-4.3-36B`
`config.json` on 2026-12-10, and locked in
`src/hermes43_sliders/model-lock.json` (revision
`3899db2b6c4b35f16bde3b570bb7dd2775d56161`):

- `SeedOssForCausalLM`, `model_type: seed_oss` — a dense transformer,
  not an MoE. 64 decoder layers, hidden size 5120, vocab 155,136,
  native context 524,288 (`max_position_embeddings`).
- Grouped-query attention everywhere: 80 query heads, 8 KV heads,
  head dimension 128. Attention uses a bias (`attention_bias: true`);
  there is no output bias. Q/K/V projections therefore carry bias
  terms the binding must preserve.
- MLP intermediate size 27,648, `silu` activation, no MLP bias.
- RoPE with `rope_theta = 10,000,000`, default scaling.
- Embeddings are **not** tied (`tie_word_embeddings: false`): the
  model carries a separate LM head. 771 tensors across 14 safetensors
  shards, 72,302,298,208 bytes of weights in BF16.
- The checkpoint records `transformers_version: 4.55.0`. The chat
  template ships as a separate `chat_template.jinja`.

What this model does *not* have, unlike Qwen4: no indexed or linear
attention, no gated DeltaNet, no experts, no per-layer (PLE) embeddings,
no MTP module. Every decoder block is the same shape, which makes this
the simplest binding target in the fleet.

## Binding decisions (planned, pending qualification)

Fresh Vibe and paired-prompt runs will use one shared 256×4 particle
bank across all 64 decoder layers, plus one shared width-384 mixing
net — the current winning geometry from the leaderboard lane. Each
joint2 shared-net branch uses rank 16, its own width-16 router and
alpha 8. Strength zero bypasses the branch. The fresh up-projections
start at zero.

| Decoder block | Blocks | Native paths per block | Branches |
| --- | ---: | --- | ---: |
| Standard attention | 64 | `self_attn.{q_proj,k_proj,v_proj,o_proj}` | 256 |

Open items the binding must settle, in order:

1. **Identity qualification.** Download the pinned snapshot, verify
   every hash in `model-lock.json` against it, and confirm the tensor
   names and shapes the table above assumes (771 tensors).
2. **`seed_oss` host support.** Confirm the pinned transformers
   revision loads `SeedOssForCausalLM` natively; if support is missing
   or partial, the binding waits on it — no fallback reimplementation
   of the architecture in this repo.
3. **Precision route.** Qwen4 trains against an INT4-packed snapshot
   on a single 48 GB GPU. Whether Hermes gets the same treatment or
   trains in BF16 on a larger host is a qualification decision, not
   made here.
4. **Backend registration.** The Vibe text backend registers under
   the model key `hermes-4.3-36b` in
   `particle_sliders.text_vibe_backends`, with the matching merge
   backend, mirroring the Qwen4 and Inkling entry points.

## Training

ParticleGAN 0.18.0 and Particle Sliders Core 0.18.0 train on the
native continuous-vector response with continuous penalties — the
same recipe as Qwen4: the learner sees the neutral prompt, the
teacher sees the style cue plus the same prompt and continuation
token history, and the response is the 5120-wide final-token hidden
state at a sampled continuation offset. The width-128
spectral-normalized critic compares the candidate/neutral pair with
the target/neutral pair under common noise at sigma 0.15. The RAW
export contains the adapter and particle bank. Held-out replies
determine publication.

Each fit also runs the alpha search. Its result is written into the
adapter's safetensors metadata as the `alpha` field (with method,
gain, intactness and confirmation detail), and serving applies
effective dose = strength × alpha, so strength 1.0 is the searched
best — per the alpha-calibration spec in HyperGAN/particle-sliders
PR #665. Distilled adapters are trained against the source at its
calibrated dose and must reproduce that calibrated effect at
strength 1.0.

## Deployment route, and its known gap

The native PyTorch model will load a Vibe adapter beside the pinned
checkpoint. The routed projection depends on each token's input, so
serving it through GGUF would require a matching projection runtime
— the same known gap as Qwen4.

Edit 18/12/2026 => MOSS-Image training tested on real runs: tested settings and inference tips added to the MOSS-Image section, example workflow LR fixed (1.0 for Prodigy), needs transformers >= 5.2.0

Edit 20/10/2026 => added MOSS-Image LoRA training nodes (port of the sd-scripts MOSS-Image trainer), see the MOSS-Image section below

Edit 19/10/2026 => added Krea 2 LoRA training nodes (musubi-tuner backend). On AMD GPUs it only works with `export TORCH_BLAS_PREFER_HIPBLASLT=0`, see the Krea 2 section below

Edit 10/05/2026 => implemented the last Anima feature from sd-script "control_net_lllite_anima" , untested yet

Edit 02/05/2026 => ComfyUI updated some commands that broke the nodes, it should work now
# ComfyUI Anima Trainer

A modification and implementation of Anima model training using a recent version of sd-script (0.10.2) and existing ComfyUI Flux Trainer from Kijai.

Be advised some part of the code have been modified mostly so it could run on my PC with an AMD Card.

/!\ This whole project is done by a ignorant monkey (me) with an LLM. Your mileage may vary. /!\

Some pieces of advice below:

# Anima LoRA Training — Field Notes

Everything learned from real training runs on an AMD R9700 (gfx1201, 32GB VRAM) with
ComfyUI-FluxTrainer. Updated as new runs complete.

---
# Cheat sheet is visible here

https://github.com/FR-Mister-T/ComfyUI-AnimaTrainer/blob/master/anima-cheatsheet.md

# General parameters explaination
https://github.com/FR-Mister-T/ComfyUI-AnimaTrainer/blob/master/readme-anima-param.md

## System

| Component | Value |
|---|---|
| GPU | AMD Radeon AI PRO R9700 (gfx1201, RDNA 4) |
| VRAM | 32GB |
| ROCm | 7.2.1 |
| PyTorch | 2.9.1+rocm7.2.1 |
| ComfyUI venv | `/home/zeuss194/COMFY/ComfyUI/Comfyenv313/` |

### Required env vars in your starting script for comfyui `start_comfy.sh`

```bash
# MIGRAPHX_MLIR_USE_SPECIFIC_OPS="attention"       # keep commented out — MLIR attention path is unstable on gfx1201
export HSA_ENABLE_SDMA=0                            # standard AMD stability workaround
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # reduces fragmentation
```

**AOTriton (updated 19/10/2026):** an earlier version of this README said `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL`
had to be `0`. That advice is withdrawn: ComfyUI's `main.py` force-sets it to `1` at startup, so exporting `0` in the
start script never took effect, and all training runs since June 2026 (Anima, Krea 2) ran with the AOTriton kernels
enabled and were stable on gfx1201. No need to set this variable.


## Krea 2 LoRA training (AMD GPUs)

Krea 2 training only works on an AMD GPU if your ComfyUI start script contains this line:

```bash
export TORCH_BLAS_PREFER_HIPBLASLT=0   # REQUIRED for Krea 2 training: use rocBLAS instead of hipBLASLt GEMMs
```

Without it, Krea 2 LoRA training causes GPU resets on gfx1201 (AMD's ROCm PyTorch guidance for fine-tuning on Radeon).
It must be exported before ComfyUI starts; setting it inside a running ComfyUI has no effect.
Example workflow: `example_workflows/KREA2-LoRa-6LOOPS-Trainer.json`

## MOSS-Image LoRA training

Nodes are under `FluxTrainer/MOSS-Image` and work like the Anima ones. Example workflow: `example_workflows/moss_image_lora_train_example.json`

Models (all bf16, ComfyUI single files from [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image)):
- `models/diffusion_models/moss_image_base_bf16.safetensors` (train on the **Base** model)
- `models/text_encoders/qwen3.5_9b_bf16.safetensors` (Qwen3.5-9B)
- `models/vae/flux2-vae.safetensors` (FLUX.2 VAE)

The tokenizer is downloaded once from Hugging Face (`OpenMOSS-Team/MOSS-Image-Base`), so the first run needs internet.
For offline use, point `tokenizer_cache_dir` in the Model Select node at a local tokenizer folder.

The defaults follow the official recipe: `timestep_sampling=sigma`, `logit_normal` with mean -1.09 / std 0.95, flow shift 1.0, rank 16.
Keep "cache text encoder outputs" on: the 16GB text encoder then leaves the GPU after caching, and training a bf16 LoRA uses about 16GB of VRAM.
ConvRot INT8 (`convrot_int8`, `convrot_int8_text_encoder`) is **experimental on AMD**: its kernels pass the unit tests on gfx1201, but no full training run has been done with it yet.
The trained LoRA loads in ComfyUI with the normal LoRA loader (no conversion needed).

MOSS-Image needs **transformers >= 5.2.0** (first release with the Qwen3.5 text encoder). With an older version the
MOSS-Image nodes do not appear and ComfyUI logs `MOSS-Image training nodes failed to load`.

### Tested settings (style LoRA, 157 images, AMD R9700 32GB)

These come from three real training runs, not from the official recipe:

| Setting | Official default | What worked | Why |
|---|---|---|---|
| `logit_mean` / `logit_std` | -1.09 / 0.95 | **0 / 1.0** (or -0.34 / 1.0) | With -1.09 only ~2% of steps land at low noise, so fine texture and line detail barely train and the LoRA needs strength ~1.5 to show. In `sigma` mode a **negative** mean means **noisier** steps. |
| Batch size | — | **1 + `gradient_accumulation_steps` 4** | Aspect-ratio buckets: with a varied dataset many buckets hold a single image, so batch size > 1 mostly runs batch 1 anyway. The node warns when this happens. |
| Rank / alpha | 16 / 1.0 | 42 / 28–32 | The first run (rank 16, default timesteps) gave a weak, mushy style; runs at rank 32–42 with alpha 24–32 were much clearer. |
| Steps | 1500 | 2600 (saved every 650) | 1950 was underfit (never quite the artist); 2600 matched the style at strength 1.0. Save checkpoints and compare them. |
| Optimizer | — | Prodigy + ScheduleFree, LR **1.0**, `d_coef` 1.2–1.5 | Prodigy finds its own step size: the LR must stay 1.0. |
| `min_snr_gamma` | — | leave off | It has no effect on MOSS-Image (its loss post-processing ignores it). |

Captions: use a trigger word and remove words that name the style (`anime`, `illustration`, `masterpiece, best quality`...),
otherwise the style is absorbed by those words instead of the trigger. If one trait still turns caricatural at strength 1.0,
it is probably untagged in the captions and was absorbed into the trigger: tag it in the next run.
The loss stays flat (~0.37 → 0.36) on a good run; that is normal for flow matching and says nothing about quality.

**VRAM / desktop safety:** `vram_headroom_gb` (Init node, default 2.0) caps training below the full VRAM. Without it, the
1024² sample decode at the end of a run could fill the card and crash the desktop session (and ComfyUI with it). The cap is
lifted by the End node; after an interrupted run it stays until ComfyUI restarts. The DiT is also moved to the CPU during
sample decoding, which frees ~9.5GB.

Speed on the R9700: ~16.8 s per optimizer step with gradient accumulation 4 at 1280², rank 42 (~4.2 s per image).

### Using the LoRA

- Strength **0.9–1.2**. Around 1.3 a well-trained style LoRA turns caricatural, which means it is learned, not broken.
  Loading two checkpoints together (e.g. step 1950 at 0.5 + step 2600 at 0.6) is a good middle ground.
- Official sampling: Euler, 50 steps or more, CFG 3, shift 5.0.
- To override the shift use **`ModelSamplingAuraFlow`**, not `ModelSamplingSD3` (wrong timestep scale for MOSS-Image).
- `SkipLayerGuidanceDiTSimple` (block 22) makes images crisper but pushes the same way as a strong style LoRA: if the
  result looks caricatural, end it at 0.5 or turn it off before lowering the LoRA strength.
- The trainer's validation samples skip block 22 on every step, so they will not match a ComfyUI workflow that uses
  different SLG, step or CFG settings.

---

## Model

- **Name:** Anima by circlestone-labs — 2B param text-to-image (based on NVIDIA Cosmos-Predict2-2B)
- **File:** `models/diffusion_models/animaOfficial_preview3Base.safetensors` (~4.2GB)
- **Text encoder:** Qwen3 0.6B — `models/text_encoders/qwen_3_06b_base.safetensors`
- **VAE:** `models/vae/qwen_image_vae.safetensors`
- **HuggingFace:** https://huggingface.co/circlestone-labs/Anima
- **Base workflow:** `ComfyUI-FluxTrainer/example_workflows/anima_lora_train_example.json`


# ComfyUI Flux Trainer

Wrapper for slightly modified kohya's training scripts: https://github.com/kohya-ss/sd-scripts

Including code from: https://github.com/KohakuBlueleaf/Lycoris

And https://github.com/LoganBooker/prodigy-plus-schedule-free

## DISCLAIMER:
I have **very** little previous experience in training anything, Flux is basically first model I've been inspired to learn. Previously I've only trained AnimateDiff Motion Loras, and built similar training nodes for it.

## DO NOT ASK ME FOR TRAINING ADVICE
I can not emphasize this enough, this repository is not for raising questions related to the training itself, that would be better done to kohya's repo. Even so keep in mind my implementation may have mistakes.

The default settings aren't necessarily any good, they are just the last (out of many) I've tried and worked for my dataset.

# THIS IS EXPERIMENTAL
Both these nodes and the underlaying implementation by kohya is work in progress and expected to change. 

# Installation
1. Clone this repo into `custom_nodes` folder.
2. Install dependencies: `pip install -r requirements.txt`
   or if you use the portable install, run this in ComfyUI_windows_portable -folder:

  `python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-FluxTrainer\requirements.txt`

In addition torch version 2.4.0 or higher is highly recommended.

Example workflow for LoRA training can be found in the examples folder, it utilizes additional nodes from:

https://github.com/kijai/ComfyUI-KJNodes

And some (optional) debugging nodes from:

https://github.com/rgthree/rgthree-comfy

For LoRA training the models need to be the normal fp8 or fp16 versions, also make sure the VAE is the non-diffusers version:

https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/ae.safetensors

For full model training the fp16 version of the main model needs to be used.

## Why train in ComfyUI?
- Familiar UI (obviously only if you are a Comfy user already)
- You can use same models you use for inference
- You can use same python environment, I faced no incompabilities
- You can build workflows to compare settings etc.

Currently supports LoRA training, and untested full finetune with code from kohya's scripts: https://github.com/kohya-ss/sd-scripts

Experimental support for LyCORIS training has been added as well, using code from: https://github.com/KohakuBlueleaf/Lycoris

![Screenshot 2024-08-21 020207](https://github.com/user-attachments/assets/1686b180-90c8-41d0-8c96-63e76ebc2475)


import os
import torch
import folder_paths
import comfy.model_management as mm
import toml
import json
import shutil
import shlex

from .moss_image_train_network_comfy import MossImageNetworkTrainer, setup_parser as moss_image_setup_parser
from .library.device_utils import init_ipex

init_ipex()

from .library import train_util
from .nodes_anima import AnimaTrainLoop, AnimaTrainLoRASave, AnimaTrainEnd, AnimaTrainValidate

import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# network_reg_lrs patterns (re.fullmatch on the module's original name; the first match wins, so the text embedder
# comes first: its refiner blocks have q/k/v-like Linear layers too)
TEXT_EMBEDDER_LR_PATTERN = r"text_embedder\..*"
ATTN_LR_PATTERN = r"layers\.\d+\.proj\.[qkvo]"
FFN_LR_PATTERN = r"layers\.\d+\.proj\.ffn_.*"


def set_vram_headroom(headroom_gb):
    """Cap this process' PyTorch allocations at total VRAM minus `headroom_gb` (0 lifts the cap). The cap is
    process-wide, so the End node lifts it again for the rest of ComfyUI."""
    if not torch.cuda.is_available():
        return
    device = mm.get_torch_device()
    total = torch.cuda.get_device_properties(device).total_memory
    fraction = 1.0 if headroom_gb <= 0 else max(0.1, 1.0 - headroom_gb * 2**30 / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    if fraction < 1.0:
        logger.info(f"VRAM capped at {fraction * total / 2**30:.1f} GiB ({headroom_gb:.1f} GiB kept free)")


class MossImageModelSelect:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "dit": (folder_paths.get_filename_list("diffusion_models"), {"tooltip": "MOSS-Image DiT, e.g. moss_image_base_bf16.safetensors"}),
                "text_encoder": (folder_paths.get_filename_list("text_encoders"), {"tooltip": "Qwen3.5-9B, e.g. qwen3.5_9b_bf16.safetensors"}),
                "vae": (folder_paths.get_filename_list("vae"), {"tooltip": "FLUX.2 VAE, e.g. flux2-vae.safetensors"}),
            },
            "optional": {
                "tokenizer_cache_dir": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "local tokenizer directory or HF cache dir for offline training. Leave empty to download OpenMOSS-Team/MOSS-Image-Base/tokenizer once.",
                    },
                ),
                "lora_path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": True,
                        "forceInput": True,
                        "tooltip": "pre-trained LoRA path to load (network_weights)",
                    },
                ),
            },
        }

    RETURN_TYPES = ("TRAIN_MOSS_IMAGE_MODELS",)
    RETURN_NAMES = ("moss_image_models",)
    FUNCTION = "loadmodel"
    CATEGORY = "FluxTrainer/MOSS-Image"

    def loadmodel(self, dit, text_encoder, vae, tokenizer_cache_dir="", lora_path=""):
        moss_image_models = {
            "dit": folder_paths.get_full_path("diffusion_models", dit),
            "text_encoder": folder_paths.get_full_path("text_encoders", text_encoder),
            "vae": folder_paths.get_full_path("vae", vae),
            "tokenizer_cache_dir": tokenizer_cache_dir if tokenizer_cache_dir else None,
            "lora_path": lora_path,
        }
        return (moss_image_models,)


class InitMossImageLoRATraining:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "moss_image_models": ("TRAIN_MOSS_IMAGE_MODELS",),
                "dataset": ("JSON",),
                "optimizer_settings": ("ARGS",),
                "output_name": ("STRING", {"default": "moss_image_lora", "multiline": False}),
                "output_dir": (
                    "STRING",
                    {
                        "default": "moss_image_trainer_output",
                        "multiline": False,
                        "tooltip": "path to output folder, root is the 'ComfyUI' folder",
                    },
                ),
                "network_dim": ("INT", {"default": 16, "min": 1, "max": 100000, "step": 1, "tooltip": "LoRA rank (network dim)"}),
                "network_alpha": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 2048.0, "step": 0.01, "tooltip": "LoRA alpha (scaling factor). 1e-4 LR is tuned for alpha=1"},
                ),
                "learning_rate": (
                    "FLOAT",
                    {"default": 1e-4, "min": 0.0, "max": 10.0, "step": 0.000001, "tooltip": "learning rate"},
                ),
                "max_train_steps": (
                    "INT",
                    {"default": 1500, "min": 1, "max": 100000, "step": 1, "tooltip": "max number of training steps"},
                ),
                "cache_latents": (["disk", "memory", "disabled"], {"tooltip": "cache FLUX.2 VAE latents to speed up training"}),
                "cache_text_encoder_outputs": (
                    ["disk", "memory", "disabled"],
                    {"tooltip": "cache Qwen3.5-9B outputs (strongly recommended: the 16GB text encoder leaves the GPU after caching)"},
                ),
                "blocks_to_swap": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 40,
                        "step": 1,
                        "tooltip": "number of DiT blocks to swap to CPU to reduce VRAM usage (max 40 of 42). bf16 LoRA training needs ~13GB without swap",
                    },
                ),
                "weighting_scheme": (["logit_normal", "sigma_sqrt", "mode", "cosmap", "none"],),
                "logit_mean": (
                    "FLOAT",
                    {
                        "default": -1.09,
                        "min": -10.0,
                        "max": 10.0,
                        "step": 0.01,
                        "tooltip": "mean for logit_normal (-1.09 reproduces the MOSS-Image pre-training distribution)",
                    },
                ),
                "logit_std": (
                    "FLOAT",
                    {
                        "default": 0.95,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.01,
                        "tooltip": "std for logit_normal (0.95 reproduces the MOSS-Image pre-training distribution)",
                    },
                ),
                "mode_scale": (
                    "FLOAT",
                    {"default": 1.29, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "scale for mode weighting scheme"},
                ),
                "timestep_sampling": (
                    ["sigma", "shift", "sigmoid", "uniform", "flux_shift"],
                    {"tooltip": "method to sample timesteps during training. 'sigma' + logit_normal is the official recipe; 'shift' with flow shift 3.0 is a close alternative"},
                ),
                "sigmoid_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1, "tooltip": "scale for sigmoid/shift/flux_shift timestep sampling"},
                ),
                "discrete_flow_shift": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.0001, "tooltip": "flow shift for training (1.0 = MOSS-Image training grid)"},
                ),
                "highvram": ("BOOLEAN", {"default": False, "tooltip": "disable memory saving measures (faster if enough VRAM)"}),
                "gradient_dtype": (
                    ["fp32", "fp16", "bf16"],
                    {"default": "fp32", "tooltip": "dtype for gradient computation"},
                ),
                "save_dtype": (
                    ["fp32", "fp16", "bf16", "fp8_e4m3fn", "fp8_e5m2"],
                    {"default": "bf16", "tooltip": "dtype to save LoRA checkpoints as"},
                ),
                "attention_mode": (
                    ["torch", "xformers", "flash", "sdpa"],
                    {"default": "torch", "tooltip": "attention implementation (torch=sdpa, flash requires flash-attn)"},
                ),
                "split_attn": (
                    "BOOLEAN",
                    {"default": False, "tooltip": "split attention computation (required for xformers attention mode)"},
                ),
                "sample_prompts": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "A photograph of a red fox sitting in fresh snow at sunrise | An illustration of a kitten",
                        "tooltip": "validation sample prompts, separate multiple with `|`. Natural-language captions work best",
                    },
                ),
            },
            "optional": {
                "additional_args": (
                    "STRING",
                    {"multiline": True, "default": "", "tooltip": "additional CLI args passed to the training command"},
                ),
                "resume_args": ("ARGS", {"default": "", "tooltip": "resume training args"}),
                "gradient_checkpointing": (
                    ["enabled", "enabled_with_cpu_offloading", "enabled_with_unsloth_offloading", "disabled"],
                    {"default": "enabled", "tooltip": "gradient checkpointing mode (practically required for MOSS-Image)"},
                ),
                "loss_args": ("ARGS", {"default": "", "tooltip": "loss function args"}),
                "train_text_embedder": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "also train LoRA on the DiT text embedder (projection + 2 refiner blocks). Adapts text conditioning; works with TE output caching",
                    },
                ),
                "text_embedder_lr": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.000001,
                        "tooltip": "learning rate for the text embedder LoRA (0=same as base LR; upstream suggests 5e-5)",
                    },
                ),
                "attn_lr": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.000001,
                        "tooltip": "learning rate for the attention projections q/k/v/o of the 42 blocks (0=same as base LR)",
                    },
                ),
                "ffn_lr": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.000001,
                        "tooltip": "learning rate for the feed-forward layers of the 42 blocks (0=same as base LR)",
                    },
                ),
                "convrot_int8": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "EXPERIMENTAL on ROCm: quantize the frozen DiT to ConvRot INT8 (~10GB -> ~5GB VRAM). Kernels pass unit tests on gfx1201 but no full run yet",
                    },
                ),
                "convrot_int8_text_encoder": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "EXPERIMENTAL on ROCm: quantize the text encoder to ConvRot INT8 at load (~16GB -> ~8GB RAM/VRAM during caching, ~5% embedding error)",
                    },
                ),
                "moss_max_token_length": (
                    "INT",
                    {
                        "default": 4096,
                        "min": 16,
                        "max": 4096,
                        "step": 1,
                        "tooltip": "max caption tokens including the chat template (official limit 4096). Longer captions are truncated",
                    },
                ),
                "sample_uncond_skip_layers": (
                    "STRING",
                    {
                        "default": "22",
                        "multiline": False,
                        "tooltip": "DiT blocks skipped in the CFG negative branch of sample images (official: 22). Empty disables",
                    },
                ),
                "vram_headroom_gb": (
                    "FLOAT",
                    {
                        "default": 2.0,
                        "min": 0.0,
                        "max": 16.0,
                        "step": 0.1,
                        "tooltip": "VRAM kept free for the desktop and other apps while training (0=no cap). Without it a VRAM spike can crash the compositor and take ComfyUI down with it; with it the run fails with a normal OOM instead. Lifted by the End node",
                    },
                ),
                "gradient_accumulation_steps": (
                    "INT",
                    {
                        "default": 1,
                        "min": 1,
                        "max": 64,
                        "step": 1,
                        "tooltip": "average the gradients of N images before each weight update: an effective batch of batch_size x N with the VRAM of batch_size. Unlike a larger batch_size it mixes images of any resolution/aspect ratio, so it works with sparse buckets. max_train_steps counts updates, so N=4 sees 4x the images and takes ~4x as long per step",
                    },
                ),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = (
        "NETWORKTRAINER",
        "INT",
        "KOHYA_ARGS",
    )
    RETURN_NAMES = (
        "network_trainer",
        "epochs_count",
        "args",
    )
    FUNCTION = "init_training"
    CATEGORY = "FluxTrainer/MOSS-Image"

    def init_training(
        self,
        moss_image_models,
        dataset,
        optimizer_settings,
        sample_prompts,
        output_name,
        attention_mode,
        gradient_dtype,
        save_dtype,
        additional_args=None,
        resume_args=None,
        gradient_checkpointing="enabled",
        prompt=None,
        extra_pnginfo=None,
        loss_args=None,
        train_text_embedder=False,
        text_embedder_lr=0.0,
        attn_lr=0.0,
        ffn_lr=0.0,
        convrot_int8=False,
        convrot_int8_text_encoder=False,
        moss_max_token_length=4096,
        sample_uncond_skip_layers="22",
        vram_headroom_gb=2.0,
        gradient_accumulation_steps=1,
        **kwargs,
    ):
        mm.soft_empty_cache()
        set_vram_headroom(vram_headroom_gb)

        output_dir = os.path.abspath(kwargs.get("output_dir"))
        os.makedirs(output_dir, exist_ok=True)

        total, used, free = shutil.disk_usage(output_dir)
        required_free_space = 2 * (2**30)
        if free <= required_free_space:
            raise ValueError(f"Insufficient disk space. Required: {required_free_space/2**30:.1f}GB. Available: {free/2**30:.1f}GB")

        dataset_config = dataset["datasets"]
        dataset_toml = toml.dumps(json.loads(dataset_config))

        parser = moss_image_setup_parser()

        if additional_args is not None:
            print(f"additional_args: {additional_args}")
            args, _ = parser.parse_known_args(args=shlex.split(additional_args))
        else:
            args, _ = parser.parse_known_args()

        if kwargs.get("cache_latents") == "memory":
            kwargs["cache_latents"] = True
            kwargs["cache_latents_to_disk"] = False
        elif kwargs.get("cache_latents") == "disk":
            kwargs["cache_latents"] = True
            kwargs["cache_latents_to_disk"] = True
            kwargs["caption_dropout_rate"] = 0.0
            kwargs["shuffle_caption"] = False
            kwargs["token_warmup_step"] = 0.0
            kwargs["caption_tag_dropout_rate"] = 0.0
        else:
            kwargs["cache_latents"] = False
            kwargs["cache_latents_to_disk"] = False

        if kwargs.get("cache_text_encoder_outputs") == "memory":
            kwargs["cache_text_encoder_outputs"] = True
            kwargs["cache_text_encoder_outputs_to_disk"] = False
        elif kwargs.get("cache_text_encoder_outputs") == "disk":
            kwargs["cache_text_encoder_outputs"] = True
            kwargs["cache_text_encoder_outputs_to_disk"] = True
        else:
            kwargs["cache_text_encoder_outputs"] = False
            kwargs["cache_text_encoder_outputs_to_disk"] = False

        if "|" in sample_prompts:
            prompts = sample_prompts.split("|")
        else:
            prompts = [sample_prompts]

        config_dict = {
            "sample_prompts": prompts,
            "save_precision": save_dtype,
            "mixed_precision": "bf16",
            "num_cpu_threads_per_process": 1,
            "pretrained_model_name_or_path": moss_image_models["dit"],
            "text_encoder": moss_image_models["text_encoder"],
            "vae": moss_image_models["vae"],
            "tokenizer_cache_dir": moss_image_models["tokenizer_cache_dir"],
            "save_model_as": "safetensors",
            "persistent_data_loader_workers": False,
            "max_data_loader_n_workers": 0,
            "seed": 42,
            "network_module": ".networks.lora_generic",
            "dataset_config": dataset_toml,
            "output_name": f"{output_name}_rank{kwargs.get('network_dim')}_{save_dtype}",
            "loss_type": "l2",
            "alpha_mask": dataset["alpha_mask"],
            "network_train_unet_only": True,
            "disable_mmap_load_safetensors": False,
            "attn_mode": attention_mode,
            "split_attn": kwargs.pop("split_attn", False),
            "convrot_int8": convrot_int8,
            "convrot_int8_text_encoder": convrot_int8_text_encoder,
            "moss_max_token_length": moss_max_token_length,
            "sample_uncond_skip_layers": sample_uncond_skip_layers,
        }
        # the node value wins over additional_args, except at its default so `--gradient_accumulation_steps` there still works
        if gradient_accumulation_steps > 1:
            config_dict["gradient_accumulation_steps"] = gradient_accumulation_steps

        gradient_dtype_settings = {
            "fp16": {"full_fp16": True, "full_bf16": False, "mixed_precision": "fp16"},
            "bf16": {"full_bf16": True, "full_fp16": False, "mixed_precision": "bf16"},
        }
        config_dict.update(gradient_dtype_settings.get(gradient_dtype, {}))

        if gradient_checkpointing == "disabled":
            config_dict["gradient_checkpointing"] = False
        elif gradient_checkpointing == "enabled_with_cpu_offloading":
            config_dict["gradient_checkpointing"] = True
            config_dict["cpu_offload_checkpointing"] = True
        elif gradient_checkpointing == "enabled_with_unsloth_offloading":
            config_dict["gradient_checkpointing"] = True
            config_dict["unsloth_offload_checkpointing"] = True
        else:
            config_dict["gradient_checkpointing"] = True

        if moss_image_models["lora_path"]:
            config_dict["network_weights"] = moss_image_models["lora_path"]

        # LoRA network args: keep the ones given in additional_args, add the node options
        network_args = list(args.network_args) if getattr(args, "network_args", None) else []
        if train_text_embedder:
            network_args.append("train_text_embedder=True")
        reg_lrs = []
        if train_text_embedder and text_embedder_lr and text_embedder_lr > 0:
            reg_lrs.append(f"{TEXT_EMBEDDER_LR_PATTERN}={text_embedder_lr}")
        if attn_lr and attn_lr > 0:
            reg_lrs.append(f"{ATTN_LR_PATTERN}={attn_lr}")
        if ffn_lr and ffn_lr > 0:
            reg_lrs.append(f"{FFN_LR_PATTERN}={ffn_lr}")
        if reg_lrs:
            if any(a.startswith("network_reg_lrs=") for a in network_args):
                logger.warning("network_reg_lrs given in additional_args: the node LR fields (text_embedder/attn/ffn) are ignored")
            else:
                network_args.append("network_reg_lrs=" + ",".join(reg_lrs))
        config_dict["network_args"] = network_args if network_args else None

        config_dict.update(kwargs)
        config_dict.update(optimizer_settings)

        if loss_args:
            config_dict.update(loss_args)

        if resume_args:
            config_dict.update(resume_args)

        for key, value in config_dict.items():
            setattr(args, key, value)

        saved_args_file_path = os.path.join(output_dir, f"{output_name}_args.json")
        with open(saved_args_file_path, "w") as f:
            json.dump(vars(args), f, indent=4)

        metadata = {}
        if extra_pnginfo is not None:
            metadata.update(extra_pnginfo["workflow"])

        saved_workflow_file_path = os.path.join(output_dir, f"{output_name}_workflow.json")
        with open(saved_workflow_file_path, "w") as f:
            json.dump(metadata, f, indent=4)

        with torch.inference_mode(False):
            network_trainer = MossImageNetworkTrainer()
            training_loop = network_trainer.init_train(args)

        datasets_meta = json.loads(network_trainer.metadata.get("ss_datasets", "[]"))
        for ds_meta in datasets_meta:
            ds_batch_size = ds_meta.get("batch_size_per_device", 1)
            buckets = (ds_meta.get("bucket_info") or {}).get("buckets") or {}
            sparse = [b for b in buckets.values() if b.get("count", 0) < ds_batch_size]
            if sparse:
                logger.warning(
                    f"{len(sparse)} of {len(buckets)} buckets hold fewer than batch_size {ds_batch_size} images, so most "
                    f"batches will be smaller than {ds_batch_size}. For a reliable larger batch use batch_size 1 with "
                    f"gradient_accumulation_steps {ds_batch_size} instead."
                )

        loss_csv_path = os.path.join(output_dir, f"{output_name}_loss.csv")
        with open(loss_csv_path, "w") as f:
            f.write("step,current_loss,avr_loss\n")
        network_trainer.loss_csv_path = loss_csv_path
        logger.info(f"Loss CSV: {loss_csv_path}")

        epochs_count = network_trainer.num_train_epochs

        trainer = {
            "network_trainer": network_trainer,
            "training_loop": training_loop,
        }
        return (trainer, epochs_count, args)


# The loop / end / validate nodes only drive the NETWORKTRAINER object, so the Anima ones are reused as they are.
class MossImageTrainLoop(AnimaTrainLoop):
    CATEGORY = "FluxTrainer/MOSS-Image"


class MossImageTrainEnd(AnimaTrainEnd):
    CATEGORY = "FluxTrainer/MOSS-Image"

    def endtrain(self, network_trainer, save_state):
        try:
            return super().endtrain(network_trainer, save_state)
        finally:
            set_vram_headroom(0)


class MossImageTrainValidate(AnimaTrainValidate):
    CATEGORY = "FluxTrainer/MOSS-Image"


class MossImageTrainLoRASave(AnimaTrainLoRASave):
    CATEGORY = "FluxTrainer/MOSS-Image"

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "network_trainer": ("NETWORKTRAINER",),
                "save_state": ("BOOLEAN", {"default": False, "tooltip": "also save the full training state (optimizer, scheduler, etc.)"}),
                "copy_to_comfy_lora_folder": ("BOOLEAN", {"default": False, "tooltip": "copy the saved LoRA to ComfyUI loras/moss_image_trainer/ folder"}),
            },
        }

    def save(self, network_trainer, save_state, copy_to_comfy_lora_folder):
        network_trainer, lora_path, global_step = super().save(network_trainer, save_state, False)
        if copy_to_comfy_lora_folder:
            destination_dir = os.path.join(folder_paths.models_dir, "loras", "moss_image_trainer")
            os.makedirs(destination_dir, exist_ok=True)
            shutil.copy(lora_path, os.path.join(destination_dir, os.path.basename(lora_path)))
        return (network_trainer, lora_path, global_step)


class MossImageTrainValidationSettings:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "steps": ("INT", {"default": 30, "min": 1, "max": 256, "step": 1, "tooltip": "number of denoising steps (official 50)"}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16, "tooltip": "image width"}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16, "tooltip": "image height"}),
                "guidance_scale": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 32.0, "step": 0.05, "tooltip": "CFG guidance scale (official 3.0)"}),
                "flow_shift": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "flow shift for sampling schedule (official 5.0)"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
            },
        }

    RETURN_TYPES = ("VALSETTINGS",)
    RETURN_NAMES = ("validation_settings",)
    FUNCTION = "set"
    CATEGORY = "FluxTrainer/MOSS-Image"

    def set(self, **kwargs):
        return (kwargs,)


NODE_CLASS_MAPPINGS = {
    "MossImageModelSelect": MossImageModelSelect,
    "InitMossImageLoRATraining": InitMossImageLoRATraining,
    "MossImageTrainLoop": MossImageTrainLoop,
    "MossImageTrainLoRASave": MossImageTrainLoRASave,
    "MossImageTrainEnd": MossImageTrainEnd,
    "MossImageTrainValidationSettings": MossImageTrainValidationSettings,
    "MossImageTrainValidate": MossImageTrainValidate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MossImageModelSelect": "MOSS-Image Model Select",
    "InitMossImageLoRATraining": "Init MOSS-Image LoRA Training",
    "MossImageTrainLoop": "MOSS-Image Train Loop",
    "MossImageTrainLoRASave": "MOSS-Image Train LoRA Save",
    "MossImageTrainEnd": "MOSS-Image Train End",
    "MossImageTrainValidationSettings": "MOSS-Image Train Validation Settings",
    "MossImageTrainValidate": "MOSS-Image Train Validate",
}

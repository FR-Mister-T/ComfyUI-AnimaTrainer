import os
import sys
import json
import time
import shlex
import shutil
import copy
import contextlib
import io
from pathlib import Path

import torch
import toml
import folder_paths
import comfy.model_management as mm
import comfy.utils
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

script_directory = os.path.dirname(os.path.abspath(__file__))
musubi_tuner_root = os.path.join(script_directory, "musubi_tuner")
if script_directory not in sys.path:
    # musubi_tuner's own modules use absolute `musubi_tuner.xxx` imports, so the parent of
    # the musubi_tuner/ package (this directory) must be importable, not musubi_tuner/ itself.
    sys.path.insert(0, script_directory)
if musubi_tuner_root not in sys.path:
    # Inserted *after* (so it lands at a lower index / higher priority than) script_directory:
    # musubi_tuner resolves --network_module (e.g. "networks.lora_krea2") via a bare sys.path
    # lookup, and ComfyUI-FluxTrainer/ itself also has its own top-level `networks/` (Anima's
    # LoRA modules). Without this, `import networks` can resolve to Anima's folder first and
    # `networks.lora_krea2` fails with ModuleNotFoundError. Anima's own network loading uses
    # importlib.import_module(args.network_module, package=...) (package-relative), so it is
    # unaffected by this reordering.
    sys.path.insert(0, musubi_tuner_root)

from musubi_tuner.krea2_train_network import Krea2NetworkTrainer, krea2_setup_parser
from musubi_tuner.hv_train_network import setup_parser_common
from musubi_tuner.dataset import config_utils as krea2_config_utils
from musubi_tuner.dataset.config_utils import BlueprintGenerator, ConfigSanitizer
from musubi_tuner.dataset.architectures import ARCHITECTURE_KREA2
from musubi_tuner.qwen_image import qwen_image_utils
from musubi_tuner.krea2 import krea2_utils
import musubi_tuner.cache_latents as krea2_cache_latents_common
import musubi_tuner.cache_text_encoder_outputs as krea2_cache_te_common
from musubi_tuner.krea2_cache_latents import encode_and_save_batch as krea2_encode_latents_batch
from musubi_tuner.krea2_cache_text_encoder_outputs import encode_and_save_batch as krea2_encode_te_batch
from musubi_tuner.krea2_cache_text_encoder_outputs import krea2_setup_parser as krea2_te_cache_setup_parser
from musubi_tuner.dataset import datasources as krea2_datasources

import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


class Krea2ModelSelect:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "dit": (folder_paths.get_filename_list("unet"), {"tooltip": "Krea 2 RAW checkpoint. Training must run on RAW (Krea's own recommendation)."}),
                "text_encoder": (folder_paths.get_filename_list("text_encoders"), {"tooltip": "Qwen3-VL-4B-Instruct text encoder"}),
                "vae": (folder_paths.get_filename_list("vae"), {"tooltip": "Qwen-Image VAE"}),
            },
            "optional": {
                "turbo_dit": (
                    ["none"] + folder_paths.get_filename_list("unet"),
                    {"default": "none", "tooltip": "Krea 2 Turbo checkpoint, used only to preview samples during training (train_dit stays on RAW). Not compatible with blocks_to_swap > 0."},
                ),
                "lora_path": (
                    "STRING",
                    {"default": "", "multiline": True, "forceInput": True, "tooltip": "existing LoRA to continue training (network_weights)"},
                ),
            },
        }

    RETURN_TYPES = ("TRAIN_KREA2_MODELS",)
    RETURN_NAMES = ("krea2_models",)
    FUNCTION = "loadmodel"
    CATEGORY = "FluxTrainer/Krea2"

    def loadmodel(self, dit, text_encoder, vae, turbo_dit="none", lora_path=""):
        krea2_models = {
            "dit": folder_paths.get_full_path("unet", dit),
            "turbo_dit": folder_paths.get_full_path("unet", turbo_dit) if turbo_dit and turbo_dit != "none" else None,
            "text_encoder": folder_paths.get_full_path("text_encoders", text_encoder),
            "vae": folder_paths.get_full_path("vae", vae),
            "lora_path": lora_path,
        }
        return (krea2_models,)


class Krea2Dataset:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "dataset_path": ("STRING", {"multiline": False, "default": "", "tooltip": "directory of training images, root is the 'ComfyUI' folder"}),
                "cache_directory": ("STRING", {"multiline": False, "default": "", "tooltip": "directory for latent/text-encoder caches. Leave empty to use dataset_path itself."}),
                "caption_extension": ("STRING", {"default": ".txt", "tooltip": "caption file extension, e.g. image1.jpg + image1.txt"}),
                "trigger_word": ("STRING", {"multiline": False, "default": "", "tooltip": "aka class token — if set, prepended to every caption in this dataset. Every image still needs a caption file: unlike Anima, this backend has no fallback to use the trigger word alone when a caption is missing."}),
                "width": ("INT", {"min": 64, "default": 1024, "tooltip": "base resolution width"}),
                "height": ("INT", {"min": 64, "default": 1024, "tooltip": "base resolution height"}),
                "batch_size": ("INT", {"min": 1, "default": 1, "tooltip": "higher batch size uses more memory and generalizes the training more"}),
                "num_repeats": ("INT", {"default": 1, "min": 1, "tooltip": "number of times to repeat the dataset for an epoch"}),
                "enable_bucket": ("BOOLEAN", {"default": True, "tooltip": "enable buckets for multi aspect ratio training"}),
                "bucket_no_upscale": ("BOOLEAN", {"default": False, "tooltip": "don't allow upscaling when bucketing"}),
            },
        }

    RETURN_TYPES = ("KREA2_DATASET",)
    RETURN_NAMES = ("krea2_dataset",)
    FUNCTION = "create_config"
    CATEGORY = "FluxTrainer/Krea2"

    def create_config(
        self,
        dataset_path,
        cache_directory,
        caption_extension,
        trigger_word,
        width,
        height,
        batch_size,
        num_repeats,
        enable_bucket,
        bucket_no_upscale,
    ):
        dataset_path = os.path.abspath(dataset_path)
        cache_directory = os.path.abspath(cache_directory) if cache_directory else dataset_path
        os.makedirs(cache_directory, exist_ok=True)

        toml_dict = {
            "general": {
                "resolution": [width, height],
                "caption_extension": caption_extension,
                "batch_size": batch_size,
                "enable_bucket": enable_bucket,
                "bucket_no_upscale": bucket_no_upscale,
            },
            "datasets": [
                {
                    "image_directory": dataset_path,
                    "cache_directory": cache_directory,
                    "num_repeats": num_repeats,
                }
            ],
        }

        dataset_config_path = os.path.join(cache_directory, "dataset.toml")
        with open(dataset_config_path, "w", encoding="utf-8") as f:
            toml.dump(toml_dict, f)

        trigger_words = {dataset_path: trigger_word} if trigger_word else {}

        krea2_dataset = {
            "dataset_config_path": dataset_config_path,
            "cache_directory": cache_directory,
            "toml_dict": toml_dict,
            "trigger_words": trigger_words,
        }
        return (krea2_dataset,)


class Krea2DatasetAdd:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "dataset_path": ("STRING", {"multiline": False, "default": "", "tooltip": "directory of training images, root is the 'ComfyUI' folder"}),
                "caption_extension": ("STRING", {"default": ".txt", "tooltip": "caption file extension, e.g. image1.jpg + image1.txt"}),
                "trigger_word": ("STRING", {"multiline": False, "default": "", "tooltip": "aka class token — if set, prepended to every caption in this dataset. Every image still needs a caption file: unlike Anima, this backend has no fallback to use the trigger word alone when a caption is missing."}),
                "width": ("INT", {"min": 64, "default": 1024, "tooltip": "base resolution width"}),
                "height": ("INT", {"min": 64, "default": 1024, "tooltip": "base resolution height"}),
                "batch_size": ("INT", {"min": 1, "default": 1, "tooltip": "higher batch size uses more memory and generalizes the training more"}),
                "num_repeats": ("INT", {"default": 1, "min": 1, "tooltip": "number of times to repeat this dataset for an epoch"}),
                "enable_bucket": ("BOOLEAN", {"default": True, "tooltip": "enable buckets for multi aspect ratio training"}),
                "bucket_no_upscale": ("BOOLEAN", {"default": False, "tooltip": "don't allow upscaling when bucketing"}),
            },
            "optional": {
                "krea2_dataset": ("KREA2_DATASET", {"tooltip": "chain from Krea2Dataset or another Krea2DatasetAdd to add this folder as an additional dataset"}),
                "cache_directory": ("STRING", {"multiline": False, "default": "", "tooltip": "directory for this dataset's latent/text-encoder caches. Leave empty to use dataset_path itself."}),
            },
        }

    RETURN_TYPES = ("KREA2_DATASET",)
    RETURN_NAMES = ("krea2_dataset",)
    FUNCTION = "add"
    CATEGORY = "FluxTrainer/Krea2"

    def add(
        self,
        dataset_path,
        caption_extension,
        trigger_word,
        width,
        height,
        batch_size,
        num_repeats,
        enable_bucket,
        bucket_no_upscale,
        krea2_dataset=None,
        cache_directory="",
    ):
        dataset_path = os.path.abspath(dataset_path)
        cache_directory = os.path.abspath(cache_directory) if cache_directory else dataset_path
        os.makedirs(cache_directory, exist_ok=True)

        new_entry = {
            "image_directory": dataset_path,
            "cache_directory": cache_directory,
            "caption_extension": caption_extension,
            "resolution": [width, height],
            "batch_size": batch_size,
            "num_repeats": num_repeats,
            "enable_bucket": enable_bucket,
            "bucket_no_upscale": bucket_no_upscale,
        }

        if krea2_dataset is not None:
            # Rebuild from the upstream node's own accumulated state each run (rather than
            # read-modify-write on the shared toml file) so re-queueing never duplicates entries.
            toml_dict = copy.deepcopy(krea2_dataset["toml_dict"])
            dataset_config_path = krea2_dataset["dataset_config_path"]
            primary_cache_directory = krea2_dataset["cache_directory"]
            trigger_words = dict(krea2_dataset.get("trigger_words", {}))
        else:
            toml_dict = {"general": {}, "datasets": []}
            dataset_config_path = os.path.join(cache_directory, "dataset.toml")
            primary_cache_directory = cache_directory
            trigger_words = {}

        toml_dict["datasets"].append(new_entry)
        if trigger_word:
            trigger_words[dataset_path] = trigger_word

        with open(dataset_config_path, "w", encoding="utf-8") as f:
            toml.dump(toml_dict, f)

        return ({
            "dataset_config_path": dataset_config_path,
            "cache_directory": primary_cache_directory,
            "toml_dict": toml_dict,
            "trigger_words": trigger_words,
        },)


def _build_dataset_group_for_caching(dataset_config_path):
    blueprint_generator = BlueprintGenerator(ConfigSanitizer())
    user_config = krea2_config_utils.load_user_config(dataset_config_path)

    class _Args:
        pass

    # BlueprintGenerator reads dataset-level defaults off an args namespace; none of Krea2's
    # dataset fields need CLI overrides here, so an empty namespace (all Nones) is sufficient -
    # every value already lives in the TOML written by Krea2Dataset.
    args_ns = argparse_namespace_all_none()
    blueprint = blueprint_generator.generate(user_config, args_ns, architecture=ARCHITECTURE_KREA2)
    return krea2_config_utils.generate_dataset_group_by_blueprint(blueprint.dataset_group)


def argparse_namespace_all_none():
    import argparse

    parser = setup_parser_common()
    parser = krea2_setup_parser(parser)
    args, _ = parser.parse_known_args(args=[])
    return args


def _krea2_flatten_to_rgb(img, alpha_fallback="white"):
    """Drop the alpha channel of a transparent image before encoding.

    musubi-tuner's own loader passes RGBA/LA images through untouched, and its shared
    encode_datasets() (cache_latents.py) only guards against the resulting 4-channel
    tensor by slicing off the alpha channel (item.content[..., :3]) right before encoding
    -- that exposes whatever raw RGB bytes happen to be stored under the transparent
    pixels as-is. Sometimes that's garbage (e.g. zeroed-out black from editing tools);
    sometimes it's real, clean content a compositing pipeline left intact underneath the
    mask. alpha_fallback picks which behavior to use:
      - "white": composite onto a white background first (deterministic, safe default)
      - "keep_pixels": drop the alpha channel and keep whatever RGB is already there
        (only worth it once you've confirmed the source images have real content behind
        the transparency, not noise)
    """
    if img.mode in ("RGBA", "LA"):
        if alpha_fallback == "keep_pixels":
            return img.convert("RGB")
        background = Image.new("RGB", img.size, (255, 255, 255))
        background.paste(img, mask=img.split()[-1])
        return background
    if img.mode == "P" and "transparency" in img.info:
        return _krea2_flatten_to_rgb(img.convert("RGBA"), alpha_fallback)
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


@contextlib.contextmanager
def _krea2_rgba_flatten_patch(alpha_fallback="white"):
    original_get_image_data = krea2_datasources.ImageDirectoryDatasource.get_image_data

    def patched_get_image_data(self, idx):
        image_path, images, caption, controls = original_get_image_data(self, idx)
        images = [_krea2_flatten_to_rgb(img, alpha_fallback) for img in images]
        if controls is not None:
            controls = [_krea2_flatten_to_rgb(img, alpha_fallback) for img in controls]
        return image_path, images, caption, controls

    krea2_datasources.ImageDirectoryDatasource.get_image_data = patched_get_image_data
    try:
        yield
    finally:
        krea2_datasources.ImageDirectoryDatasource.get_image_data = original_get_image_data


@contextlib.contextmanager
def _krea2_trigger_word_patch(trigger_words):
    """Prepend a per-directory trigger word to captions during text-encoder caching.

    musubi-tuner has no class_tokens/trigger_word concept of its own (unlike sd-scripts,
    which Anima uses), so this is done by monkeypatching the caption reader for the
    duration of the cache call rather than via the dataset TOML schema, which rejects
    unknown keys.
    """
    trigger_words = {os.path.abspath(k): v for k, v in (trigger_words or {}).items() if v}
    if not trigger_words:
        yield
        return

    original_get_caption = krea2_datasources.ImageDirectoryDatasource.get_caption

    def patched_get_caption(self, idx):
        image_path, caption = original_get_caption(self, idx)
        trigger_word = trigger_words.get(os.path.abspath(self.image_directory))
        if trigger_word:
            caption = f"{trigger_word} {caption}" if caption else trigger_word
        return image_path, caption

    krea2_datasources.ImageDirectoryDatasource.get_caption = patched_get_caption
    try:
        yield
    finally:
        krea2_datasources.ImageDirectoryDatasource.get_caption = original_get_caption


class Krea2CacheLatents:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "krea2_dataset": ("KREA2_DATASET",),
                "krea2_models": ("TRAIN_KREA2_MODELS",),
                "skip_existing": ("BOOLEAN", {"default": True, "tooltip": "skip images that already have a latent cache file"}),
                "alpha_fallback": (
                    ["white", "keep_pixels"],
                    {
                        "default": "white",
                        "tooltip": "how to flatten transparent (RGBA) source images before encoding. 'white': composite onto a white background (safe default). 'keep_pixels': drop the alpha channel and keep whatever RGB content is already stored underneath it -- only use once you've confirmed the source images have real content behind the transparency, not black/noise.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("KREA2_DATASET",)
    RETURN_NAMES = ("krea2_dataset",)
    FUNCTION = "cache"
    CATEGORY = "FluxTrainer/Krea2"

    def cache(self, krea2_dataset, krea2_models, skip_existing, alpha_fallback="white"):
        mm.soft_empty_cache()
        device = mm.get_torch_device()

        dataset_group = _build_dataset_group_for_caching(krea2_dataset["dataset_config_path"])
        datasets = dataset_group.datasets

        logger.info(f"Krea2CacheLatents: loading VAE from {krea2_models['vae']}")
        vae = qwen_image_utils.load_vae(krea2_models["vae"], 3, device=device, disable_mmap=True)
        vae.to(device)

        def encode(batch):
            krea2_encode_latents_batch(vae, batch)

        cli_args = ["--dataset_config", krea2_dataset["dataset_config_path"], "--vae", krea2_models["vae"]]
        if skip_existing:
            cli_args.append("--skip_existing")
        parser = krea2_cache_latents_common.setup_parser_common()
        parser = krea2_cache_latents_common.hv_setup_parser(parser)
        cache_args, _ = parser.parse_known_args(args=cli_args)

        with torch.inference_mode(False), _krea2_rgba_flatten_patch(alpha_fallback):
            krea2_cache_latents_common.encode_datasets(datasets, encode, cache_args)

        del vae
        mm.soft_empty_cache()
        return (krea2_dataset,)


class Krea2CacheTextEncoderOutputs:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "krea2_dataset": ("KREA2_DATASET",),
                "krea2_models": ("TRAIN_KREA2_MODELS",),
                "skip_existing": ("BOOLEAN", {"default": True, "tooltip": "skip items that already have a text-encoder-output cache file"}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 64, "tooltip": "text encoder batch size, increase if VRAM allows"}),
            },
        }

    RETURN_TYPES = ("KREA2_DATASET",)
    RETURN_NAMES = ("krea2_dataset",)
    FUNCTION = "cache"
    CATEGORY = "FluxTrainer/Krea2"

    def cache(self, krea2_dataset, krea2_models, skip_existing, batch_size):
        mm.soft_empty_cache()
        device = mm.get_torch_device()

        dataset_group = _build_dataset_group_for_caching(krea2_dataset["dataset_config_path"])
        datasets = dataset_group.datasets

        all_cache_files, all_cache_paths = krea2_cache_te_common.prepare_cache_files_and_paths(datasets)

        logger.info(f"Krea2CacheTextEncoderOutputs: loading Qwen3-VL text encoder from {krea2_models['text_encoder']}")
        encoder = krea2_utils.load_krea2_text_encoder(krea2_models["text_encoder"], dtype=torch.bfloat16, device=device)

        def encode_for_text_encoder(batch):
            krea2_encode_te_batch(encoder, batch)

        with torch.inference_mode(False), _krea2_trigger_word_patch(krea2_dataset.get("trigger_words")):
            krea2_cache_te_common.process_text_encoder_batches(
                None, skip_existing, batch_size, datasets, all_cache_files, all_cache_paths, encode_for_text_encoder
            )
        del encoder
        mm.soft_empty_cache()

        krea2_cache_te_common.post_process_cache_files(datasets, all_cache_files, all_cache_paths, keep_cache=True)

        return (krea2_dataset,)


class InitKrea2LoRATraining:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "krea2_models": ("TRAIN_KREA2_MODELS",),
                "krea2_dataset": ("KREA2_DATASET",),
                "optimizer_settings": ("ARGS",),
                "output_name": ("STRING", {"default": "krea2_lora", "multiline": False}),
                "output_dir": (
                    "STRING",
                    {"default": "krea2_trainer_output", "multiline": False, "tooltip": "path to output folder, root is the 'ComfyUI' folder"},
                ),
                "network_dim": ("INT", {"default": 32, "min": 1, "max": 100000, "step": 1, "tooltip": "LoRA rank (network dim). 32 matches Krea's own recommendation."}),
                "network_alpha": ("FLOAT", {"default": 32.0, "min": 0.0, "max": 2048.0, "step": 0.01, "tooltip": "LoRA alpha (scaling factor)"}),
                "learning_rate": ("FLOAT", {"default": 1e-4, "min": 0.0, "max": 10.0, "step": 0.000001, "tooltip": "learning rate"}),
                "max_train_steps": ("INT", {"default": 1500, "min": 1, "max": 100000, "step": 1, "tooltip": "max number of training steps"}),
                "attention_mode": (["sdpa", "flash_attn", "sage_attn", "xformers"], {"default": "sdpa", "tooltip": "attention implementation. sdpa (torch) is the safe default."}),
                "split_attn": ("BOOLEAN", {"default": False, "tooltip": "split attention computation. Recommended for non-sdpa backends (Krea 2 uses GQA)."}),
                "timestep_sampling": (["shift", "krea2_shift", "sigmoid", "uniform", "sigma", "flux_shift"], {"default": "shift", "tooltip": "krea2_shift enables resolution-aware scheduling for variable-resolution training"}),
                "discrete_flow_shift": ("FLOAT", {"default": 2.5, "min": 0.0, "max": 10.0, "step": 0.01, "tooltip": "flow shift, appropriate for 1024x1024 is 2.5. Unused when timestep_sampling=krea2_shift."}),
                "weighting_scheme": (["none", "logit_normal", "sigma_sqrt", "mode", "cosmap"], {"default": "none"}),
                "gradient_checkpointing": ("BOOLEAN", {"default": True}),
                "fp8": ("BOOLEAN", {"default": True, "tooltip": "dynamic scaled fp8 for the DiT's main blocks (~50%% VRAM reduction there). Sets both fp8_base and fp8_scaled (Krea 2 only supports the scaled path). Default on: the bf16 DiT alone is ~25.8GB, too tight to leave room for activations/gradients on a 32GB card."}),
                "blocks_to_swap": ("INT", {"default": 0, "min": 0, "max": 26, "step": 1, "tooltip": "number of DiT blocks to swap to CPU to reduce VRAM usage (max 26). Not compatible with turbo_dit sampling."}),
                "sample_prompts": (
                    "STRING",
                    {"multiline": True, "default": "A fox in the snow.", "tooltip": "validation sample prompts, one per line. Requires text_encoder on krea2_models."},
                ),
                "sample_at_first": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "generate a sample image immediately after init (before the first training step), using sample_prompts. "
                        "Runs after the DiT/network/optimizer are already allocated, so it adds a transient VRAM spike right before training starts "
                        "-- turn off if you're close to your VRAM ceiling. Returned on the preview_images output; connect validation_settings to "
                        "control steps/resolution/cfg/seed for this pass.",
                    },
                ),
            },
            "optional": {
                "validation_settings": (
                    "KREA2_VALSETTINGS",
                    {"tooltip": "overrides steps/width/height/cfg_scale/seed for the sample_at_first preview. Falls back to sample_prompts' own per-line defaults if not connected."},
                ),
                "network_args": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "extra network_args, separate multiple with `|`, e.g. exclude_patterns=['.*\\.mlp\\..*'] for attention-only LoRA",
                    },
                ),
                "additional_args": ("STRING", {"multiline": True, "default": "", "tooltip": "additional CLI args passed to the training command"}),
                "resume_state_path": ("STRING", {"default": "", "multiline": False, "tooltip": "path to a saved -state folder to resume from"}),
                "save_state": ("BOOLEAN", {"default": False, "tooltip": "save full training state (optimizer etc.) alongside checkpoints"}),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ("KREA2_NETWORKTRAINER", "INT", "IMAGE")
    RETURN_NAMES = ("network_trainer", "steps", "preview_images")
    FUNCTION = "init_training"
    CATEGORY = "FluxTrainer/Krea2"

    def init_training(
        self,
        krea2_models,
        krea2_dataset,
        optimizer_settings,
        output_name,
        output_dir,
        network_dim,
        network_alpha,
        learning_rate,
        max_train_steps,
        attention_mode,
        split_attn,
        timestep_sampling,
        discrete_flow_shift,
        weighting_scheme,
        gradient_checkpointing,
        fp8,
        blocks_to_swap,
        sample_prompts,
        sample_at_first=True,
        validation_settings=None,
        network_args="",
        additional_args="",
        resume_state_path="",
        save_state=False,
        prompt=None,
        extra_pnginfo=None,
    ):
        mm.soft_empty_cache()

        output_dir = os.path.abspath(output_dir)
        os.makedirs(output_dir, exist_ok=True)

        total, used, free = shutil.disk_usage(output_dir)
        required_free_space = 2 * (2**30)
        if free <= required_free_space:
            raise ValueError(f"Insufficient disk space. Required: {required_free_space/2**30:.1f}GB. Available: {free/2**30:.1f}GB")

        parser = setup_parser_common()
        parser = krea2_setup_parser(parser)

        if additional_args:
            args, _ = parser.parse_known_args(args=shlex.split(additional_args))
        else:
            args, _ = parser.parse_known_args(args=[])

        # matches krea2_train_network.py's own main(): Krea2NetworkTrainer.handle_model_specific_args
        # requires these attributes to already exist on args (it doesn't set defaults itself).
        args.dit_dtype = "bfloat16"
        if args.vae_dtype is None:
            args.vae_dtype = "bfloat16"

        prompts_path = os.path.join(output_dir, f"{output_name}_sample_prompts.txt")
        with open(prompts_path, "w", encoding="utf-8") as f:
            for line in sample_prompts.splitlines():
                if line.strip():
                    f.write(line.strip() + "\n")

        network_args_list = [a.strip() for a in network_args.strip().split("|") if a.strip()] if network_args else None

        config_dict = {
            "dit": krea2_models["dit"],
            "vae": krea2_models["vae"],
            "text_encoder": krea2_models["text_encoder"],
            "turbo_dit": krea2_models.get("turbo_dit"),
            "dataset_config": krea2_dataset["dataset_config_path"],
            "output_dir": output_dir,
            "output_name": output_name,
            "network_module": "networks.lora_krea2",
            "network_dim": network_dim,
            "network_alpha": network_alpha,
            "network_args": network_args_list,
            "learning_rate": learning_rate,
            "max_train_steps": max_train_steps,
            "split_attn": split_attn,
            "timestep_sampling": timestep_sampling,
            "discrete_flow_shift": discrete_flow_shift,
            "weighting_scheme": weighting_scheme,
            "gradient_checkpointing": gradient_checkpointing,
            "fp8_base": fp8,
            "fp8_scaled": fp8,
            "blocks_to_swap": blocks_to_swap if blocks_to_swap > 0 else None,
            "sample_prompts": prompts_path,
            # Always False here: this node drives the "at first" sample itself (below, after
            # init_train returns) so it can apply validation_settings and return an IMAGE --
            # musubi's own built-in --sample_at_first hook has no such hook for either.
            "sample_at_first": False,
            "mixed_precision": "bf16",
            "num_cpu_threads_per_process": 1,
            "save_model_as": "safetensors",
            "persistent_data_loader_workers": False,
            "max_data_loader_n_workers": 0,
            "seed": 42,
            "save_state": save_state,
        }
        config_dict[{"sdpa": "sdpa", "flash_attn": "flash_attn", "sage_attn": "sage_attn", "xformers": "xformers"}[attention_mode]] = True

        if krea2_models.get("lora_path"):
            config_dict["network_weights"] = krea2_models["lora_path"]
        if resume_state_path:
            config_dict["resume"] = resume_state_path

        config_dict.update(optimizer_settings)

        # The shared OptimizerConfig node (nodes.py) emits friendly optimizer_type strings that
        # sd-scripts/Anima's train_util.py has special-case name -> import-path handling for, but
        # musubi-tuner's get_optimizer() (trainer_base.py) does not -- it only resolves AdamW /
        # AdamW8bit / Adafactor by name, otherwise requires a fully dotted "module.ClassName" path
        # (or tries torch.optim.<name>, which fails for third-party optimizers). Translate the
        # known-good ones here; confirmed working end-to-end for ProdigyPlusScheduleFree (2026-07-14
        # bring-up). Other exotic OptimizerConfig options (CAME, Lion8bit, AdEMAMix8bit, bare
        # "prodigy", ...) are not yet mapped and will still fail the same way until tested.
        _OPTIMIZER_FRIENDLY_NAME_MAP = {
            "prodigyplusschedulefree": "prodigyplus.prodigy_plus_schedulefree.ProdigyPlusScheduleFree",
        }
        opt_type = config_dict.get("optimizer_type", "")
        config_dict["optimizer_type"] = _OPTIMIZER_FRIENDLY_NAME_MAP.get(opt_type.lower(), opt_type)

        for key, value in config_dict.items():
            setattr(args, key, value)

        saved_args_file_path = os.path.join(output_dir, f"{output_name}_args.json")
        with open(saved_args_file_path, "w") as f:
            json.dump({k: v for k, v in vars(args).items() if _json_safe(v)}, f, indent=4)

        metadata = {}
        if extra_pnginfo is not None:
            metadata.update(extra_pnginfo.get("workflow", {}))
        saved_workflow_file_path = os.path.join(output_dir, f"{output_name}_workflow.json")
        with open(saved_workflow_file_path, "w") as f:
            json.dump(metadata, f, indent=4)

        with torch.inference_mode(False):
            network_trainer = Krea2NetworkTrainer()
            training_loop = network_trainer.init_train(args)

        loss_csv_path = os.path.join(output_dir, f"{output_name}_loss.csv")
        with open(loss_csv_path, "w") as f:
            f.write("step,avr_loss\n")
        network_trainer.loss_csv_path = loss_csv_path

        if sample_at_first:
            preview_images = _krea2_run_sample_and_collect(network_trainer, validation_settings)
        else:
            preview_images = torch.zeros(1, 512, 512, 3)

        trainer = {"network_trainer": network_trainer, "training_loop": training_loop}
        return (trainer, network_trainer.global_step, preview_images)


def _krea2_run_sample_and_collect(trainer, validation_settings=None):
    """Run one force_sample_images pass and return newly-written sample PNGs as an IMAGE tensor.

    Shared by InitKrea2LoRATraining's sample_at_first preview and Krea2TrainValidate's
    on-demand preview -- both need the same existing-files diff, optimizer eval/train
    toggling around the forward pass, and validation_settings override merge.
    """
    save_dir = os.path.join(trainer.args.output_dir, "sample")
    existing_files = set(os.listdir(save_dir)) if os.path.exists(save_dir) else set()

    sample_parameters = trainer.sample_parameters
    if validation_settings:
        sample_parameters = [{**sp, **validation_settings} for sp in sample_parameters]

    trainer.optimizer_eval_fn()
    with torch.inference_mode(False):
        trainer.on_before_sample_images(
            trainer.accelerator, trainer.args, trainer.current_epoch.value, trainer.global_step,
            trainer.vae, trainer.transformer, trainer.network, sample_parameters, trainer.dit_dtype,
        )
        try:
            trainer.force_sample_images(
                trainer.accelerator, trainer.args, trainer.current_epoch.value, trainer.global_step,
                trainer.vae, trainer.transformer, sample_parameters, trainer.dit_dtype,
            )
        finally:
            trainer.on_after_sample_images(
                trainer.accelerator, trainer.args, trainer.current_epoch.value, trainer.global_step,
                trainer.vae, trainer.transformer, trainer.network, sample_parameters, trainer.dit_dtype,
            )
    trainer.optimizer_train_fn()

    if not os.path.exists(save_dir):
        return torch.zeros(1, 512, 512, 3)

    new_files = sorted(
        [f for f in os.listdir(save_dir) if f not in existing_files and f.endswith(".png")],
        key=lambda f: os.path.getmtime(os.path.join(save_dir, f)),
    )
    if not new_files:
        return torch.zeros(1, 512, 512, 3)

    import numpy as np

    images = [torch.from_numpy(np.array(Image.open(os.path.join(save_dir, fname)).convert("RGB"))).float() / 255.0 for fname in new_files]
    return torch.stack(images)


def _json_safe(v):
    try:
        json.dumps(v)
        return True
    except TypeError:
        return False


class Krea2TrainLoop:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "network_trainer": ("KREA2_NETWORKTRAINER",),
                "steps": ("INT", {"default": 100, "min": 1, "max": 100000, "step": 1, "tooltip": "number of training steps to run before returning"}),
            },
        }

    RETURN_TYPES = ("KREA2_NETWORKTRAINER", "INT")
    RETURN_NAMES = ("network_trainer", "steps")
    FUNCTION = "train"
    CATEGORY = "FluxTrainer/Krea2"

    def train(self, network_trainer, steps):
        with torch.inference_mode(False):
            training_loop = network_trainer["training_loop"]
            trainer = network_trainer["network_trainer"]

            target_global_step = min(trainer.global_step + steps, trainer.args.max_train_steps)
            comfy_pbar = comfy.utils.ProgressBar(max(target_global_step - trainer.global_step, 1))

            trainer.optimizer_train_fn()
            while trainer.global_step < target_global_step:
                before = trainer.global_step
                training_loop(break_at_steps=target_global_step, epoch=trainer.current_epoch.value)
                comfy_pbar.update(max(trainer.global_step - before, 0))

                avr_loss = trainer.loss_recorder.moving_average
                with open(trainer.loss_csv_path, "a") as f:
                    f.write(f"{trainer.global_step},{avr_loss:.6f}\n")

                if trainer.global_step >= trainer.args.max_train_steps:
                    break

            result = {"network_trainer": trainer, "training_loop": training_loop}
        return (result, trainer.global_step)


class Krea2TrainLoRASave:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "network_trainer": ("KREA2_NETWORKTRAINER",),
                "save_state": ("BOOLEAN", {"default": False, "tooltip": "also save the full training state (optimizer, scheduler, etc.)"}),
                "copy_to_comfy_lora_folder": ("BOOLEAN", {"default": False, "tooltip": "copy the saved LoRA to ComfyUI loras/krea2_trainer/ folder"}),
            },
        }

    RETURN_TYPES = ("KREA2_NETWORKTRAINER", "STRING", "INT")
    RETURN_NAMES = ("network_trainer", "lora_path", "steps")
    FUNCTION = "save"
    CATEGORY = "FluxTrainer/Krea2"

    def save(self, network_trainer, save_state, copy_to_comfy_lora_folder):
        from musubi_tuner.utils import train_utils as krea2_train_utils

        with torch.inference_mode(False):
            trainer = network_trainer["network_trainer"]
            global_step = trainer.global_step

            trainer.optimizer_eval_fn()

            ckpt_name = krea2_train_utils.get_step_ckpt_name(trainer.args.output_name, global_step)
            trainer.save_model(ckpt_name, trainer.accelerator.unwrap_model(trainer.network), global_step, trainer.current_epoch.value)

            if save_state:
                krea2_train_utils.save_and_remove_state_stepwise(trainer.args, trainer.accelerator, global_step)

            trainer.optimizer_train_fn()

            lora_path = os.path.join(trainer.args.output_dir, ckpt_name)
            if copy_to_comfy_lora_folder:
                destination_dir = os.path.join(folder_paths.models_dir, "loras", "krea2_trainer")
                os.makedirs(destination_dir, exist_ok=True)
                shutil.copy(lora_path, os.path.join(destination_dir, ckpt_name))

        return (network_trainer, lora_path, global_step)


class Krea2TrainValidationSettings:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "steps": ("INT", {"default": 20, "min": 1, "max": 256, "step": 1, "tooltip": "number of denoising steps"}),
                "width": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16}),
                "height": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16}),
                "guidance_scale": ("FLOAT", {"default": 5.5, "min": 1.0, "max": 32.0, "step": 0.05, "tooltip": "cfg_scale. Krea's official 'guidance' = this minus 1."}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "step": 1}),
            },
        }

    RETURN_TYPES = ("KREA2_VALSETTINGS",)
    RETURN_NAMES = ("validation_settings",)
    FUNCTION = "set"
    CATEGORY = "FluxTrainer/Krea2"

    def set(self, steps, width, height, guidance_scale, seed):
        return ({"sample_steps": steps, "width": width, "height": height, "cfg_scale": guidance_scale, "seed": seed},)


class Krea2TrainValidate:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "network_trainer": ("KREA2_NETWORKTRAINER",),
            },
            "optional": {
                "validation_settings": ("KREA2_VALSETTINGS",),
            },
        }

    RETURN_TYPES = ("KREA2_NETWORKTRAINER", "IMAGE")
    RETURN_NAMES = ("network_trainer", "validation_images")
    FUNCTION = "validate"
    CATEGORY = "FluxTrainer/Krea2"

    def validate(self, network_trainer, validation_settings=None):
        trainer = network_trainer["network_trainer"]
        training_loop = network_trainer["training_loop"]

        image_tensor = _krea2_run_sample_and_collect(trainer, validation_settings)

        result = {"network_trainer": trainer, "training_loop": training_loop}
        return (result, image_tensor)


class Krea2VisualizeLoss:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "network_trainer": ("KREA2_NETWORKTRAINER",),
                "plot_style": (plt.style.available, {"default": "default", "tooltip": "matplotlib plot style"}),
                "window_size": ("INT", {"default": 100, "min": 0, "max": 10000, "step": 1, "tooltip": "the window size of the moving average"}),
                "normalize_y": ("BOOLEAN", {"default": True, "tooltip": "normalize the y-axis to 0"}),
                "width": ("INT", {"default": 768, "min": 256, "max": 4096, "step": 2, "tooltip": "width of the plot in pixels"}),
                "height": ("INT", {"default": 512, "min": 256, "max": 4096, "step": 2, "tooltip": "height of the plot in pixels"}),
                "log_scale": ("BOOLEAN", {"default": False, "tooltip": "use log scale on the y-axis"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("plot", "loss_list")
    FUNCTION = "draw"
    CATEGORY = "FluxTrainer/Krea2"

    def draw(self, network_trainer, window_size, plot_style, normalize_y, width, height, log_scale):
        import numpy as np

        # musubi-tuner's LossRecorder (training/trainer_base.py) exposes loss_list, not the
        # global_loss_list attribute sd-scripts/Anima's LossRecorder uses -- that mismatch (plus
        # the KREA2_NETWORKTRAINER vs NETWORKTRAINER type) is why the shared VisualizeLoss node
        # can't be wired to a Krea2 trainer.
        loss_values = network_trainer["network_trainer"].loss_recorder.loss_list

        def moving_average(values, window_size):
            return np.convolve(values, np.ones(window_size) / window_size, mode="valid")

        if window_size > 0:
            loss_values = moving_average(loss_values, window_size)

        plt.style.use(plot_style)

        width_inches = width / 100
        height_inches = height / 100

        fig, ax = plt.subplots(figsize=(width_inches, height_inches))
        ax.plot(loss_values, label="Training Loss")
        ax.set_xlabel("Step")
        ax.set_ylabel("Loss")
        if normalize_y:
            plt.ylim(bottom=0)
        if log_scale:
            ax.set_yscale("log")
        ax.set_title("Training Loss Over Time")
        ax.legend()
        ax.grid(True)

        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)

        image = Image.open(buf).convert("RGB")

        image_tensor = transforms.ToTensor()(image)
        image_tensor = image_tensor.unsqueeze(0).permute(0, 2, 3, 1).cpu().float()

        return (image_tensor, loss_values)


class Krea2TrainEnd:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "network_trainer": ("KREA2_NETWORKTRAINER",),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("lora_name", "lora_path")
    FUNCTION = "endtrain"
    CATEGORY = "FluxTrainer/Krea2"
    OUTPUT_NODE = True

    def endtrain(self, network_trainer):
        with torch.inference_mode(False):
            trainer = network_trainer["network_trainer"]
            trainer._finish_training()

            from musubi_tuner.utils import train_utils as krea2_train_utils

            ckpt_name = krea2_train_utils.get_last_ckpt_name(trainer.args.output_name)
            final_lora_name = str(trainer.args.output_name)
            final_lora_path = os.path.join(trainer.args.output_dir, ckpt_name)

            mm.soft_empty_cache()

        return (final_lora_name, final_lora_path)


class Krea2UploadToHuggingFace:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "network_trainer": ("KREA2_NETWORKTRAINER",),
                "source_path": ("STRING", {"default": ""}),
                "repo_id": ("STRING", {"default": ""}),
                "revision": ("STRING", {"default": ""}),
                "private": ("BOOLEAN", {"default": True, "tooltip": "If creating a new repo, leave it private"}),
            },
            "optional": {
                "token": ("STRING", {"default": "", "tooltip": "DO NOT LEAVE IN THE NODE or it might save in metadata, can also use the hf_token.json"}),
            },
        }

    RETURN_TYPES = ("KREA2_NETWORKTRAINER", "STRING")
    RETURN_NAMES = ("network_trainer", "status")
    FUNCTION = "upload"
    CATEGORY = "FluxTrainer/Krea2"

    def upload(self, source_path, network_trainer, repo_id, private, revision, token=""):
        with torch.inference_mode(False):
            from huggingface_hub import HfApi

            if not token:
                with open(os.path.join(script_directory, "hf_token.json"), "r") as file:
                    token_data = json.load(file)
                token = token_data["hf_token"]

            # Save metadata to a JSON file
            directory_path = os.path.dirname(os.path.dirname(source_path))
            file_name = os.path.basename(source_path)

            metadata = network_trainer["network_trainer"].metadata
            metadata_file_path = os.path.join(directory_path, "metadata.json")
            with open(metadata_file_path, "w") as f:
                json.dump(metadata, f, indent=4)

            repo_type = None
            api = HfApi(token=token)

            try:
                api.repo_info(repo_id=repo_id, revision=revision if revision != "" else None, repo_type=repo_type)
                repo_exists = True
                logger.info(f"Repository {repo_id} exists.")
            except Exception as e:
                repo_exists = False
                logger.error(f"Repository {repo_id} does not exist. Exception: {e}")

            if not repo_exists:
                try:
                    api.create_repo(repo_id=repo_id, repo_type=repo_type, private=private)
                except Exception as e:
                    logger.error("===========================================")
                    logger.error(f"failed to create HuggingFace repo: {e}")
                    logger.error("===========================================")

            is_folder = (type(source_path) == str and os.path.isdir(source_path)) or (isinstance(source_path, Path) and source_path.is_dir())

            try:
                if is_folder:
                    api.upload_folder(repo_id=repo_id, repo_type=repo_type, folder_path=source_path, path_in_repo=file_name)
                else:
                    api.upload_file(repo_id=repo_id, repo_type=repo_type, path_or_fileobj=source_path, path_in_repo=file_name)
                if not is_folder:
                    api.upload_file(repo_id=repo_id, repo_type=repo_type, path_or_fileobj=str(metadata_file_path), path_in_repo="metadata.json")
                status = "Uploaded to HuggingFace succesfully"
            except Exception as e:
                logger.error("===========================================")
                logger.error(f"failed to upload to HuggingFace / HuggingFaceへのアップロードに失敗しました : {e}")
                logger.error("===========================================")
                status = f"Failed to upload to HuggingFace {e}"

            return (network_trainer, status)


NODE_CLASS_MAPPINGS = {
    "Krea2ModelSelect": Krea2ModelSelect,
    "Krea2Dataset": Krea2Dataset,
    "Krea2DatasetAdd": Krea2DatasetAdd,
    "Krea2CacheLatents": Krea2CacheLatents,
    "Krea2CacheTextEncoderOutputs": Krea2CacheTextEncoderOutputs,
    "InitKrea2LoRATraining": InitKrea2LoRATraining,
    "Krea2TrainLoop": Krea2TrainLoop,
    "Krea2TrainLoRASave": Krea2TrainLoRASave,
    "Krea2TrainValidationSettings": Krea2TrainValidationSettings,
    "Krea2TrainValidate": Krea2TrainValidate,
    "Krea2VisualizeLoss": Krea2VisualizeLoss,
    "Krea2TrainEnd": Krea2TrainEnd,
    "Krea2UploadToHuggingFace": Krea2UploadToHuggingFace,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2ModelSelect": "Krea 2 Model Select",
    "Krea2Dataset": "Krea 2 Dataset",
    "Krea2DatasetAdd": "Krea 2 Dataset Add",
    "Krea2CacheLatents": "Krea 2 Cache Latents",
    "Krea2CacheTextEncoderOutputs": "Krea 2 Cache Text Encoder Outputs",
    "InitKrea2LoRATraining": "Init Krea 2 LoRA Training",
    "Krea2TrainLoop": "Krea 2 Train Loop",
    "Krea2TrainLoRASave": "Krea 2 Train LoRA Save",
    "Krea2TrainValidationSettings": "Krea 2 Train Validation Settings",
    "Krea2TrainValidate": "Krea 2 Train Validate",
    "Krea2VisualizeLoss": "Krea 2 Visualize Loss",
    "Krea2TrainEnd": "Krea 2 Train End",
    "Krea2UploadToHuggingFace": "Krea 2 Upload To HuggingFace",
}

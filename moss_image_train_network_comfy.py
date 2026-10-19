import argparse
import os
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from PIL import Image

from .library.device_utils import init_ipex, clean_memory_on_device

init_ipex()

from .library import (
    compile_utils,
    convrot_int8_kernels,
    convrot_int8_utils,
    flux2_vae,
    flux_train_utils,
    moss_image_models,
    moss_image_train_utils,
    moss_image_utils,
    sd3_train_utils,
    strategy_base,
    strategy_moss_image,
    train_util,
)
from . import train_network
from .library.utils import setup_logging

setup_logging()
import logging

logger = logging.getLogger(__name__)


class MossImageNetworkTrainer(train_network.NetworkTrainer):
    def __init__(self):
        super().__init__()
        self.sample_prompts_te_outputs = None
        self.is_swapping_blocks = False
        self._use_unsloth_offload_checkpointing = False
        # BatchNorm statistics of the FLUX.2 VAE, kept so that the latents can be normalized after the VAE is freed
        self.bn_running_mean: Optional[torch.Tensor] = None
        self.bn_running_var: Optional[torch.Tensor] = None
        # effective ConvRot INT8 state after loading (pre-quantized files are detected independently of the options)
        self.dit_convrot_int8 = False
        self.text_encoder_convrot_int8 = False

    def assert_extra_args(
        self,
        args,
        train_dataset_group: Union[train_util.DatasetGroup, train_util.MinimalDataset],
        val_dataset_group: Optional[train_util.DatasetGroup] = None,
    ):
        flux_train_utils.log_timestep_sampling_info(args)

        assert args.text_encoder is not None, "--text_encoder (Qwen3.5-9B checkpoint) is required"
        assert args.vae is not None, "--vae (FLUX.2 VAE checkpoint) is required"

        if args.fp8_base or args.fp8_base_unet:
            logger.warning("fp8_base and fp8_base_unet are not supported for MOSS-Image: use ConvRot INT8 instead. They are disabled.")
            args.fp8_base = False
            args.fp8_base_unet = False
        args.fp8_scaled = False

        if args.convrot_int8_bwd == "int8":
            # the triton requirement is also checked when the layers are patched; fail early here
            assert convrot_int8_kernels.HAS_TRITON, "--convrot_int8_bwd int8 requires triton"
            if not (args.convrot_int8 or args.convrot_int8_text_encoder):
                logger.info("--convrot_int8_bwd int8 only takes effect with a ConvRot INT8 base")

        if args.mixed_precision == "fp16":
            logger.warning("mixed_precision fp16 is not recommended for MOSS-Image: the text encoder and the DiT are bf16 models. Use bf16.")

        if args.cache_text_encoder_outputs_to_disk and not args.cache_text_encoder_outputs:
            logger.warning("cache_text_encoder_outputs_to_disk is enabled, so cache_text_encoder_outputs is also enabled")
            args.cache_text_encoder_outputs = True

        if args.cache_text_encoder_outputs:
            assert train_dataset_group.is_text_encoder_output_cacheable(
                cache_supports_dropout=True
            ), "when caching Text Encoder output, shuffle_caption, token_warmup_step or caption_tag_dropout_rate cannot be used"

        assert (
            args.network_train_unet_only or not args.cache_text_encoder_outputs
        ), "network for Text Encoder cannot be trained with caching Text Encoder outputs"

        if self.is_train_text_encoder(args):
            logger.info("Training the Text Encoder (Qwen3.5-9B) LoRA. Note: the official recommendation is to keep the Text Encoder frozen.")

        assert (
            args.blocks_to_swap is None or args.blocks_to_swap == 0
        ) or not args.cpu_offload_checkpointing, "blocks_to_swap is not supported with cpu_offload_checkpointing"

        if args.unsloth_offload_checkpointing:
            if not args.gradient_checkpointing:
                logger.warning("unsloth_offload_checkpointing is enabled, so gradient_checkpointing is also enabled")
                args.gradient_checkpointing = True
            assert (
                not args.cpu_offload_checkpointing
            ), "Cannot use both --unsloth_offload_checkpointing and --cpu_offload_checkpointing"
            assert (
                args.blocks_to_swap is None or args.blocks_to_swap == 0
            ), "blocks_to_swap is not supported with unsloth_offload_checkpointing"

        if args.compile:
            assert not args.torch_compile, (
                "--compile (per-block torch.compile) and --torch_compile (accelerate dynamo) cannot be used together"
            )
            assert not (args.compile_fullgraph and args.split_attn), (
                "--compile_fullgraph cannot be used with --split_attn (split attention uses dynamic control flow)"
            )

        # FLUX.2 VAE spatial downscale = 8 and patch size = 2
        train_dataset_group.verify_bucket_reso_steps(16)
        if val_dataset_group is not None:
            val_dataset_group.verify_bucket_reso_steps(16)

    def load_target_model(self, args, weight_dtype, accelerator):
        self.is_swapping_blocks = args.blocks_to_swap is not None and args.blocks_to_swap > 0

        # Text encoder (Qwen3.5-9B) is always bf16 (see cast_text_encoder). Loaded to the CPU, moved to the GPU when needed.
        logger.info("Loading MOSS-Image text encoder (Qwen3.5-9B)...")
        text_encoder = moss_image_utils.load_text_encoder(
            args.text_encoder,
            dtype=torch.bfloat16,
            device="cpu",
            disable_mmap=args.disable_mmap_load_safetensors,
            convrot_int8=args.convrot_int8_text_encoder,
            convrot_int8_bwd=args.convrot_int8_bwd,
            calc_device=accelerator.device,  # quantize on the GPU, keep the weights on the CPU
        )
        text_encoder.eval()
        self.text_encoder_convrot_int8 = convrot_int8_utils.is_convrot_int8_model(text_encoder)

        # VAE (FLUX.2) is always float32 (see cast_vae)
        logger.info("Loading FLUX.2 VAE...")
        vae = flux2_vae.load_flux2_vae(args.vae, dtype=torch.float32, device="cpu", disable_mmap=args.disable_mmap_load_safetensors)
        vae.eval()
        self.bn_running_mean = vae.bn.running_mean.detach().clone()
        self.bn_running_var = vae.bn.running_var.detach().clone()

        return "moss_image", [text_encoder], vae, None

    def load_unet_lazily(self, args, weight_dtype, accelerator, text_encoders) -> tuple[nn.Module, list[nn.Module]]:
        loading_device = "cpu" if self.is_swapping_blocks else accelerator.device

        attn_mode = "torch"
        if args.xformers:
            attn_mode = "xformers"
        if args.attn_mode is not None:
            attn_mode = args.attn_mode

        logger.info(f"Loading MOSS-Image DiT with attn_mode={attn_mode}, split_attn: {args.split_attn}...")
        model = moss_image_utils.load_moss_image_model(
            accelerator.device,
            args.pretrained_model_name_or_path,
            attn_mode,
            args.split_attn,
            loading_device,
            weight_dtype,
            disable_mmap=args.disable_mmap_load_safetensors,
            convrot_int8=args.convrot_int8,
            convrot_int8_bwd=args.convrot_int8_bwd,
        )
        self.dit_convrot_int8 = convrot_int8_utils.is_convrot_int8_model(model)

        self._use_unsloth_offload_checkpointing = args.unsloth_offload_checkpointing

        if self.is_swapping_blocks:
            logger.info(f"enable block swap: blocks_to_swap={args.blocks_to_swap}")
            model.enable_block_swap(args.blocks_to_swap, accelerator.device, supports_backward=True)

        return model, text_encoders

    def get_tokenize_strategy(self, args):
        return strategy_moss_image.MossImageTokenizeStrategy(args.moss_max_token_length, args.tokenizer_cache_dir)

    def get_tokenizers(self, tokenize_strategy: strategy_moss_image.MossImageTokenizeStrategy):
        return [tokenize_strategy.tokenizer]

    def get_latents_caching_strategy(self, args):
        return strategy_moss_image.MossImageLatentsCachingStrategy(args.cache_latents_to_disk, args.vae_batch_size, args.skip_cache_check)

    def get_text_encoding_strategy(self, args):
        return strategy_moss_image.MossImageTextEncodingStrategy()

    def get_text_encoder_outputs_caching_strategy(self, args):
        if args.cache_text_encoder_outputs:
            return strategy_moss_image.MossImageTextEncoderOutputsCachingStrategy(
                args.cache_text_encoder_outputs_to_disk, args.text_encoder_batch_size, args.skip_cache_check, False
            )
        return None

    def post_process_network(self, args, accelerator, network, text_encoders, unet):
        pass

    def get_models_for_text_encoding(self, args, accelerator, text_encoders):
        if args.cache_text_encoder_outputs:
            return None
        return text_encoders

    def cast_text_encoder(self, args):
        return False  # the text encoder stays in bf16 regardless of the mixed precision setting

    def cast_vae(self, args):
        return False  # the VAE stays in float32

    def cast_unet(self, args):
        # The DiT is loaded in weight_dtype by load_moss_image_model. `Module.to(dtype)` would also cast the fp32
        # `scale_weight` buffers of the ConvRot INT8 layers, so the cast is skipped here.
        return False

    def cache_text_encoder_outputs_if_needed(
        self, args, accelerator: Accelerator, unet, vae, text_encoders, dataset: train_util.DatasetGroup, weight_dtype
    ):
        if args.cache_text_encoder_outputs:
            if not args.lowram:
                # the DiT is not loaded yet, so only the VAE is moved
                logger.info("move vae to cpu to save memory")
                org_vae_device = vae.device
                vae.to("cpu")
                clean_memory_on_device(accelerator.device)

            logger.info("move text encoder to gpu")
            text_encoders[0].to(accelerator.device)

            # no autocast: the text encoder is bf16 and the official pipeline runs it in bf16
            dataset.new_cache_text_encoder_outputs(text_encoders, accelerator)

            if args.sample_prompts is not None:
                logger.info(f"cache Text Encoder outputs for sample prompts: {args.sample_prompts}")

                tokenize_strategy = strategy_base.TokenizeStrategy.get_strategy()
                text_encoding_strategy = strategy_base.TextEncodingStrategy.get_strategy()

                # args.sample_prompts is a list of strings from ComfyUI, not a file path
                prompts = moss_image_train_utils.load_sample_prompts(args.sample_prompts)
                sample_prompts_te_outputs = {}
                with torch.no_grad():
                    for prompt_dict in prompts:
                        for p in [prompt_dict.get("prompt", ""), prompt_dict.get("negative_prompt", "")]:
                            if p not in sample_prompts_te_outputs:
                                logger.info(f"  cache TE outputs for: {p}")
                                tokens = tokenize_strategy.tokenize(p)
                                sample_prompts_te_outputs[p] = text_encoding_strategy.encode_tokens(
                                    tokenize_strategy, text_encoders, tokens
                                )
                self.sample_prompts_te_outputs = sample_prompts_te_outputs

            accelerator.wait_for_everyone()

            logger.info("move text encoder back to cpu")
            text_encoders[0].to("cpu")

            if not args.lowram:
                logger.info("move vae back to original device")
                vae.to(org_vae_device)

            clean_memory_on_device(accelerator.device)
        else:
            text_encoders[0].to(accelerator.device)

    def sample_images(self, epoch, global_step, validation_settings):
        text_encoders = self.get_models_for_text_encoding(self.args, self.accelerator, self.text_encoder)
        te = text_encoders[0] if text_encoders is not None else None

        text_encoding_strategy = strategy_base.TextEncodingStrategy.get_strategy()
        tokenize_strategy = strategy_base.TokenizeStrategy.get_strategy()

        save_dir = os.path.join(self.args.output_dir, "sample")
        existing_files = set(os.listdir(save_dir)) if os.path.exists(save_dir) else set()

        moss_image_train_utils.sample_images(
            self.accelerator,
            self.args,
            epoch,
            global_step,
            self.unet,
            self.vae,
            te,
            tokenize_strategy,
            text_encoding_strategy,
            self.sample_prompts_te_outputs,
            force=True,
            validation_settings=validation_settings,
        )

        clean_memory_on_device(self.accelerator.device)

        if not os.path.exists(save_dir):
            return None

        new_files = sorted(
            [f for f in os.listdir(save_dir) if f not in existing_files and f.endswith(".png")],
            key=lambda f: os.path.getmtime(os.path.join(save_dir, f)),
        )
        if not new_files:
            return None

        images = []
        for fname in new_files:
            img = Image.open(os.path.join(save_dir, fname)).convert("RGB")
            img_tensor = torch.from_numpy(np.array(img)).float() / 255.0
            images.append(img_tensor)

        return torch.stack(images)

    def get_noise_scheduler(self, args: argparse.Namespace, device: torch.device) -> Any:
        return sd3_train_utils.FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=moss_image_train_utils.NUM_TRAIN_TIMESTEPS, shift=args.discrete_flow_shift
        )

    def encode_images_to_latents(self, args, accelerator, vae: flux2_vae.AutoEncoder, images):
        # raw latents [B, 32, H/8, W/8] (same as the cache). The VAE is float32: run outside autocast.
        with torch.autocast(device_type=vae.device.type, enabled=False):
            return vae.encode(images.to(vae.dtype))

    def shift_scale_latents(self, args, latents):
        # raw latents [B, 32, H/8, W/8] -> DiT input [B, 128, H/16, W/16] (2x2 patchify + BatchNorm normalization)
        latents = flux2_vae.patchify_latents(latents)
        return flux2_vae.normalize_latents(latents, self.bn_running_mean, self.bn_running_var)

    def get_noise_pred_and_target(
        self,
        args,
        accelerator,
        noise_scheduler,
        latents,
        batch,
        text_encoder_conds,
        unet,
        network,
        weight_dtype,
        train_unet,
        is_train=True,
    ):
        dit: moss_image_models.MossImage = unet

        noise = torch.randn_like(latents)

        # Timesteps and sigmas are kept in float32 (bf16 would quantize sigma * 1000 to multiples of 4). The DiT casts
        # the noisy input to its own dtype.
        noisy_model_input, timesteps, sigmas = flux_train_utils.get_noisy_model_input_and_timesteps(
            args, noise_scheduler, latents, noise, accelerator.device, torch.float32
        )
        # timesteps are sigma * 1000: passed to the DiT as is (the official pipeline does not divide by 1000)

        prompt_embeds, attn_mask = text_encoder_conds[:2]  # caption_dropout_rate (cached outputs) is not needed here
        prompt_embeds = prompt_embeds.to(accelerator.device, dtype=weight_dtype)
        attn_mask = attn_mask.to(accelerator.device)

        # Gradient checkpointing (non-reentrant) needs an input which requires grad
        if args.gradient_checkpointing:
            noisy_model_input.requires_grad_(True)
            prompt_embeds.requires_grad_(True)

        with torch.set_grad_enabled(is_train), accelerator.autocast():
            model_pred = dit(noisy_model_input, timesteps, prompt_embeds, attn_mask)

        # Rectified flow target: v = noise - x0
        target = noise - latents

        # 1 for logit_normal (the official training uses no loss weighting). The local sampler returns sigmas=None for
        # uniform/sigmoid/shift/flux_shift sampling; None tells the training loop to apply no per-sample weighting.
        weighting = None if sigmas is None else flux_train_utils.compute_loss_weighting_for_sd3(args.weighting_scheme, sigmas)

        return model_pred, target, timesteps, weighting

    def process_batch(
        self,
        batch,
        text_encoders,
        unet,
        network,
        vae,
        noise_scheduler,
        vae_dtype,
        weight_dtype,
        accelerator,
        args,
        text_encoding_strategy,
        tokenize_strategy,
        is_train=True,
        train_text_encoder=True,
        train_unet=True,
    ) -> torch.Tensor:
        """Caption dropout for cached text encoder outputs: dropped samples use the cached unconditional embeddings."""
        text_encoder_outputs_list = batch.get("text_encoder_outputs_list", None)
        if text_encoder_outputs_list is not None:
            moss_text_encoding_strategy: strategy_moss_image.MossImageTextEncodingStrategy = text_encoding_strategy
            caption_dropout_rates = text_encoder_outputs_list[-1]
            # [prompt_embeds, attn_mask, uncond_embeds, uncond_mask] -> [prompt_embeds, attn_mask]
            text_encoder_outputs_list = moss_text_encoding_strategy.drop_cached_text_encoder_outputs(
                *text_encoder_outputs_list[:-1], caption_dropout_rates=caption_dropout_rates
            )
            batch["text_encoder_outputs_list"] = text_encoder_outputs_list + [caption_dropout_rates]

        return super().process_batch(
            batch,
            text_encoders,
            unet,
            network,
            vae,
            noise_scheduler,
            vae_dtype,
            weight_dtype,
            accelerator,
            args,
            text_encoding_strategy,
            tokenize_strategy,
            is_train,
            train_text_encoder,
            train_unet,
        )

    def post_process_loss(self, loss, args, timesteps, noise_scheduler):
        return loss

    def get_sai_model_spec(self, args):
        # moss_image="base" -> modelspec.architecture "moss-image-base/lora"
        return train_util.get_sai_model_spec(None, args, False, True, False, moss_image="base")

    def update_metadata(self, metadata, args):
        metadata["ss_weighting_scheme"] = args.weighting_scheme
        metadata["ss_logit_mean"] = args.logit_mean
        metadata["ss_logit_std"] = args.logit_std
        metadata["ss_mode_scale"] = args.mode_scale
        metadata["ss_timestep_sampling"] = args.timestep_sampling
        metadata["ss_sigmoid_scale"] = args.sigmoid_scale
        metadata["ss_discrete_flow_shift"] = args.discrete_flow_shift
        metadata["ss_convrot_int8"] = self.dit_convrot_int8
        metadata["ss_convrot_int8_text_encoder"] = self.text_encoder_convrot_int8

    def is_text_encoder_not_needed_for_training(self, args):
        return args.cache_text_encoder_outputs and not self.is_train_text_encoder(args)

    def prepare_text_encoder_grad_ckpt_workaround(self, index, text_encoder):
        # The first parameter (token embedding) is int8 with ConvRot INT8 and cannot require grad.
        first_param = next(p for p in text_encoder.parameters() if p.is_floating_point())
        first_param.requires_grad_(True)

    def prepare_unet_with_accelerator(
        self, args: argparse.Namespace, accelerator: Accelerator, unet: torch.nn.Module
    ) -> torch.nn.Module:
        if self._use_unsloth_offload_checkpointing and args.gradient_checkpointing:
            unet.enable_gradient_checkpointing(unsloth_offload=True)

        if not self.is_swapping_blocks:
            model = super().prepare_unet_with_accelerator(args, accelerator, unet)
        else:
            model = accelerator.prepare(unet, device_placement=[not self.is_swapping_blocks])
            accelerator.unwrap_model(model).move_to_device_except_swap_blocks(accelerator.device)
            accelerator.unwrap_model(model).prepare_block_swap_before_forward()

        # CUDA perf switches are independent of torch.compile; apply whenever requested.
        compile_utils.apply_cuda_optimizations(args)

        if args.compile:
            # Per-block torch.compile of the 42 main blocks. ConvRot INT8 Linears are excluded: the custom
            # autograd.Function + autotuned Triton kernels do not compile.
            dit = accelerator.unwrap_model(model)
            compile_utils.compile_transformer(
                args, dit, [dit.layers], disable_linear=self.is_swapping_blocks or convrot_int8_utils.is_convrot_int8_model(dit)
            )

        return model

    def on_validation_step_end(self, args, accelerator, network, text_encoders, unet, batch, weight_dtype):
        if self.is_swapping_blocks:
            accelerator.unwrap_model(unet).prepare_block_swap_before_forward()


def setup_parser() -> argparse.ArgumentParser:
    # train_network.setup_parser() already calls add_dit_training_arguments
    parser = train_network.setup_parser()
    moss_image_train_utils.add_moss_image_model_arguments(parser)
    moss_image_train_utils.add_moss_image_training_arguments(parser)
    return parser

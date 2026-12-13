"""Generate one image per recipe step with a locally run Stable Diffusion model.

Images are written to images/<recipe_id>/<step_no>.png.

Tuned for small GPUs (tested on a 4 GB GTX 1650 under WSL2):
- SD 1.5 at 512x512 in fp32. GTX 16xx cards produce NaNs (black images) in
  fp16; pass --fp16 on GPUs that handle half precision (faster, less VRAM).
- LCM-LoRA, so 6 denoising steps without classifier-free guidance give a usable
  image (about 60 s per image on a GTX 1650 instead of about 6 minutes).
- Model CPU offload, attention slicing and VAE tiling to stay within 4 GB.
- Safety checker disabled (saves VRAM; it also blanks false positives).

How each step is made comes from prompts.build_prompts: most steps are
text-to-image with their own seed (seed + step number) so similar steps still
differ; steps showing the dish (shaping, cooling) are img2img from the finished
dish image so they match it; steps with nothing visual reuse the previous image.
"""

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import LCMScheduler, StableDiffusionImg2ImgPipeline, StableDiffusionPipeline
from PIL import Image

from llm_prompts import DEFAULT_LLM, build_llm_prompts
from prompts import StepPrompt, build_prompts, generation_order
from recipes import DEFAULT_CSV, Recipe, get_recipe

DEFAULT_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
LCM_LORA = "latent-consistency/lcm-lora-sdv1-5"
DEFAULT_OUT = Path(__file__).parent / "images"

# Only used without LCM (guidance > 1); LCM mode runs without negative prompts.
NEGATIVE = (
    "text, watermark, logo, cartoon, illustration, blurry, lowres, "
    "deformed hands, extra fingers, people's faces"
)


def load_pipeline(
    model: str = DEFAULT_MODEL, device: str = "cuda", fp16: bool = False, lcm: bool = True
) -> StableDiffusionPipeline:
    dtype = torch.float16 if fp16 and device == "cuda" else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(
        model, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False
    )
    if lcm:
        pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
        pipe.load_lora_weights(LCM_LORA)
        pipe.fuse_lora()
    if device == "cuda":
        # Keeps only the active component (text encoder, UNet or VAE) on the GPU.
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    pipe.enable_attention_slicing()  # lowers peak VRAM, slight speed cost
    pipe.vae.enable_tiling()  # lowers VRAM peak of the final decode
    pipe.set_progress_bar_config(disable=True)
    return pipe


def encode_image(pipe: StableDiffusionPipeline, image: Image.Image) -> torch.Tensor:
    """Encode an image to latents for img2img, then free the VAE from the GPU.

    Passing a PIL image to img2img makes it run the VAE encoder before the
    UNet, and model CPU offload then leaves the VAE on the GPU next to the
    UNet. On a 4 GB card that overflows into shared memory and makes img2img
    about 4x slower, so the encoding is done here and the hooks reset.
    """
    x = pipe.image_processor.preprocess(image).to(pipe._execution_device, pipe.vae.dtype)
    with torch.no_grad():
        latents = pipe.vae.encode(x).latent_dist.mode() * pipe.vae.config.scaling_factor
    pipe.maybe_free_model_hooks()
    return latents


def generate_step_images(
    pipe: StableDiffusionPipeline,
    recipe: Recipe,
    out_dir: Path = DEFAULT_OUT,
    seed: int = 42,
    steps: int = 6,
    guidance: float = 1.0,
    overwrite: bool = False,
    prompts: list[StepPrompt] | None = None,
) -> list[Path]:
    """Generate and save an image for each step of the recipe; return the paths.

    Steps are produced in dependency order (finished dish before the steps
    derived from it), but saved under their own step numbers.
    """
    recipe_dir = out_dir / str(recipe.id)
    recipe_dir.mkdir(parents=True, exist_ok=True)
    prompts = prompts if prompts is not None else build_prompts(recipe)
    paths = [recipe_dir / f"{i}.png" for i in range(1, len(prompts) + 1)]
    img2img = None
    for idx in generation_order(prompts):
        p, path, n = prompts[idx], paths[idx], idx + 1
        if path.exists() and not overwrite:
            print(f"  step {n}: exists, skipping ({path})")
            continue
        if p.copy_of is not None:
            shutil.copyfile(paths[p.copy_of], path)
            print(f"  step {n}: nothing visual, same image as step {p.copy_of + 1} -> {path}")
            continue
        # A different seed per step keeps similar prompts from producing
        # near-identical pictures; still reproducible for a given --seed.
        generator = torch.Generator(device="cpu").manual_seed(seed + idx)
        start = time.perf_counter()
        if p.init_from is None:
            print(f"  step {n}: {p.text}")
            image = pipe(
                p.text,
                negative_prompt=NEGATIVE,
                num_inference_steps=steps,
                guidance_scale=guidance,
                generator=generator,
            ).images[0]
        else:
            print(f"  step {n} (from step {p.init_from + 1}, strength {p.strength}): {p.text}")
            if img2img is None:
                # Shares the loaded weights; no extra memory.
                img2img = StableDiffusionImg2ImgPipeline.from_pipe(pipe)
                img2img.set_progress_bar_config(disable=True)
            # img2img only runs strength * steps denoising steps; scale up so the
            # derived image gets about as many as a text-to-image one.
            image = img2img(
                p.text,
                image=encode_image(pipe, Image.open(paths[p.init_from]).convert("RGB")),
                strength=p.strength,
                negative_prompt=NEGATIVE,
                num_inference_steps=math.ceil(steps / p.strength),
                guidance_scale=guidance,
                generator=generator,
            ).images[0]
        if np.asarray(image).max() == 0:
            raise RuntimeError(
                "Generated an all-black image (NaNs in half precision?). "
                "Run without --fp16."
            )
        image.save(path)
        print(f"          {time.perf_counter() - start:.1f}s -> {path}")
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate an image for each recipe step.")
    parser.add_argument("titles", nargs="+", help='Recipe title(s), e.g. "No-Bake Nut Cookies"')
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to the recipes CSV")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
    parser.add_argument(
        "--prompts", choices=["rules", "llm"], default="rules",
        help="Prompt source: rule-based, or LLM-described with rule fallback (needs Ollama)",
    )
    parser.add_argument("--llm", default=DEFAULT_LLM, help="Ollama model for --prompts llm")
    parser.add_argument("--llm-cpu", action="store_true",
                        help="Run the LLM on the CPU (for models larger than the GPU)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id or local path")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--steps", type=int, default=None, help="Denoising steps (default: 6 with LCM, 30 without)"
    )
    parser.add_argument(
        "--guidance", type=float, default=None,
        help="Guidance scale (default: 1.0 with LCM, 7.5 without)",
    )
    parser.add_argument("--fp16", action="store_true", help="Half precision (not for GTX 16xx)")
    parser.add_argument(
        "--no-lcm", action="store_true", help="Plain SD 1.5 sampling: slower, more steps"
    )
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing images")
    args = parser.parse_args()

    try:
        recipes = [get_recipe(t, args.csv) for t in args.titles]
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 1

    # Build every prompt before loading Stable Diffusion: the LLM and SD do not
    # fit on a small GPU together (the LLM is unloaded after each call).
    plans = {}
    for r in recipes:
        if args.prompts == "llm":
            print(f"Writing prompts with {args.llm}: {r.title}")
            plans[r.id] = build_llm_prompts(r, args.llm, cpu=args.llm_cpu)
        else:
            plans[r.id] = build_prompts(r)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: no CUDA GPU found, running on CPU (very slow).", file=sys.stderr)
    lcm = not args.no_lcm
    steps = args.steps if args.steps is not None else (6 if lcm else 30)
    guidance = args.guidance if args.guidance is not None else (1.0 if lcm else 7.5)
    pipe = load_pipeline(args.model, device, args.fp16, lcm)

    for recipe in recipes:
        print(f"{recipe.title} (id {recipe.id}), {len(recipe.steps)} steps")
        generate_step_images(
            pipe, recipe, args.out, args.seed, steps, guidance, args.overwrite, plans[recipe.id]
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

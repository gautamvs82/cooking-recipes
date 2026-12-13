"""Generate one image per recipe step with a locally run Stable Diffusion model.

Images are written to images/<recipe_id>/<step_no>.png.

Tuned for small GPUs (tested on a 4 GB GTX 1650 under WSL2):
- SD 1.5 at 512x512 in fp32. GTX 16xx cards produce NaNs (black images) in
  fp16; pass --fp16 on GPUs that handle half precision (faster, less VRAM).
- LCM-LoRA, so 6 denoising steps without classifier-free guidance give a usable
  image (about 60 s per image on a GTX 1650 instead of about 6 minutes).
- Model CPU offload, attention slicing and VAE tiling to stay within 4 GB.
- Safety checker disabled (saves VRAM; it also blanks false positives).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from diffusers import LCMScheduler, StableDiffusionPipeline

from prompts import build_prompts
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


def generate_step_images(
    pipe: StableDiffusionPipeline,
    recipe: Recipe,
    out_dir: Path = DEFAULT_OUT,
    seed: int = 42,
    steps: int = 6,
    guidance: float = 1.0,
    overwrite: bool = False,
) -> list[Path]:
    """Generate and save an image for each step of the recipe; return the paths."""
    recipe_dir = out_dir / str(recipe.id)
    recipe_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, prompt in enumerate(build_prompts(recipe), 1):
        path = recipe_dir / f"{i}.png"
        paths.append(path)
        if path.exists() and not overwrite:
            print(f"  step {i}: exists, skipping ({path})")
            continue
        print(f"  step {i}: {prompt}")
        # Same seed for every step of a recipe keeps the look more consistent.
        generator = torch.Generator(device="cpu").manual_seed(seed)
        start = time.perf_counter()
        image = pipe(
            prompt,
            negative_prompt=NEGATIVE,
            num_inference_steps=steps,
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
    parser.add_argument("title", help='Recipe title, e.g. "No-Bake Nut Cookies"')
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to the recipes CSV")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output directory")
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
        recipe = get_recipe(args.title, args.csv)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("Warning: no CUDA GPU found, running on CPU (very slow).", file=sys.stderr)
    lcm = not args.no_lcm
    steps = args.steps if args.steps is not None else (6 if lcm else 30)
    guidance = args.guidance if args.guidance is not None else (1.0 if lcm else 7.5)
    pipe = load_pipeline(args.model, device, args.fp16, lcm)

    print(f"{recipe.title} (id {recipe.id}), {len(recipe.steps)} steps")
    generate_step_images(
        pipe, recipe, args.out, args.seed, steps, guidance, args.overwrite
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

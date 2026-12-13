# cooking-recipes
Cooking recipe with photographs   

## Setup

Requires [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (tested on a 4 GB GTX 1650 under WSL2).
Put the RecipeNLG CSV at `data/RecipeNLG_dataset_100.csv`, then:

```bash
uv sync
```

## Usage

```bash
# Print a recipe's steps
uv run python recipes.py "No-Bake Nut Cookies"

# Print the image prompt built for each step (no GPU needed)
uv run python prompts.py "No-Bake Nut Cookies"

# Generate one image per step into images/<recipe_id>/<step_no>.png
uv run python generate_images.py "No-Bake Nut Cookies"

# Build the static browsing site into site/ and open site/index.html
uv run python build_site.py
```

The site lists all recipes (searchable by title or ingredient); each recipe page
shows the ingredients and every step next to its image. Use the ← / → keys to move
between recipes and click an image to enlarge it. Re-run `build_site.py` after
generating more images.

Images are generated locally with Stable Diffusion 1.5 + LCM-LoRA in fp32
(GTX 16xx cards produce black images in fp16; pass `--fp16` on other GPUs).
Prompts come from rule-based rewriting of each step in `prompts.py`.

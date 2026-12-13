"""Hybrid image prompts: a local LLM describes each step, code assembles the prompt.

The LLM (via Ollama, default llama3.2:3b) is asked for structured fields per
step, not a finished prompt:

    step, action, container, food (colour/texture/state), hands_or_tools, camera

Code then validates the fields, strips what Stable Diffusion cannot draw
(counts, quantities), and assembles "food, container, tools, camera, STYLE".
`step` and `action` (a verb copied from the step) catch a small model losing
count and describing the wrong step. Any step whose fields fail validation
falls back to the rule-based prompt from prompts.py, and so does the whole
recipe if Ollama is unreachable or keeps returning invalid JSON.

The image plan (reuse the previous image, img2img from a shaping step) comes
from the rules: in testing, the 3B model marked real steps as "nothing new"
too often to be trusted with it.

The rule-based description of each step is passed to the LLM as parser notes
to correct and enrich, which keeps a small model from inventing the wrong food.

Results are cached in prompts/<recipe_id>-<model>.json (raw LLM fields plus the final
prompts) so they are reproducible, reviewable and editable by hand.
"""

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

from prompts import STYLE, StepPrompt, build_prompts, generation_order
from recipes import DEFAULT_CSV, Recipe, get_recipe

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_LLM = "llama3.2:3b"
DEFAULT_CACHE = Path(__file__).parent / "prompts"
CAMERAS = ["overhead view", "side view", "close-up", "45 degree angle"]
MAX_FOOD_WORDS = 25

SYSTEM = """You plan food photographs, one per recipe step. For each step describe only what a
camera would SEE at the end of that step.

Fields for every step:
- step: the step number.
- action: the main verb of that step, copied exactly from its text (for example "stir").
- container: the pan, bowl, dish, board or surface the food is in or on.
- food: the food's appearance right now: colour, texture, whether ingredients are still
  separate or already mixed, bubbling, melted, shaped. Name the real food (for example
  "caramel" or "cereal coated in caramel"); never call something dough or batter unless it is.
- hands_or_tools: hands, spoon, whisk, knife, oven mitts, or "" if none.
- camera: one of "overhead view", "side view", "close-up", "45 degree angle".

Return exactly one entry per step, in order, even if a step shows little change.

Rules: no numbers, counts, quantities, times or temperatures (pictures cannot show them).
No heat settings. Never show the finished dish before the recipe makes it. Make consecutive
steps look different (change the camera or what is happening). Keep food under 25 words.
Parser notes are given for each step; they may be wrong or vague, so correct and improve them."""

# One worked example (not from the dataset) showing the expected style.
EXAMPLE_USER = """Recipe: Lemon Rice Pudding
Ingredients:
- 1 c. rice
- 4 c. milk
- 1/2 c. sugar
- 1 lemon, zested
Steps:
1. Put rice and milk in a saucepan. (parser notes: rice and milk being added to a saucepan)
2. Simmer 30 minutes, stirring often. (parser notes: saucepan of mixture, bubbling)
3. Stir in sugar and lemon zest. (parser notes: sugar being added to mixture)
4. Spoon into 6 bowls and chill. (parser notes: finished Lemon Rice Pudding, chilled)
5. Serves 6. (parser notes: finished Lemon Rice Pudding on a plate)"""

EXAMPLE_ASSISTANT = json.dumps({"steps": [
    {"step": 1, "action": "put", "container": "saucepan",
     "food": "dry white rice grains sitting in cold milk, not yet mixed",
     "hands_or_tools": "", "camera": "overhead view"},
    {"step": 2, "action": "simmer", "container": "saucepan on a gas stove",
     "food": "creamy white rice simmering, small bubbles, steam",
     "hands_or_tools": "wooden spoon", "camera": "side view"},
    {"step": 3, "action": "stir", "container": "saucepan",
     "food": "thick creamy rice pudding with bright yellow lemon zest being stirred in",
     "hands_or_tools": "wooden spoon", "camera": "close-up"},
    {"step": 4, "action": "spoon", "container": "small glass bowls in the refrigerator",
     "food": "rice pudding topped with lemon zest, chilled",
     "hands_or_tools": "", "camera": "45 degree angle"},
    {"step": 5, "action": "serves", "container": "small glass bowls on a table",
     "food": "creamy rice pudding topped with lemon zest, ready to eat",
     "hands_or_tools": "spoon", "camera": "45 degree angle"},
]})

SCHEMA = {
    "type": "object",
    "properties": {"steps": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "step": {"type": "integer"},
            "action": {"type": "string"},
            "container": {"type": "string"},
            "food": {"type": "string"},
            "hands_or_tools": {"type": "string"},
            "camera": {"type": "string", "enum": CAMERAS},
        },
        "required": ["step", "action", "container", "food", "hands_or_tools", "camera"],
    }}},
    "required": ["steps"],
}

# Counts, quantities, times and temperatures that a picture cannot show.
NUMERIC = re.compile(
    r"\b(?:\d+(?:[./-]\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|dozen|"
    r"several|a few)\s*(?:-?(?:inch|quart|qt|cups?|c\.|tbsp\.?|tsp\.?|teaspoons?|tablespoons?|"
    r"minutes?|hours?|degrees?|°|oz\.?|pounds?|lbs?\.?|pieces?|servings?)\b)?",
    re.IGNORECASE,
)


def user_message(recipe: Recipe, notes: list[str]) -> str:
    lines = [f"Recipe: {recipe.title}", "Ingredients:"]
    lines += [f"- {x}" for x in recipe.ingredients]
    lines.append("Steps:")
    lines += [f"{i}. {s} (parser notes: {n})" for i, (s, n) in enumerate(zip(recipe.steps, notes), 1)]
    return "\n".join(lines)


def ask_llm(recipe: Recipe, notes: list[str], model: str, url: str = OLLAMA_URL,
            seed: int = 42, cpu: bool = False) -> list[dict]:
    """Return the LLM's per-step fields. Raises on transport or JSON errors."""
    body = {
        "model": model,
        "stream": False,
        "format": SCHEMA,
        "keep_alive": 0,  # unload right away: Stable Diffusion needs the whole GPU
        # Cap the output: with a JSON schema, small models sometimes never stop.
        "options": {"temperature": 0.2, "seed": seed,
                    "num_predict": 120 * len(recipe.steps) + 100,
                    # num_gpu 0 runs on the CPU: for models too big for a small GPU.
                    **({"num_gpu": 0} if cpu else {})},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": EXAMPLE_USER},
            {"role": "assistant", "content": EXAMPLE_ASSISTANT},
            {"role": "user", "content": user_message(recipe, notes)},
        ],
    }
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    # CPU generation is several times slower than on the GPU.
    timeout = (900 if cpu else 120) + (60 if cpu else 10) * len(recipe.steps)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content = json.loads(resp.read())["message"]["content"]
    return json.loads(content)["steps"]


def clean_field(text: str) -> str:
    text = NUMERIC.sub(" ", str(text))
    text = re.sub(r"\s+", " ", text).strip(" ,.;")
    return re.sub(r"\s+([,.;])", r"\1", text)


SURFACES = re.compile(r"paper|sheet|board|plate|platter|counter|tray|rack|towel|table")


def head(phrase: str) -> str:
    """Last word of a phrase, roughly its head noun: "heavy saucepan" -> "saucepan"."""
    words = re.findall(r"[a-z]+", phrase.lower())
    return words[-1] if words else ""


def assemble(fields: dict, step_no: int, step_text: str) -> str | None:
    """Build the prompt from one step's fields, or None if they are unusable."""
    action = str(fields.get("action", "")).strip().lower()
    stem = action[:4]
    if fields.get("step") != step_no or not stem or stem not in step_text.lower():
        return None  # describes some other step
    food = clean_field(fields.get("food", ""))
    container = clean_field(fields.get("container", ""))
    tools = clean_field(fields.get("hands_or_tools", ""))
    camera = fields.get("camera") if fields.get("camera") in CAMERAS else ""
    if camera and camera in food.lower():
        camera = ""
    if len(food.split()) < 2:
        return None
    food = " ".join(food.split()[:MAX_FOOD_WORDS])
    where = ""
    if container and head(container) not in food.lower():
        if re.match(r"(?:in|on|inside|into)\b", container):
            where = container
        else:
            article = "" if re.match(r"(?:a|an|the|some)\b", container) else "a "
            where = f"{'on' if SURFACES.search(container) else 'in'} {article}{container}"
    if tools.lower() in ("", "none", "no", "n/a") or head(tools) in food.lower():
        tools = ""
    return ", ".join(p for p in (food, where, tools, camera, STYLE) if p)


def to_step_prompts(fields: list[dict], recipe: Recipe,
                    rules: list[StepPrompt]) -> tuple[list[StepPrompt], list[int]]:
    """Merge LLM descriptions with the rule-based image plan.

    Returns the prompts and the (0-based) steps that fell back to the rules.
    """
    by_step = {f.get("step"): f for f in fields if isinstance(f, dict)}
    prompts: list[StepPrompt] = []
    fell_back: list[int] = []
    for i, rule in enumerate(rules):
        if rule.copy_of is not None:  # nothing visual: reuse that step's image
            prompts.append(StepPrompt(prompts[rule.copy_of].text, copy_of=rule.copy_of))
            continue
        f = by_step.get(i + 1)
        text = assemble(f, i + 1, recipe.steps[i]) if f else None
        if text is None:
            text = rule.text
            fell_back.append(i)
        prompts.append(StepPrompt(text, init_from=rule.init_from, strength=rule.strength))
    return prompts, fell_back


def build_llm_prompts(recipe: Recipe, model: str = DEFAULT_LLM, cache_dir: Path = DEFAULT_CACHE,
                      refresh: bool = False, verbose: bool = True,
                      cpu: bool = False) -> list[StepPrompt]:
    """Return how to produce each step's image, using the LLM where it gives valid fields."""
    cache = cache_dir / f"{recipe.id}-{re.sub(r'[^A-Za-z0-9.]+', '_', model)}.json"
    rules = build_prompts(recipe)
    fields: list[dict] = []
    if cache.exists() and not refresh:
        # Reuse the LLM's raw fields; prompts are re-assembled so changes to the
        # assembly rules apply without asking the LLM again.
        data = json.loads(cache.read_text())
        if data.get("model") == model and data.get("steps") == recipe.steps:
            fields = data.get("llm_fields") or []

    notes = [p.text.replace(f", {STYLE}", "") for p in rules]
    for attempt in range(0 if fields else 2):
        try:
            fields = ask_llm(recipe, notes, model, seed=42 + attempt, cpu=cpu)
            if len(fields) == len(recipe.steps):
                break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError) as e:
            if verbose:
                print(f"  LLM call failed ({e}); attempt {attempt + 1}/2", file=sys.stderr)
    prompts, fell_back = to_step_prompts(fields, recipe, rules)
    if verbose and fell_back:
        print(f"  {recipe.title}: rule-based fallback for steps {[i + 1 for i in fell_back]}",
              file=sys.stderr)

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({
        "model": model, "title": recipe.title, "steps": recipe.steps,
        "llm_fields": fields, "fallback_steps": [i + 1 for i in fell_back],
        "prompts": [p.__dict__ for p in prompts],
    }, indent=2))
    assert sorted(generation_order(prompts)) == list(range(len(prompts)))
    return prompts


def main() -> int:
    parser = argparse.ArgumentParser(description="Print LLM-assisted image prompts for a recipe.")
    parser.add_argument("title", help='Recipe title, e.g. "No-Bake Nut Cookies"')
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to the recipes CSV")
    parser.add_argument("--llm", default=DEFAULT_LLM, help="Ollama model name")
    parser.add_argument("--refresh", action="store_true", help="Ignore the cache and ask again")
    parser.add_argument("--cpu", action="store_true", help="Run the LLM on the CPU (num_gpu 0)")
    args = parser.parse_args()
    try:
        recipe = get_recipe(args.title, args.csv)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 1
    for i, (step, p) in enumerate(zip(recipe.steps, build_llm_prompts(
            recipe, args.llm, refresh=args.refresh, cpu=args.cpu)), 1):
        how = (f"img2img from step {p.init_from + 1}" if p.init_from is not None else
               f"same image as step {p.copy_of + 1}" if p.copy_of is not None else "text2img")
        print(f"{i}. {step}\n   -> {p.text}\n      [{how}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

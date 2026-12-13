"""Rule-based rewriting of recipe steps into image-generation prompts.

Raw steps make poor prompts: "Stir over medium heat until mixture bubbles"
names neither the pan nor what is in it, and a model reads verbs poorly. These
rules keep a running scene state through the recipe and describe what the food
*looks like* at each step:

- vessel:  the last container mentioned ("saucepan"), carried to later steps
- state:   raw ingredients -> a named mixture ("caramel", "batter") -> solids
           coated in it -> shaped pieces -> the finished dish
- heat:    repeated cooking steps get visibly further along ("thicker, darker")
- camera:  each kind of action gets its own framing (overhead for adding
           ingredients, side view with steam for boiling, hands for shaping),
           so consecutive steps do not render as the same picture

Each step also says how its image should be made (see StepPrompt): once food
has been shaped or pressed, later steps that leave it where it is (cooling,
chilling, "let stand until firm") are derived with img2img from the shaping
step's image, so they show the same pieces on the same surface; steps with
nothing visual reuse the previous step's image.

Stable Diffusion 1.5 reads only the first 77 CLIP tokens, so prompts are kept
short: at most MAX_CONTENTS ingredients and a compact style suffix.
"""

import argparse
import re
import sys
from dataclasses import dataclass, field

from recipes import DEFAULT_CSV, Recipe, get_recipe

STYLE = "food photography, home kitchen, natural light, realistic, high detail"
MAX_CONTENTS = 4
FOLLOW_STRENGTH = 0.6  # img2img strength for steps derived from the shaping step

# (pattern, canonical vessel). When a step names several vessels the last one
# mentioned wins, because that is usually where the food ends up
# ("Mix ... and place in a buttered baking dish").
VESSELS = [
    (r"slow cooker|crock-?pot", "slow cooker"),
    (r"(?:casserole|baking) dish|casserole", "baking dish"),
    (r"sauce ?pan|kettle", "saucepan"),
    (r"\bpot\b", "cooking pot"),
    (r"skillet|frying pan", "skillet"),
    (r"loaf pan", "loaf pan"),
    (r"muffin (?:tin|pan|cups?)", "muffin tin"),
    (r"pie (?:pan|plate|shell|crust)|\bcrust\b", "pie dish"),
    (r"(?:cookie|baking) sheet", "baking sheet"),
    (r"wax(?:ed)? paper", "sheet of wax paper"),
    (r"\bmold\b", "gelatin mold"),
    (r"blender", "blender"),
    (r"food processor", "food processor"),
    (r"\bmixer\b", "stand mixer bowl"),
    (r"\bbowl\b", "mixing bowl"),
    (r"platter|serving dish|\bplate\b", "serving platter"),
    (r"cutting board", "cutting board"),
    (r"\d+\s*x\s*\d+[^.;,]*?\bpan\b|\bbaking pan\b", "baking pan"),
    (r"\bpan\b", "pan"),
]

# Actions in priority order: when a step has several verbs ("Mix soup and
# cream; pour over chicken. Bake ..."), the earliest entry in this list wins.
# Each entry: (key, verb pattern).
ACTIONS = [
    ("serve", r"^(?:serve|makes|yields?)"),  # only at the start of a step
    ("bake", r"bake[sd]?|baking|roast"),
    ("chill", r"chill|refrigerat\w*|freez\w*"),
    ("press", r"press"),
    ("shape", r"drop|shape|roll|form"),
    ("cut", r"cut|slice|dice|chop|debone"),
    ("boil", r"boil\w*|bubbl\w*|simmer\w*"),
    ("melt", r"melt\w*"),
    ("cook", r"cook\w*|fry|fried|brown|saut\w*|heat"),
    ("microwave", r"microwave"),
    ("pour", r"pour\w*"),
    ("top", r"spread|layer|top|sprinkle|dot"),
    ("beat", r"beat|whisk|cream"),
    ("mix", r"mix\w*|stir\w*|combin\w*|blend|fold|add"),
    ("drain", r"drain\w*"),
    ("wash", r"wash\w*|rinse"),
    ("cool", r"cool|stand|set|firm"),
]
HEAT = {"boil", "melt", "cook", "microwave"}
MIXING = {"mix", "beat"} | HEAT
DISH_ACTIONS = {"shape", "press", "bake", "chill", "cool"}
# Steps that leave shaped food in place; derived from the shaping step's image.
FOLLOWS_SHAPE = {None, "cool", "chill"}

# Framing and visible cues per action, so each kind of step looks different.
CAMERA = {
    "add": "overhead view",
    "mix": "close-up, wooden spoon stirring",
    "beat": "close-up, whisk",
    "boil": "side view on a gas stove, bubbles and steam",
    "melt": "side view on the stove, melting",
    "cook": "side view on a gas stove, steam",
    "microwave": "inside a microwave",
    "pour": "side view, pouring",
    "top": "overhead view",
    "cut": "on a cutting board, knife, close-up",
    "shape": "close-up of hands",
    "press": "overhead view, hands pressing",
    "bake": "inside the oven, warm light",
    "chill": "inside the refrigerator",
    "cool": "on the kitchen counter",
    "drain": "in a colander in the sink",
    "wash": "under running water in the sink",
    "serve": "45 degree angle",
}

# Ingredients that do not show up in a picture; left out of the contents.
INVISIBLE = {
    "salt", "pepper", "soda", "baking soda", "baking powder", "vanilla",
    "cream of tartar", "water", "oil", "cinnamon", "nutmeg", "garlic powder",
    "onion powder", "paprika", "seasoning", "salt and pepper", "spices",
}
# Food words that steps use but the NER list often misses ("Stir in vanilla
# and cereal" while NER says "bite size shredded rice biscuits").
EXTRA_FOODS = ["cereal", "stuffing", "topping", "noodles", "macaroni", "crackers",
               "marshmallows", "raisins", "croutons", "bread crumbs"]
# Pieces that stay visible inside a sauce ("cereal and nuts coated in caramel").
CHUNKY = re.compile(r"nut|pecan|walnut|almond|peanut\b|cereal|biscuit|cracker|raisin|"
                    r"marshmallow|chip|coconut|oat|chicken|beef|meat|corn|pea\b|bean|"
                    r"potato|noodle|macaroni|broccoli|fruit|berr|cherr|apple|rhubarb")
# Shape words in shaping steps -> what the pieces look like.
SHAPES = [
    (r"cluster", "rough lumpy clusters"),
    (r"ball", "round balls"),
    (r"bars?\b|squares", "squares"),
    (r"patt(?:y|ies)", "patties"),
    (r"rolls?\b", "rolls"),
]
# (test on the joined contents, needs heat?, mixture name), first match wins.
MIXTURES = [
    (r"chocolate", False, "melted chocolate"),
    (r"sugar", True, "caramel"),
    (r"flour", False, "batter"),
    (r"cream of|soup|gravy", False, "creamy sauce"),
    (r"cheese", True, "melted cheese sauce"),
    (r"gelatin|jell", False, "gelatin mixture"),
    (r"butter.*sugar|sugar.*butter", False, "creamed butter and sugar"),
    (r"egg", False, "beaten egg mixture"),
]
# Mixtures that coat pieces stirred into them; others hold them ("batter with rhubarb").
SAUCES = {"caramel", "melted chocolate", "melted cheese sauce", "creamy sauce"}

# Phrases like "all ingredients" or "first four ingredients" refer to NER items.
NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


@dataclass
class StepPrompt:
    """How to produce one step's image.

    text:      the prompt
    init_from: 0-based index of the step whose image to start from (img2img),
               or None to generate from text alone
    strength:  img2img strength (how much may change); unused without init_from
    copy_of:   0-based index of a step whose image to reuse unchanged
    """

    text: str
    init_from: int | None = None
    strength: float = FOLLOW_STRENGTH
    copy_of: int | None = None


@dataclass
class Scene:
    vessel: str | None = None
    contents: list[str] = field(default_factory=list)  # visible raw ingredients
    mixture: str | None = None  # name once combined, e.g. "caramel"
    heated: bool = False
    heat_steps: int = 0  # consecutive cooking steps, for visible progression
    shape: str | None = None  # e.g. "rough lumpy clusters", once shaped

    def add(self, items: list[str]) -> list[str]:
        """Add ingredients; return the ones that are new to the scene."""
        new = [x for x in items if x not in self.contents]
        self.contents += new
        return new


def find_vessel(text: str) -> str | None:
    """Return the vessel mentioned last in the text, if any."""
    best_pos, best = -1, None
    for pattern, name in VESSELS:
        for m in re.finditer(pattern, text):
            # Prefer later mentions, compared by where the match ends so that
            # "13 x 9-inch pan" beats the bare "pan" inside it; at equal
            # positions keep the earlier (more specific) pattern.
            if m.end() > best_pos:
                best_pos, best = m.end(), name
    return best


def find_action(text: str) -> str | None:
    for key, pattern in ACTIONS:
        if re.search(rf"\b(?:{pattern})\b", text):
            return key
    return None


def find_ingredients(text: str, ner: list[str]) -> list[str]:
    """Return the visible ingredients mentioned in the step, in recipe order."""
    if re.search(r"\ball (?:the |of the )?ingredients\b", text):
        found = list(dict.fromkeys(ner))
    elif m := re.search(r"\bfirst (\w+) ingredients\b", text):
        n = NUMBER_WORDS.get(m.group(1)) or (int(m.group(1)) if m.group(1).isdigit() else 0)
        found = list(dict.fromkeys(ner[:n]))
    else:
        found = []
        for item in dict.fromkeys(ner):
            # Match the full name, or its head noun for multi-word names
            # ("evaporated milk" in the text matches NER "milk"; NER "brown
            # sugar" matches "sugar"). Singular and plural forms both count.
            head = item.split()[-1]
            candidates = {item, head, head.rstrip("s"), head + "s"}
            if any(re.search(rf"\b{re.escape(c)}\b", text) for c in candidates if len(c) > 2):
                found.append(item)
        found += [w for w in EXTRA_FOODS
                  if re.search(rf"\b{w}\b", text) and not any(w in f for f in found)]
    return [x for x in found if x not in INVISIBLE]


def strip_ingredients(text: str, ner: list[str]) -> str:
    """Remove ingredient names so their words are not read as verbs
    ("brown sugar" is not the action "brown")."""
    for item in sorted(set(ner), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(item)}\b", " ", text)
    return text


def name_mixture(contents: list[str], heated: bool) -> str:
    joined = " ".join(contents)
    for pattern, needs_heat, name in MIXTURES:
        if re.search(pattern, joined) and (heated or not needs_heat):
            return name
    return "mixture"


def join_items(items: list[str]) -> str:
    items = items[-MAX_CONTENTS:]
    if not items:
        return ""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def clean_title(title: str) -> str:
    """Drop parenthetical notes: "Reeses Cups(Candy)" -> "Reeses Cups"."""
    return re.sub(r"\s*\(.*?\)", "", title).strip()


def build_prompts(recipe: Recipe) -> list[StepPrompt]:
    """Return how to produce each recipe step's image."""
    scene = Scene()
    title = clean_title(recipe.title)
    last = len(recipe.steps) - 1
    texts: list[str | None] = []  # None marks "reuse the previous image"
    inits: dict[int, int] = {}  # step -> step whose image it starts from
    shaped_at: int | None = None  # last shaping/pressing step
    shaped_vessel: str | None = None

    for i, step in enumerate(recipe.steps):
        text = step.lower().strip()
        vessel = find_vessel(text)
        found = find_ingredients(text, recipe.ner)
        key = find_action(strip_ingredients(text, recipe.ner))
        removed = bool(re.search(r"(?:off|from) (?:the )?heat", text))

        if not (vessel or found or key) and i != last and texts:
            texts.append(None)  # nothing visual: "Meat will be added later."
            continue

        new = scene.add(found)
        if new:
            shaped_at = None  # food changed since it was shaped; no longer the same look
        if vessel:
            scene.vessel = vessel
        elif scene.vessel is None and key in ("mix", "beat"):
            scene.vessel = "mixing bowl"
        scene.heat_steps = scene.heat_steps + 1 if key in HEAT else 0
        scene.heated = scene.heated or key in HEAT
        where = f"in a {scene.vessel}" if scene.vessel else ""
        into = f"to a {scene.vessel}" if scene.vessel else ""

        is_final = key == "serve" or (i == last and key in (None, "cool", "chill", "top"))
        # Shaped food left where it is ("Let stand until firm") keeps its look.
        stays = (shaped_at is not None and key in FOLLOWS_SHAPE and not vessel
                 and scene.vessel == shaped_vessel)
        shape = f", {scene.shape}" if scene.shape else ""
        if stays:
            inits[i] = shaped_at
            state = "chilled" if key == "chill" else "set and firm"
            subject = f"finished {title}{shape}, {state} on a {scene.vessel}"
            camera = CAMERA["chill"] if key == "chill" else CAMERA["serve"]
        elif is_final:
            subject, camera = f"finished {title}{shape}, on a plate, ready to serve", CAMERA["serve"]
        elif key in ("shape", "press"):
            scene.shape = next((d for p, d in SHAPES if re.search(p, text)), scene.shape)
            food = scene.mixture or join_items(scene.contents) or title
            if key == "press":
                subject = f"{title}: {food} pressed flat into a {scene.vessel or 'pan'}"
            else:
                on = f" on a {scene.vessel}" if scene.vessel else ""
                subject = f"{title}: {food} being formed into {scene.shape or 'pieces'}{on}"
            camera = CAMERA[key]
            shaped_at, shaped_vessel = i, scene.vessel
        elif scene.mixture is None and new and key in (None, "mix", "beat", "pour", "top"):
            # Ingredients going in before anything is combined: show them raw.
            existing = [x for x in scene.contents if x not in new]
            verb = {"pour": "poured over", "top": "spread over"}.get(key, "added to")
            if existing:
                target = f"{join_items(existing)} {where}".strip()
            else:
                verb, target = "added", into
            subject = f"{join_items(new)} being {verb} {target}".strip()
            camera = CAMERA["pour" if key == "pour" else "add"]
            if key in MIXING and len(scene.contents) >= 2:
                scene.mixture = name_mixture(scene.contents, scene.heated)
        else:
            before = scene.mixture
            coated = scene.mixture and (" coated in " in scene.mixture or " with " in scene.mixture)
            if scene.mixture is None and len(scene.contents) >= 2 and key in MIXING | {"pour"}:
                scene.mixture = name_mixture(scene.contents, scene.heated)
            elif scene.mixture and not coated and (new or key in HEAT):
                # New ingredients or heat can change what the mixture is
                # (butter and sugar + flour -> batter; heated -> caramel).
                renamed = name_mixture(scene.contents, scene.heated)
                if renamed != re.sub(r"^smooth ", "", scene.mixture):
                    scene.mixture = renamed
            if scene.mixture and key in HEAT and scene.heat_steps == 1 and \
                    scene.mixture in ("caramel", "melted chocolate", "melted cheese sauce"):
                scene.mixture = f"smooth {scene.mixture}"
            solids = [x for x in new if CHUNKY.search(x)]
            others = [x for x in new if not CHUNKY.search(x)]
            if scene.mixture and solids:
                # Pieces stirred in stay visible: "cereal and nuts coated in caramel",
                # "batter with rhubarb".
                base = re.sub(r"^smooth ", "", re.split(r" coated in |^.* with ", scene.mixture)[-1]
                              if " coated in " in scene.mixture else scene.mixture.split(" with ")[0])
                chunks = [x for x in scene.contents if CHUNKY.search(x)][-3:]
                scene.mixture = (f"{join_items(chunks)} coated in {base}" if base in SAUCES
                                 else f"{base} with {join_items(chunks)}")
                subject = f"{join_items(solids)} being stirred into {base} {where}".strip()
            elif scene.mixture and others and key in MIXING | {"pour", None}:
                subject = f"{join_items(others)} being added to {before or scene.mixture} {where}".strip()
            else:
                food = scene.mixture or join_items(scene.contents) or title
                if key in HEAT and scene.heat_steps >= 2:
                    food = f"thicker, darker {re.sub(r'^smooth ', '', food)}"
                subject = f"{scene.vessel + ' of ' if scene.vessel else ''}{food}"
            camera = CAMERA.get(key or "", "")
            if removed:
                camera = "side view, saucepan just taken off the stove, steam"
            if key in DISH_ACTIONS:
                subject = f"{title}, {subject}"
        texts.append(", ".join(p for p in (subject, camera, STYLE) if p))

    prompts = []
    for i, t in enumerate(texts):
        if t is None:
            src = i - 1
            while texts[src] is None:
                src -= 1
            prompts.append(StepPrompt(texts[src], copy_of=src))
        elif i in inits:
            prompts.append(StepPrompt(t, init_from=inits[i]))
        else:
            prompts.append(StepPrompt(t))
    return prompts


def generation_order(prompts: list[StepPrompt]) -> list[int]:
    """Step indices ordered so every step comes after the step it depends on."""
    independent = [i for i, p in enumerate(prompts) if p.init_from is None and p.copy_of is None]
    derived = [i for i, p in enumerate(prompts) if p.init_from is not None]
    copies = [i for i, p in enumerate(prompts) if p.copy_of is not None]
    return independent + derived + copies


def main() -> int:
    parser = argparse.ArgumentParser(description="Print the image prompt for each recipe step.")
    parser.add_argument("title", help='Recipe title, e.g. "No-Bake Nut Cookies"')
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to the recipes CSV")
    args = parser.parse_args()
    try:
        recipe = get_recipe(args.title, args.csv)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 1
    for i, (step, p) in enumerate(zip(recipe.steps, build_prompts(recipe)), 1):
        how = (f"img2img from step {p.init_from + 1}, strength {p.strength}"
               if p.init_from is not None else
               f"same image as step {p.copy_of + 1}" if p.copy_of is not None else "text2img")
        print(f"{i}. {step}\n   -> {p.text}\n      [{how}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())

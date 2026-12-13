"""Rule-based rewriting of recipe steps into image-generation prompts.

Raw steps make poor prompts: "Stir over medium heat until mixture bubbles"
names neither the pan nor what is in it, so a model falls back on the recipe
title and draws the finished dish. These rules keep a running scene state
through the recipe:

- vessel:   the last container mentioned ("saucepan"), carried to later steps
- contents: ingredients added so far, matched against the recipe's NER names
- action:   the step's main verb, mapped to a visual description

and build each prompt as "<vessel> with <contents>, <action>, <style>". The
recipe title is only used where the dish should be recognisable (shaping,
baking, chilling, serving, the last step), so mixing steps do not turn into
pictures of the finished dish.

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
# Each entry: (key, verb pattern, visual phrase, show the dish title?).
ACTIONS = [
    ("serve", r"^(?:serve|makes|yields?)", None, True),  # only at the start of a step
    ("bake", r"bake[sd]?|baking|roast", "baking in the oven", True),
    ("chill", r"chill|refrigerat\w*|freez\w*", "chilling in the refrigerator", True),
    ("press", r"press", "pressed flat into the pan", True),
    ("shape", r"drop|shape|roll|form", "being shaped by hand", True),
    ("cut", r"cut|slice|dice|chop|debone", "being cut with a knife", False),
    ("boil", r"boil\w*|bubbl\w*|simmer\w*", "bubbling on the stove", False),
    ("melt", r"melt\w*", "melting over low heat", False),
    ("cook", r"cook\w*|fry|fried|brown|saut\w*|heat", "cooking on the stove", False),
    ("microwave", r"microwave", "heating in the microwave", False),
    ("pour", r"pour\w*", "being poured", False),
    ("top", r"spread|layer|top|sprinkle|dot", "with toppings spread on top", False),
    ("beat", r"beat|whisk|cream", "being whisked", False),
    ("mix", r"mix\w*|stir\w*|combin\w*|blend|fold|add", "being stirred with a wooden spoon", False),
    ("drain", r"drain\w*", "draining in a colander", False),
    ("wash", r"wash\w*|rinse", "being washed under running water", False),
    ("cool", r"cool|stand|set|firm", "cooling on the counter", True),
]

# Ingredients that do not show up in a picture; left out of the contents.
INVISIBLE = {
    "salt", "pepper", "soda", "baking soda", "baking powder", "vanilla",
    "cream of tartar", "water", "oil", "cinnamon", "nutmeg", "garlic powder",
    "onion powder", "paprika", "seasoning", "salt and pepper", "spices",
}

# Phrases like "all ingredients" or "first four ingredients" refer to NER items.
NUMBER_WORDS = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


@dataclass
class Scene:
    vessel: str | None = None
    contents: list[str] = field(default_factory=list)

    def add(self, items: list[str]) -> None:
        for item in items:
            if item in self.contents:
                self.contents.remove(item)  # move to the end: most recent
            self.contents.append(item)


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


def find_action(text: str) -> tuple[str, str, bool] | None:
    for key, pattern, phrase, show_title in ACTIONS:
        if re.search(rf"\b(?:{pattern})\b", text):
            return key, phrase, show_title
    return None


def find_ingredients(text: str, ner: list[str]) -> list[str]:
    """Return the recipe's NER ingredients mentioned in the step, in recipe order."""
    if re.search(r"\ball (?:the |of the )?ingredients\b", text):
        return list(dict.fromkeys(ner))
    m = re.search(r"\bfirst (\w+) ingredients\b", text)
    if m:
        n = NUMBER_WORDS.get(m.group(1)) or (int(m.group(1)) if m.group(1).isdigit() else 0)
        return list(dict.fromkeys(ner[:n]))
    found = []
    for item in dict.fromkeys(ner):
        # Match the full name, or its head noun for multi-word names
        # ("evaporated milk" in the text matches NER "milk"; NER "brown sugar"
        # matches "sugar"). Singular and plural forms both count.
        head = item.split()[-1]
        candidates = {item, head, head.rstrip("s"), head + "s"}
        if any(re.search(rf"\b{re.escape(c)}\b", text) for c in candidates if len(c) > 2):
            found.append(item)
    return found


def strip_ingredients(text: str, ner: list[str]) -> str:
    """Remove ingredient names so their words are not read as verbs
    ("brown sugar" is not the action "brown")."""
    for item in sorted(set(ner), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(item)}\b", " ", text)
    return text


def clean(text: str) -> str:
    return text.lower().strip()


def clean_title(title: str) -> str:
    """Drop parenthetical notes: "Reeses Cups(Candy)" -> "Reeses Cups"."""
    return re.sub(r"\s*\(.*?\)", "", title).strip()


def build_prompts(recipe: Recipe) -> list[str]:
    """Return one image prompt per recipe step."""
    scene = Scene()
    prompts: list[str] = []
    last = len(recipe.steps) - 1
    title = clean_title(recipe.title)
    for i, step in enumerate(recipe.steps):
        text = clean(step)
        vessel = find_vessel(text)
        ingredients = find_ingredients(text, recipe.ner)
        action = find_action(strip_ingredients(text, recipe.ner))
        if vessel:
            scene.vessel = vessel
        elif scene.vessel is None and action and action[0] in ("mix", "beat"):
            scene.vessel = "mixing bowl"
        scene.add([x for x in ingredients if x not in INVISIBLE])

        if not (vessel or ingredients or action) and i != last and prompts:
            # Nothing visual in this step ("Meat will be added later."):
            # show the same scene as the previous step.
            prompts.append(prompts[-1])
            continue

        key, phrase, show_title = action or (None, None, False)
        contents = ", ".join(scene.contents[-MAX_CONTENTS:])
        if key == "serve" or (i == last and key in (None, "cool", "chill", "top")):
            subject = f"finished {title} on a plate"
            phrase = "ready to serve"
        else:
            if key == "shape":
                # By now the ingredients are one mixture; listing them would
                # make the model draw the raw ingredients.
                subject = f"{title} on a {scene.vessel}" if scene.vessel else title
            elif scene.vessel and contents:
                subject = f"{scene.vessel} with {contents}"
            else:
                subject = scene.vessel or contents or title
            if (show_title or i == last) and not subject.startswith(title):
                subject = f"{title}, {subject}"
        parts = [subject, phrase, STYLE]
        prompts.append(", ".join(p for p in parts if p))
    return prompts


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
    for i, (step, prompt) in enumerate(zip(recipe.steps, build_prompts(recipe)), 1):
        print(f"{i}. {step}\n   -> {prompt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

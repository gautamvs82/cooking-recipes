"""Look up cooking recipes and their steps from the RecipeNLG CSV in data/."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CSV = Path(__file__).parent / "data" / "RecipeNLG_dataset_100.csv"


@dataclass
class Recipe:
    id: int
    title: str
    ingredients: list[str]
    steps: list[str]
    ner: list[str]  # plain ingredient names, e.g. "brown sugar"


def get_recipe(title: str, csv_path: Path | str = DEFAULT_CSV) -> Recipe:
    """Return the recipe with the given title.

    The title match is case-insensitive and ignores surrounding whitespace.
    Raises KeyError if no recipe with that title exists.
    """
    wanted = title.strip().casefold()
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["title"].strip().casefold() == wanted:
                # The list-valued columns hold JSON-encoded lists of strings;
                # the unnamed first column is the row index.
                return Recipe(
                    id=int(row[""]),
                    title=row["title"].strip(),
                    ingredients=json.loads(row["ingredients"]),
                    steps=json.loads(row["directions"]),
                    ner=json.loads(row["NER"]),
                )
    raise KeyError(f"Recipe not found: {title!r}")


def get_recipe_steps(title: str, csv_path: Path | str = DEFAULT_CSV) -> list[str]:
    """Return the ordered steps (directions) of the recipe with the given title."""
    return get_recipe(title, csv_path).steps


def main() -> int:
    parser = argparse.ArgumentParser(description="Print the steps of a recipe.")
    parser.add_argument("title", help='Recipe title, e.g. "No-Bake Nut Cookies"')
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to the recipes CSV")
    args = parser.parse_args()

    try:
        steps = get_recipe_steps(args.title, args.csv)
    except KeyError as e:
        print(e.args[0], file=sys.stderr)
        return 1

    for i, step in enumerate(steps, 1):
        print(f"{i}. {step}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

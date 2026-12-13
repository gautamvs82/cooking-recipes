"""Build a static site for browsing recipes step by step with their images.

Writes site/index.html (all recipes, searchable) and site/recipe-<id>.html
(ingredients, then each step next to its image). Step images are read from
images/<recipe_id>/<step_no>.png (see generate_images.py); steps without an
image get a placeholder. Pages reference the images by relative path, so the
site works straight from disk or behind any static file server.
"""

import argparse
import csv
import json
import os
from html import escape
from pathlib import Path

from recipes import DEFAULT_CSV, Recipe

ROOT = Path(__file__).parent
DEFAULT_IMAGES = ROOT / "images"
DEFAULT_SITE = ROOT / "site"

CSS = """
:root {
  --bg: #faf7f2; --surface: #ffffff; --text: #2b2622; --muted: #6f665e;
  --border: #e7dfd4; --accent: #b4532a; --accent-soft: #f6e4d8;
  --placeholder: #efe9e1;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #1c1a18; --surface: #262320; --text: #ece6df; --muted: #a59b90;
    --border: #3a3530; --accent: #e08a5c; --accent-soft: #3a2a20;
    --placeholder: #2f2b27;
  }
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font: 16px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
.wrap { max-width: 960px; margin: 0 auto; padding: 24px 16px 64px; }
header.top { display: flex; align-items: baseline; justify-content: space-between;
  gap: 16px; flex-wrap: wrap; margin-bottom: 24px; }
h1 { font-size: 1.9rem; margin: 0; line-height: 1.2; }
.muted { color: var(--muted); }
input[type=search] {
  width: 100%; padding: 12px 14px; font-size: 1rem; color: var(--text);
  background: var(--surface); border: 1px solid var(--border); border-radius: 10px;
  margin-bottom: 20px;
}
input[type=search]:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
.toggle { display: inline-flex; gap: 6px; align-items: center; margin: -8px 0 20px;
  color: var(--muted); font-size: .9rem; }

/* Index grid */
.grid { display: grid; gap: 16px; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); }
.card { display: flex; flex-direction: column; background: var(--surface);
  border: 1px solid var(--border); border-radius: 12px; overflow: hidden; color: inherit; }
.card:hover { text-decoration: none; border-color: var(--accent); }
.card .thumb { aspect-ratio: 1; background: var(--placeholder); display: grid;
  place-items: center; color: var(--muted); font-size: .85rem; }
.card .thumb img { width: 100%; height: 100%; object-fit: cover; display: block; }
.card .body { padding: 10px 12px 12px; }
.card .title { font-weight: 600; line-height: 1.3; }
.card .meta { font-size: .85rem; color: var(--muted); margin-top: 2px; }

/* Recipe page */
nav.crumbs { font-size: .9rem; margin-bottom: 12px; }
.ingredients { background: var(--surface); border: 1px solid var(--border);
  border-radius: 12px; padding: 16px 20px; margin: 20px 0 32px; }
.ingredients h2, .steps h2 { font-size: 1.15rem; margin: 0 0 8px; }
.ingredients ul { margin: 0; padding-left: 20px; columns: 2 260px; column-gap: 32px; }
.ingredients li { break-inside: avoid; }
.steps ol { list-style: none; margin: 0; padding: 0; display: grid; gap: 20px; }
.step { display: grid; grid-template-columns: minmax(0, 320px) 1fr; gap: 20px;
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 14px; align-items: start; }
.step figure { margin: 0; aspect-ratio: 1; border-radius: 8px; overflow: hidden;
  background: var(--placeholder); display: grid; place-items: center;
  color: var(--muted); font-size: .85rem; text-align: center; padding: 0; }
.step figure img { width: 100%; height: 100%; object-fit: cover; display: block; cursor: zoom-in; }
.step .num { display: inline-grid; place-items: center; width: 32px; height: 32px;
  border-radius: 50%; background: var(--accent-soft); color: var(--accent);
  font-weight: 700; margin-bottom: 8px; }
.step p { margin: 0; font-size: 1.05rem; }
.pager { display: flex; justify-content: space-between; gap: 16px; margin-top: 36px;
  font-size: .95rem; }
.pager a { max-width: 45%; }
@media (max-width: 640px) {
  .step { grid-template-columns: 1fr; }
  h1 { font-size: 1.5rem; }
}

/* Full-size image viewer */
dialog { border: none; padding: 0; background: transparent; max-width: 95vw; }
dialog::backdrop { background: rgba(0,0,0,.8); }
dialog img { max-width: 95vw; max-height: 90vh; display: block; border-radius: 8px; }
"""

VIEWER_JS = """
const dlg = document.getElementById('viewer');
document.querySelectorAll('.step figure img').forEach(img => {
  img.addEventListener('click', () => { dlg.querySelector('img').src = img.src;
    dlg.querySelector('img').alt = img.alt; dlg.showModal(); });
});
dlg.addEventListener('click', () => dlg.close());
document.addEventListener('keydown', e => {
  if (dlg.open || e.target.tagName === 'INPUT') return;
  if (e.key === 'ArrowLeft' && PREV) location.href = PREV;
  if (e.key === 'ArrowRight' && NEXT) location.href = NEXT;
});
"""

SEARCH_JS = """
const q = document.getElementById('q'), only = document.getElementById('only');
const cards = [...document.querySelectorAll('.card')], count = document.getElementById('count');
function filter() {
  const terms = q.value.toLowerCase().split(/\\s+/).filter(Boolean);
  let shown = 0;
  for (const c of cards) {
    const ok = terms.every(t => c.dataset.search.includes(t)) &&
               (!only.checked || c.dataset.images === '1');
    c.hidden = !ok; if (ok) shown++;
  }
  count.textContent = shown + ' of ' + cards.length + ' recipes';
}
q.addEventListener('input', filter); only.addEventListener('change', filter); filter();
"""


def load_recipes(csv_path: Path | str) -> list[Recipe]:
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [
            Recipe(
                id=int(row[""]),
                title=row["title"].strip(),
                ingredients=json.loads(row["ingredients"]),
                steps=json.loads(row["directions"]),
                ner=json.loads(row["NER"]),
            )
            for row in csv.DictReader(f)
        ]


def page(title: str, body: str, script: str = "") -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
<div class="wrap">
{body}
</div>
{f"<script>{script}</script>" if script else ""}
</body>
</html>
"""


def step_images(recipe: Recipe, images_dir: Path, site_dir: Path) -> list[str | None]:
    """Relative URL (from the site dir) of each step's image, or None if missing."""
    urls = []
    for i in range(1, len(recipe.steps) + 1):
        path = images_dir / str(recipe.id) / f"{i}.png"
        urls.append(Path(os.path.relpath(path, site_dir)).as_posix() if path.exists() else None)
    return urls


def recipe_page(recipe: Recipe, images: list[str | None],
                prev: Recipe | None, nxt: Recipe | None) -> str:
    ingredients = "\n".join(f"<li>{escape(x)}</li>" for x in recipe.ingredients)
    steps = []
    for i, (text, url) in enumerate(zip(recipe.steps, images), 1):
        figure = (
            f'<img src="{escape(url)}" alt="Step {i}: {escape(text)}" loading="lazy">'
            if url else "No image yet"
        )
        steps.append(
            f'<li class="step"><figure>{figure}</figure>'
            f'<div><span class="num">{i}</span><p>{escape(text)}</p></div></li>'
        )
    have = sum(u is not None for u in images)
    prev_url = f"recipe-{prev.id}.html" if prev else ""
    next_url = f"recipe-{nxt.id}.html" if nxt else ""
    pager = (
        '<nav class="pager">'
        + (f'<a href="{prev_url}">← {escape(prev.title)}</a>' if prev else "<span></span>")
        + (f'<a href="{next_url}">{escape(nxt.title)} →</a>' if nxt else "<span></span>")
        + "</nav>"
    )
    body = f"""
<nav class="crumbs"><a href="index.html">← All recipes</a></nav>
<h1>{escape(recipe.title)}</h1>
<div class="muted">{len(recipe.steps)} steps · {have} with images</div>
<section class="ingredients"><h2>Ingredients</h2><ul>{ingredients}</ul></section>
<section class="steps"><h2>Steps</h2><ol>{"".join(steps)}</ol></section>
{pager}
<dialog id="viewer"><img alt=""></dialog>
"""
    script = f"const PREV = {json.dumps(prev_url)}, NEXT = {json.dumps(next_url)};\n{VIEWER_JS}"
    return page(recipe.title, body, script)


def index_page(recipes: list[Recipe], images: dict[int, list[str | None]]) -> str:
    cards = []
    for r in recipes:
        urls = images[r.id]
        # Thumbnail: the last step that has an image (usually the finished dish).
        thumb = next((u for u in reversed(urls) if u), None)
        thumb_html = f'<img src="{escape(thumb)}" alt="" loading="lazy">' if thumb else "No images yet"
        have = sum(u is not None for u in urls)
        search = " ".join([r.title, *r.ner]).lower()
        cards.append(
            f'<a class="card" href="recipe-{r.id}.html" data-search="{escape(search)}" '
            f'data-images="{1 if have else 0}">'
            f'<div class="thumb">{thumb_html}</div>'
            f'<div class="body"><div class="title">{escape(r.title)}</div>'
            f'<div class="meta">{len(r.steps)} steps · {have} images</div></div></a>'
        )
    body = f"""
<header class="top"><h1>Cooking Recipes</h1><span class="muted" id="count"></span></header>
<input type="search" id="q" placeholder="Search by title or ingredient…" aria-label="Search recipes">
<label class="toggle"><input type="checkbox" id="only"> Only recipes with images</label>
<div class="grid">{"".join(cards)}</div>
"""
    return page("Cooking Recipes", body, SEARCH_JS)


def build_site(csv_path: Path | str = DEFAULT_CSV, images_dir: Path = DEFAULT_IMAGES,
               site_dir: Path = DEFAULT_SITE) -> int:
    """Write the site and return the number of pages written."""
    site_dir.mkdir(parents=True, exist_ok=True)
    recipes = load_recipes(csv_path)
    images = {r.id: step_images(r, images_dir.resolve(), site_dir.resolve()) for r in recipes}
    for i, r in enumerate(recipes):
        prev = recipes[i - 1] if i > 0 else None
        nxt = recipes[i + 1] if i + 1 < len(recipes) else None
        (site_dir / f"recipe-{r.id}.html").write_text(
            recipe_page(r, images[r.id], prev, nxt), encoding="utf-8")
    (site_dir / "index.html").write_text(index_page(recipes, images), encoding="utf-8")
    return len(recipes) + 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the static recipe browsing site.")
    parser.add_argument("--csv", default=DEFAULT_CSV, help="Path to the recipes CSV")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES, help="Step images directory")
    parser.add_argument("--out", type=Path, default=DEFAULT_SITE, help="Output directory")
    args = parser.parse_args()
    n = build_site(args.csv, args.images, args.out)
    print(f"Wrote {n} pages to {args.out}/ — open {args.out / 'index.html'}")


if __name__ == "__main__":
    main()

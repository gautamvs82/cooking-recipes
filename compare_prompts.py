"""Side-by-side comparison of rule-based and LLM-assisted step images.

Writes site/compare.html: for each chosen recipe and step, the step text, then
the rule-based prompt and image next to one column per LLM. Rule-based images
come from images/; each LLM column is given as MODEL=DIR, e.g.

    compare_prompts.py --llm llama3.2:3b=images-llm --llm llama3.1:8b=images-llm-8b

(generate them with generate_images.py --prompts llm --llm MODEL --out DIR).
LLM prompts are read from the prompts/ cache.
"""

import argparse
import os
from html import escape
from pathlib import Path

from build_site import CSS, DEFAULT_SITE, ROOT, load_recipes, page
from llm_prompts import DEFAULT_LLM, build_llm_prompts
from prompts import STYLE, StepPrompt, build_prompts
from recipes import DEFAULT_CSV

EXTRA_CSS = """
.cmp { display: grid; grid-template-columns: repeat(var(--cols), 1fr); gap: 14px; }
.cmp h3 { font-size: .8rem; text-transform: uppercase; letter-spacing: .06em;
  color: var(--muted); margin: 0 0 6px; }
.cmp figure { margin: 0; aspect-ratio: 1; border-radius: 8px; overflow: hidden;
  background: var(--placeholder); display: grid; place-items: center; color: var(--muted); }
.cmp figure img { width: 100%; height: 100%; object-fit: cover; display: block; }
.cmp .prompt { font-size: .85rem; color: var(--muted); margin-top: 6px; }
.cmp .how { font-size: .75rem; color: var(--accent); }
.row { background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 14px; margin-bottom: 16px; }
.row > p { margin: 0 0 10px; font-weight: 600; }
h2.recipe { margin: 36px 0 12px; }
@media (max-width: 640px) { .cmp { grid-template-columns: 1fr; } }
"""


def describe(p: StepPrompt) -> str:
    if p.copy_of is not None:
        return f"same image as step {p.copy_of + 1}"
    if p.init_from is not None:
        return f"img2img from step {p.init_from + 1}"
    return "text-to-image"


def cell(label: str, p: StepPrompt, image: Path, site_dir: Path) -> str:
    img = (f'<img src="{escape(Path(os.path.relpath(image, site_dir)).as_posix())}" alt="">'
           if image.exists() else "No image")
    text = p.text.replace(f", {STYLE}", "")
    return (f'<div><h3>{label}</h3><figure>{img}</figure>'
            f'<div class="prompt">{escape(text)}</div><div class="how">{describe(p)}</div></div>')


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the rules-vs-LLM comparison page.")
    parser.add_argument("ids", nargs="*", type=int, default=[0, 1, 2, 3], help="Recipe ids")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--llm", action="append", metavar="MODEL=DIR",
                        help=f"LLM column (repeatable; default {DEFAULT_LLM}=images-llm)")
    parser.add_argument("--out", type=Path, default=DEFAULT_SITE)
    args = parser.parse_args()

    columns = [c.split("=", 1) for c in (args.llm or [f"{DEFAULT_LLM}=images-llm"])]
    site = args.out.resolve()
    site.mkdir(parents=True, exist_ok=True)
    recipes = {r.id: r for r in load_recipes(args.csv)}
    sections = []
    for rid in args.ids:
        r = recipes[rid]
        rules = build_prompts(r)
        llms = [(model, folder, build_llm_prompts(r, model, verbose=False))
                for model, folder in columns]
        rows = []
        for i, step in enumerate(r.steps):
            rows.append(
                f'<div class="row"><p>{i + 1}. {escape(step)}</p>'
                f'<div class="cmp" style="--cols: {1 + len(llms)}">'
                + cell("Rule-based", rules[i], ROOT / "images" / str(rid) / f"{i + 1}.png", site)
                + "".join(cell(f"LLM ({escape(model)})", prompts[i],
                               ROOT / folder / str(rid) / f"{i + 1}.png", site)
                          for model, folder, prompts in llms)
                + "</div></div>"
            )
        sections.append(f'<h2 class="recipe"><a href="recipe-{rid}.html">{escape(r.title)}</a></h2>'
                        + "".join(rows))
    body = ('<nav class="crumbs"><a href="index.html">← All recipes</a></nav>'
            "<h1>Rule-based vs LLM prompts</h1>"
            '<div class="muted">Same seeds and settings; only the prompt source differs.</div>'
            + "".join(sections))
    html = page("Prompt Comparison", body).replace(f"<style>{CSS}</style>",
                                                   f"<style>{CSS}{EXTRA_CSS}</style>")
    (site / "compare.html").write_text(html, encoding="utf-8")
    print(f"Wrote {site / 'compare.html'}")


if __name__ == "__main__":
    main()

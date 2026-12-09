# Fonts & mixed-language text — reference for humans and future agents

> **Why this file exists.** The owner picked his fonts once (2026-10) and
> does not want to re-litigate the choice every session. If you are an AI
> agent working in this repo: read this, keep the defaults below unless
> the owner says otherwise, and **verify anything typography-related by
> actually rendering a PNG** (`!manimgx render file.py Scene -s -ql`) —
> font names fail *silently* (see the trap in §5). Typst and ManimGX move
> fast; if something here disagrees with reality, trust a fresh render
> and the upstream docs, then update this file.

## 1. The owner's standing choices (defaults — keep these)

| Role | Default | Notes |
|---|---|---|
| Bengali text | **Noto Serif Bengali** | his favourite |
| English text | **CMU Serif** (≈ New Computer Modern) | the LaTeX/3b1b look he loves |
| Equations | **New Computer Modern Math** | GX/Typst default — *main*, deliberately |
| Code | **JetBrains Mono** | |

The rest of the kit (§3) is there **"at hand"** — instantly usable
alternates, *not* obligations. Downloading new fonts from outside when a
job needs them is explicitly fine.

## 2. How each engine does text (the 30-second map)

| | ManimGX | ManimGL | ManimCE |
|---|---|---|---|
| Text engine | **Typst** (bundled fonts → identical everywhere) | Pango (**system** fonts) | Pango (system fonts) |
| Default Text font | New Computer Modern | system default (DejaVu-ish on Colab) | DejaVu Sans |
| Inline markup | `Typst()` — full Typst markup | `MarkupText` (Pango XML; GL's `Text` *is* a `MarkupText` subclass) | `MarkupText` |
| Equations | `Tex`/`MathTex` via **bundled** Typst+mitex → **no LaTeX install ever** | real LaTeX → `mc.install_latex()` | real LaTeX |
| Bengali out of the box | ✅ (bundled Noto fallbacks, correct shaping) | ❌ needs fonts | ❌ needs fonts |

## 3. The kit — `install_fonts()`

```python
import gx_magic; gx_magic.install_fonts()     # GX side (this repo)
import manimgl_colab as mc; mc.install_fonts()  # GL side (same kit)
```

≈11 MB once, every file SHA-256-pinned (google/fonts commit
`1179807…`, Noto Bengali v3.000, cm-unicode 0.7.0, Fira Math v0.3.4,
CTAN tex-gyre-math — CTAN URLs are unversioned, the SHA pin is the
guarantee). Installs to `/usr/share/fonts/truetype/manim-kit` (root,
e.g. Colab) or `~/.local/share/fonts/manim-kit`, registers with
Fontconfig; after that every family resolves **by name** in both
engines.

Families — English: CMU Serif · STIX Two Text · Crimson Pro · Inter ·
JetBrains Mono; Bengali: Noto Serif Bengali · Noto Sans Bengali · Hind
Siliguri · Tiro Bangla · Baloo Da 2 · Atma · Galada; Math: STIX Two
Math · TeX Gyre Pagella Math · TeX Gyre Termes Math · Fira Math · Noto
Sans Math (NCM Math is built into GX).

Specimen sheets: [Bengali](font-kit-bengali.png) ·
[English](font-kit-english.png) — equation fonts were compared the same
way before choosing NCM Math.

## 4. The profile — pick once, reuse everywhere

```python
from gx_fonts import set_profile, get_profile, T, M, Ty

set_profile(bangla="Noto Serif Bengali", english="CMU Serif",
            math="", mono="JetBrains Mono")   # "" = engine default (NCM Math)
```

Saved to `<kit>/profile.json`; reloaded automatically. Helpers:

| Helper | What it is | Font logic |
|---|---|---|
| `T("…")` | `Text` | Bengali text → `bangla` font, else `english`; one family per Text, other chars use GX's built-in fallbacks |
| `M(r"\frac{a}{b}")` | `MathTex` (LaTeX via mitex) | profile `math` font via `typst_preamble` (verified: `MathTex` forwards it) |
| `Ty("…")` | `Typst` | full profile preamble below; extra `typst_preamble=` is appended after it |

The preamble `Ty()` injects (all rules verified by render in this repo):

```typst
#set text(font: ("CMU Serif", "Noto Serif Bengali"))
#show math.equation: set text(font: "…")   // only if profile.math set
#show raw: set text(font: "JetBrains Mono")
```

## 5. Mixed-line recipes (Bengali + English + equation + color)

**The one-line showcase, verified:**

```python
Ty('ধরি #text(fill: yellow)[ভর] $m$ এবং শক্তি $E = m c^2$ — then _energy_ grows as `compute(E)` runs')
```

renders Bengali in Noto Serif Bengali, English in CMU Serif, the math in
the math font, the code in JetBrains Mono, the colored word yellow.

Techniques, in order of preference:

1. **Font array (use this first).** `#set text(font: ("Latin font",
   "Bengali font")))` — Typst walks the list per character. Robust; no
   priority fights. (Same approach the CJK communities settled on.)
2. **Math font:** `#show math.equation: set text(font: "TeX Gyre
   Pagella Math")` — **OpenType *Math* fonts only** (a text font won't
   work; "STIX Two Text" ≠ "STIX Two Math"). To mix math fonts inside
   one document, scope rules in content blocks `#[ … ]` (changing the
   rule twice at top level was historically buggy in Typst).
3. **Colors:** inline `#text(fill: red)[শব্দ]`; in `Text` use
   `t2c={"শব্দ": RED}`; in `MathTex` color parts by index
   (`formula[2].set_color(GREEN)`).
4. **Script-specific tweaks** (e.g. Bengali slightly larger):
   `#show regex("\p{sc=Beng}+"): set text(size: 1.05em)`. ⚠️ Known
   gotcha: `show regex` rules have *very* high priority and can override
   heading/strong/emph styling — that's exactly why the font-array
   method is preferred for the base setup.
5. **`covers:`** (Typst ≥0.13): `(name: "Font", covers:
   "latin-in-cjk")` gives per-font coverage control. Check GX's Typst
   version before relying on it — render a probe first.

**The silent-fallback trap (bites every new agent):** a `font=` family
that is not in `font_paths`, not bundled, and not in the system fonts
does **not** raise an error — GX quietly substitutes (Latin → New
Computer Modern, Bengali → bundled Noto fallback). Two renders that
"both work" can be in different fonts. Verify with `fc-list | grep -i
<family>` and a `-s` PNG.

## 6. ManimGL side

```python
mc.install_fonts()               # same kit, registered for Pango
mc.use_font("CMU Serif")         # engine-wide default Text font
                                 # (edits default_config.yml, backed up;
                                 #  use_font(None) restores)
Text("আমার সোনার বাংলা", font="Noto Serif Bengali")
MarkupText('<span foreground="red">লাল</span> <b>bold</b> <i>italic</i>')
```

GL equations compile with real LaTeX (`mc.install_latex()`); changing
the *math* font there means changing LaTeX packages — out of scope, use
GX when math-font choice matters.

## 7. Adding a font to the kit (recipe for agents)

1. Find a **version-pinned** URL (a git commit raw URL, a tagged
   release asset — not a moving `main`).
2. Download, `sha256sum` it, add `(url, sha, filename)` to `_SINGLES`
   (or `_MATH_SINGLES`) in `colab/gx_fonts.py` **and** in manimgl-colab's
   `src/manimgl_colab/fontkit.py` — the two lists are kept identical.
3. Add the family name to `FAMILIES`, re-run `install_fonts()` (it only
   fetches what's missing), `fc-list | grep` it, render a `-s` probe.
4. OFL/libre licenses only; `LICENSES.txt` is written next to the TTFs.

And a final word to the next agent, from the owner's instructions: these
defaults exist to save his time, **not** to limit you — if the task
suggests a better approach or a new font, propose it, download it, use
it. Just don't make him choose fonts from scratch again.

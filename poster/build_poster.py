"""Builds poster/poster.pdf (36 x 24 in, landscape) from the full-set outputs.

Every number on the poster is computed here from outputs/full/, so the poster always matches the
latest run. Charts are drawn as SVG and laid out in HTML, which Chrome prints to PDF.

    python poster/build_poster.py            # needs outputs/full/ (02b, 03, 05) and Chrome or Edge
"""
from __future__ import annotations

import html
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import pipeline as pl  # noqa: E402
import tile_poster  # noqa: E402  (same folder: the letter-size version of the poster)

RUN = ROOT / "outputs" / "full"
OUT = ROOT / "poster"
IMG = OUT / "img"
EXAMPLE = "oven_7"      # illustration only: both placements stand on the floor (scale rule, chair reference)

MODELS = ["frcnn", "yolo26m"]
LABEL = {"frcnn": "Faster R-CNN", "yolo26m": "YOLO26m"}
COLOR = {"frcnn": "#257de0", "yolo26m": "#f47230"}      # reference palette slots 1-2, validated in 05_analysis
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
ORDER = ["original", "congruent_hard", "congruent_blended", "incongruent_hard", "incongruent_blended"]
PAGE_W_MM, PAGE_H_MM = 914.4, 609.6      # 36 x 24 in, landscape
GAP_MM, PAD_MM = 17, 22
COL_MM = round((PAGE_W_MM - 2 * PAD_MM - 3 * GAP_MM) / 4, 1)   # four columns, see CSS below
HEAD, HEAD_DARK = "#4a86c5", "#2f5f94"   # header blue; darker shade for subheadings and tags
MM = 1 / 25.4


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load():
    man = pd.read_csv(RUN / "manifest.csv")
    pred = pd.read_csv(RUN / "predictions.csv")
    P = pred.merge(man, on="image_id")
    P["version"] = np.where(P.paste_condition == "none", "original", P.scene_condition + "_" + P.paste_condition)
    orig = P[P.version == "original"].pivot(index="object_id", columns="model", values="outcome")
    keep = sorted(orig.index[(orig[MODELS] == "correct").all(axis=1)])
    K = P[P.object_id.isin(keep)]
    res = pd.read_csv(RUN / "results_h1_h3.csv")
    placements = pd.read_csv(RUN / "placements.csv")
    objects = pd.read_csv(RUN / "objects.csv")
    return P, K, keep, res, placements, objects, man


def numbers(P, K, keep, res, placements, objects):
    N = {"objects": len(objects), "kept": len(keep), "images": len(P) // 2}
    by = K.groupby(["model", "version"])
    N["correct"] = by.outcome.apply(lambda s: (s == "correct").mean()).unstack()
    N["missed"] = by.outcome.apply(lambda s: (s == "missed").sum()).unstack()
    N["median"] = by.target_score.median().unstack()
    N["mean_lo"] = by.target_logodds.mean().unstack()
    r = res.set_index(["model", "measure"])
    for m in MODELS:
        for h in ["H1 scene", "H2 paste", "H3 interaction", "paste cost"]:
            row = r.loc[(LABEL[m], h)]
            N[(m, h)] = (row.estimate, row.ci_low, row.ci_high, int(row.objects_negative), int(row.objects))
    N["fallback"] = placements.groupby("scene_condition").method.apply(lambda s: (s == "source position").sum()).to_dict()
    N["placements"] = len(placements)
    both = placements.groupby("object_id").method.apply(lambda s: (s == "scale rule").all())
    sub = [o for o in keep if both.get(o, False)]
    w = K[(K.model == "yolo26m") & K.object_id.isin(sub)].pivot(index="object_id", columns="version", values="target_logodds")
    h1 = ((w.incongruent_hard + w.incongruent_blended) / 2 - (w.congruent_hard + w.congruent_blended) / 2).to_numpy()
    idx = np.random.default_rng(670).integers(0, len(h1), size=(10_000, len(h1)))
    N["yolo_h1_scale_only"] = (h1.mean(), *np.percentile(h1[idx].mean(axis=1), [2.5, 97.5]), len(sub))
    N["frcnn_min_median"] = N["median"].loc["frcnn"].min()
    return N


def fmt(est, lo, hi, *_):
    return f"{est:+.2f} [{lo:.2f}, {hi:.2f}]".replace("-", "−")


def signed(x):
    return f"{x:+.2f}".replace("-", "−")


# ---------------------------------------------------------------------------
# Charts (SVG, drawn at the size they appear on the poster)
# ---------------------------------------------------------------------------
def chart_style():
    plt.rcParams.update({
        "font.family": "Segoe UI", "svg.fonttype": "none",
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
        "font.size": 17, "axes.labelsize": 17, "xtick.labelsize": 16, "ytick.labelsize": 16,
    })


def chart_intervals(N, path):
    measures = ["H1 scene", "H2 paste", "H3 interaction", "paste cost"]
    labels = {"H1 scene": "H1 scene: incongruent − congruent", "H2 paste": "H2 edge: hard − blended",
              "H3 interaction": "H3 interaction: scene drop, hard − blended",
              "paste cost": "Paste cost: congruent blended − original"}
    fig, ax = plt.subplots(figsize=(COL_MM * MM, 138 * MM), layout="constrained")
    for i, h in enumerate(measures):
        ax.text(0.0, i - 0.44, labels[h], transform=ax.get_yaxis_transform(), fontsize=16, fontweight="bold",
                color=INK, va="center", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        for j, m in enumerate(MODELS):
            est, lo, hi = N[(m, h)][:3]
            y = i - 0.06 + j * 0.3
            ax.hlines(y, lo, hi, color=COLOR[m], lw=3.4, capstyle="round")
            ax.plot(est, y, "o", ms=12, color=COLOR[m], mec="white", mew=2.5, zorder=3,
                    label=LABEL[m] if i == 0 else None)
            ax.annotate(signed(est), (hi, y), xytext=(9, 0), textcoords="offset points", va="center",
                        fontsize=15, color=INK, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.axvline(0, color=INK2, lw=1.4)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(measures) - 0.55, -0.68)
    ax.set_xlim(-2.4, 2.45)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Mean difference per object, log-odds (95% interval)", fontsize=16)
    fig.legend(frameon=False, loc="outside upper right", ncol=2, fontsize=16, handletextpad=0.3, columnspacing=1.4)
    fig.savefig(path)
    plt.close(fig)


def chart_interaction(N, path):
    from matplotlib.lines import Line2D
    ticks_p = np.array([0.5, 0.9, 0.99, 0.999])
    ticks = pl.logodds(ticks_p)
    fig, axes = plt.subplots(1, 2, figsize=(COL_MM * MM, 110 * MM), sharey=True, layout="constrained")
    for ax, m in zip(axes, MODELS):
        mlo = N["mean_lo"].loc[m]
        ax.axhline(mlo["original"], color=INK2, lw=1.8, ls=(0, (1, 2.5)))
        for paste, ls in [("hard", "-"), ("blended", (0, (4, 2.5)))]:
            yv = [mlo[f"congruent_{paste}"], mlo[f"incongruent_{paste}"]]
            ax.plot([0, 1], yv, color=COLOR[m], lw=3.4, ls=ls, marker="o", ms=10, mec="white", mew=2, zorder=3)
            if m == "yolo26m":
                ax.annotate(paste, (1, yv[1]), xytext=(10, 14 if paste == "hard" else 0), textcoords="offset points",
                            va="center", fontsize=15, color=INK, zorder=4,
                            bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.set_xticks([0, 1], ["Congruent", "Incongruent"])
        ax.set_xlim(-0.25, 1.5)
        ax.set_title(LABEL[m], loc="left", fontsize=17, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_yticks(ticks, [f"{p:g}" for p in ticks_p])
    axes[0].set_ylim(-0.3, 7.2)
    axes[0].set_ylabel("Mean target score\n(log-odds scale)")
    handles = [Line2D([], [], color=INK, lw=3, ls="-", label="hard paste"),
               Line2D([], [], color=INK, lw=3, ls=(0, (4, 2.5)), label="blended paste"),
               Line2D([], [], color=INK2, lw=1.8, ls=(0, (1, 2.5)), label="original photo")]
    fig.legend(handles=handles, frameon=False, loc="outside upper center", ncol=3, fontsize=15,
               handlelength=2.2, columnspacing=1.2)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def export_images(man, K):
    IMG.mkdir(parents=True, exist_ok=True)
    rows = man[man.object_id == EXAMPLE].copy()
    rows["version"] = np.where(rows.paste_condition == "none", "original", rows.scene_condition + "_" + rows.paste_condition)
    files = {}
    for r in rows.itertuples():
        f = IMG / f"{EXAMPLE}_{r.version}.jpg"
        Image.open(RUN / r.file).convert("RGB").save(f, quality=92)
        files[r.version] = f.name
    scores = K[K.object_id == EXAMPLE].pivot(index="version", columns="model", values="target_score")
    scene = rows.set_index("version").scene_type

    # edge zoom: the same crop of the hard and blended incongruent pastes, enlarged with nearest-neighbour
    r = rows.set_index("version").loc["congruent_hard"]
    hard = np.asarray(Image.open(RUN / r.file).convert("RGB"))
    blend = np.asarray(Image.open(RUN / rows.set_index("version").loc["congruent_blended", "file"]).convert("RGB"))
    cx, cy, half = int(r.box_x1) + 7, int(r.box_y1) + 5, 13     # top-left corner: dark oven against a white wall
    for name, im in [("hard", hard), ("blended", blend)]:
        crop = im[cy - half:cy + half, cx - half:cx + half]
        Image.fromarray(crop).resize((crop.shape[1] * 12, crop.shape[0] * 12), Image.NEAREST).save(IMG / f"edge_{name}.png")
    return files, scores, scene


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------
def poster_html(N, files, scores, scene):
    e = html.escape
    yolo, frc = "yolo26m", "frcnn"
    c, mi = N["correct"], N["missed"]
    sdrop_hard = N["mean_lo"].loc[yolo, "incongruent_hard"] - N["mean_lo"].loc[yolo, "congruent_hard"]
    sdrop_blend = N["mean_lo"].loc[yolo, "incongruent_blended"] - N["mean_lo"].loc[yolo, "congruent_blended"]
    h2_pos = N[(yolo, "H2 paste")][4] - N[(yolo, "H2 paste")][3]
    so = N["yolo_h1_scale_only"]
    fb = N["fallback"]

    def score_line(v):
        return (f'<span class="dot f"></span>{scores.loc[v, frc]:.3f}&ensp;'
                f'<span class="dot y"></span>{scores.loc[v, yolo]:.3f}')

    def cell(v, title):
        return (f'<div class="cell"><img src="img/{files[v]}"><div class="cap">{title}'
                f'<div class="sc">{score_line(v)}</div></div></div>')

    names = {"original": "Original", "congruent_hard": "Congruent, hard", "congruent_blended": "Congruent, blended",
             "incongruent_hard": "Incongruent, hard", "incongruent_blended": "Incongruent, blended"}
    table_rows = "".join(
        f"<tr><td>{names[v]}</td>"
        f"<td>{100 * c.loc[frc, v]:.0f}%</td><td>{N['median'].loc[frc, v]:.3f}</td>"
        f"<td>{100 * c.loc[yolo, v]:.0f}%</td><td>{N['median'].loc[yolo, v]:.3f}</td>"
        f"<td>{mi.loc[yolo, v]}</td></tr>" for v in ORDER)

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Does Context Fool Object Detectors?</title>
<style>
@page {{ size: {PAGE_W_MM}mm {PAGE_H_MM}mm; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; padding: 0; }}
body {{ width: {PAGE_W_MM}mm; height: {PAGE_H_MM}mm; overflow: hidden; font-family: "Segoe UI", Arial, sans-serif; color: {INK};
       font-size: 21pt; line-height: 1.3; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
header {{ background: {HEAD}; color: #fff; padding: 9mm {PAD_MM}mm 7.5mm; }}
h1 {{ font-size: 104pt; font-weight: 700; line-height: 1.0; margin: 0 0 3.5mm; letter-spacing: -0.5pt; }}
.authors {{ font-size: 38pt; font-weight: 600; }}
.affil {{ font-size: 27pt; color: #eef4fb; margin-top: 1mm; }}
.lede {{ background: #e8f0fa; padding: 4.5mm {PAD_MM}mm; font-size: 25pt; line-height: 1.3; border-bottom: 0.6mm solid #c9dcf2; }}
.lede b {{ font-weight: 700; }}
main {{ display: grid; grid-template-columns: repeat(4, {COL_MM}mm); column-gap: {GAP_MM}mm; padding: 6mm {PAD_MM}mm 0; }}
section:last-child {{ margin-bottom: 0; }}
.key {{ white-space: nowrap; }}
section {{ margin-bottom: 6mm; }}
h2 {{ font-size: 34pt; font-weight: 700; margin: 0 0 2.5mm; padding-bottom: 1.4mm; border-bottom: 0.9mm solid {HEAD}; }}
h3 {{ font-size: 23.5pt; font-weight: 700; color: {HEAD_DARK}; margin: 3.5mm 0 1.2mm; }}
h2 + h3 {{ margin-top: 1mm; }}
p {{ margin: 0 0 2.5mm; }}
ul {{ margin: 0 0 2.5mm; padding-left: 7mm; }}
li {{ margin-bottom: 1.3mm; }}
.hyp {{ display: grid; grid-template-columns: 16mm 1fr; column-gap: 3mm; row-gap: 2.5mm; margin-top: 1.5mm; }}
.hyp .tag {{ background: {HEAD_DARK}; color: #fff; font-weight: 700; text-align: center; border-radius: 2mm;
            height: 10.5mm; line-height: 10.5mm; font-size: 20pt; }}
.hyp .m {{ color: {INK2}; font-size: 18pt; }}
table {{ border-collapse: collapse; width: 100%; font-size: 18.5pt; line-height: 1.25; }}
th, td {{ padding: 1.2mm 1.6mm; text-align: right; border-bottom: 0.35mm solid {GRID}; }}
th {{ font-weight: 600; color: {INK2}; vertical-align: bottom; }}
td:first-child, th:first-child {{ text-align: left; white-space: nowrap; }}
.scenes td, .scenes th {{ text-align: left; }}
.dot {{ display: inline-block; width: 4.2mm; height: 4.2mm; border-radius: 50%; margin-right: 1.5mm; vertical-align: -0.2mm; }}
.dot.f {{ background: {COLOR['frcnn']}; }} .dot.y {{ background: {COLOR['yolo26m']}; }}
.versions .orig {{ width: 40%; margin: 0 auto 2.5mm; }}
.versions .grid {{ display: grid; grid-template-columns: 9mm 1fr 1fr; column-gap: 2.5mm; row-gap: 2mm; }}
.versions .colh {{ text-align: center; font-weight: 700; font-size: 17.5pt; }}
.versions .rowh {{ writing-mode: vertical-rl; transform: rotate(180deg); text-align: center; font-weight: 700; font-size: 17.5pt; }}
.cell img {{ width: 100%; display: block; border-radius: 1mm; }}
.cap {{ font-size: 16pt; line-height: 1.2; margin-top: 0.8mm; text-align: center; }}
.cap .sc {{ color: {INK}; font-variant-numeric: tabular-nums; }}
figure {{ margin: 0 0 2.5mm; }}
figcaption {{ font-size: 16.5pt; color: {INK2}; line-height: 1.27; margin-top: 1.2mm; }}
.chart {{ width: 100%; display: block; }}
.edge {{ display: grid; grid-template-columns: 54mm 54mm; column-gap: 8mm; justify-content: center; }}
.edge img {{ width: 100%; image-rendering: pixelated; display: block; border: 0.4mm solid {AXIS}; }}
.edge .cap {{ font-weight: 600; }}
.find li {{ margin-bottom: 2.2mm; }}
.refs {{ font-size: 14pt; line-height: 1.27; color: {INK2}; padding-left: 0; list-style: none; }}
.refs li {{ margin-bottom: 0.8mm; }}
</style></head>
<body>
<header>
  <h1>Does Context Fool Object Detectors?</h1>
  <div class="authors">Zavier Morales &nbsp;·&nbsp; Shashank Bhatt</div>
  <div class="affil">University of Massachusetts Amherst &nbsp;·&nbsp; CS 670 Computer Vision</div>
</header>
<div class="lede">We paste the <b>same COCO object, pixel for pixel,</b> into a scene where it belongs and one where it doesn't,
with a hard or a blended edge, and measure each detector's confidence in its true class.
<b>Preliminary result ({N['kept']}&nbsp;objects):</b> Faster R-CNN ignores the scene; YOLO26m's confidence tends to drop in the wrong scene,
mostly when the paste edge is soft.</div>
<main>
<div class="col">
  <section>
    <h2>Introduction</h2>
    <h3>Motivation</h3>
    <p>Detectors learn from photos where objects sit in typical places: refrigerators in kitchens, hydrants on streets.
    Do they use the scene to decide <i>what</i> an object is? If the object's pixels are fixed, any change in the
    output must come from its surroundings or from the edit itself.</p>
    <h3>Hypotheses</h3>
    <div class="hyp">
      <div class="tag">H1</div><div><b>Scene:</b> an incongruent scene lowers the target score.
        <div class="m">incongruent − congruent &lt; 0</div></div>
      <div class="tag">H2</div><div><b>Edge:</b> a hard paste lowers the score more than a blended one.
        <div class="m">hard − blended &lt; 0</div></div>
      <div class="tag">H3</div><div><b>Interaction:</b> the scene drop is larger with a hard paste.
        <div class="m">(inc. − cong.)<sub>hard</sub> − (inc. − cong.)<sub>blended</sub> &lt; 0</div></div>
    </div>
  </section>
  <section>
    <h2>Methodology</h2>
    <h3>Image set</h3>
    <p>All from COCO val2017; no training. <b>{N['objects']} objects</b> (8 per category) × 5 versions = <b>{N['images']} images</b>.</p>
    <table class="scenes">
      <tr><th>Category</th><th>Congruent</th><th>Incongruent</th></tr>
      <tr><td>refrigerator</td><td>kitchen</td><td>bathroom, street</td></tr>
      <tr><td>oven</td><td>kitchen</td><td>bedroom, street</td></tr>
      <tr><td>toilet</td><td>bathroom</td><td>kitchen, street</td></tr>
      <tr><td>tv</td><td>living room, bedroom</td><td>bathroom, street</td></tr>
      <tr><td>fire hydrant</td><td>street</td><td>kitchen, living room</td></tr>
      <tr><td>motorcycle</td><td>street</td><td>living room, kitchen</td></tr>
    </table>
    <ul style="margin-top:2.5mm">
      <li><b>Scene type from captions:</b> the scene word appears in at least 2 of an image's 5 captions.</li>
      <li><b>Usable object:</b> at least 96 px, fully in frame, not a crowd, at most 5% covered by another object.</li>
    </ul>
    <h3>Placement by rule</h3>
    <p>Objects are never resized and nothing is placed by hand. Host objects of known height (person 1.7 m, chair 0.9 m,
    car 1.5 m, …) give the scene's scale and ground line. A host qualifies if the object's implied height is within ×0.7–1.4
    of typical; the object stands on that ground line where it overlaps other objects least. Each host is used once.
    Fallback ({fb.get('congruent', 0) + fb.get('incongruent', 0)} of {N['placements']} placements, mostly toilets in bathrooms):
    keep the object's position from its own photo.</p>
  </section>
</div>

<div class="col">
  <section>
    <h3 style="margin-top:0">Hard vs blended paste</h3>
    <p>The mask is eroded by 2 px. <b>Hard:</b> binary alpha. <b>Blended:</b> identical inside the mask, plus a 2 px
    outward feather (alpha ≈ 0.67, 0.33). Only the boundary differs.</p>
    <div class="edge">
      <div><img src="img/edge_hard.png"><div class="cap">Hard</div></div>
      <div><img src="img/edge_blended.png"><div class="cap">Blended</div></div>
    </div>
    <figcaption>The same 26 × 26 px crop of the oven's top-left corner (congruent scene), enlarged 12×.</figcaption>
    <h3>Example: one object, five versions</h3>
    <figure class="versions">
      <div class="orig">{cell("original", f"Original photo ({e(scene['original'])})")}</div>
      <div class="grid">
        <div></div><div class="colh">Hard paste</div><div class="colh">Blended paste</div>
        <div class="rowh">Congruent: {e(scene['congruent_hard'])}</div>
        {cell("congruent_hard", "")}{cell("congruent_blended", "")}
        <div class="rowh">Incongruent: {e(scene['incongruent_hard'])}</div>
        {cell("incongruent_hard", "")}{cell("incongruent_blended", "")}
      </div>
      <figcaption>Target score under each image: <span class="dot f"></span>Faster R-CNN, <span class="dot y"></span>YOLO26m.
      The oven's pixels are identical in all four pastes; host scenes are resized to the source photo's size.</figcaption>
    </figure>
  </section>
  <section>
    <h2>References</h2>
    <ul class="refs">
      <li>[1] Lin et al. Microsoft COCO: Common Objects in Context. ECCV 2014.</li>
      <li>[2] Zhang et al. Putting Visual Object Recognition in Context. CVPR 2020.</li>
      <li>[3] Acharya et al. Detecting Out-of-Context Objects Using Graph Context Reasoning Network. IJCAI 2022.</li>
      <li>[4] Merlo et al. Common Objects Out of Context (COOCo). TACL, arXiv:2506.22274, 2025.</li>
      <li>[5] Yang et al. Common Inpainted Objects In-N-Out of Context. CVPR 2026.</li>
      <li>[6] IEEE Xplore, document 10943372. ieeexplore.ieee.org/document/10943372</li>
      <li>[7] Ren et al. Faster R-CNN. NeurIPS 2015. [8] Ultralytics YOLO26.</li>
    </ul>
  </section>
</div>

<div class="col">
  <section>
    <h3 style="margin-top:0">Detectors and measures</h3>
    <p><span class="key"><span class="dot f"></span><b>Faster R-CNN</b></span> ResNet-50 FPN v2 (torchvision) and <span class="key"><span class="dot y"></span><b>YOLO26m</b></span>
      (Ultralytics), both pretrained on COCO and used unchanged.</p>
    <ul>
      <li><b>Target score:</b> highest score for the true class among boxes with IoU ≥ 0.5 to the object (0 if none), on a log-odds scale.</li>
      <li><b>Outcome:</b> the top box at the object (score ≥ 0.25) is correct, misclassified, or missing.</li>
      <li>Every comparison is <b>within an object</b>, averaged over objects with a 95% bootstrap interval (10,000 resamples).</li>
      <li>Objects either model gets wrong in the original photo are dropped: <b>{N['kept']} of {N['objects']}</b> kept.</li>
    </ul>
  </section>
  <section>
    <h2>Results</h2>
    <h3>Per-object effects (H1–H3)</h3>
    <figure><img class="chart" src="fig_intervals.svg">
      <figcaption>Negative values support H1–H3 as stated. {N['kept']} objects.</figcaption></figure>
    <h3>Scene × paste</h3>
    <figure><img class="chart" src="fig_interaction.svg">
      <figcaption>Mean target score over {N['kept']} objects. Dotted line: the same objects in their original photos.</figcaption></figure>
  </section>
</div>

<div class="col">
  <section>
    <h3 style="margin-top:0">Accuracy by version</h3>
    <table>
      <tr><th>Version</th><th><span class="dot f"></span>Correct</th><th>Median<br>score</th>
          <th><span class="dot y"></span>Correct</th><th>Median<br>score</th><th>YOLO<br>missed</th></tr>
      {table_rows}
    </table>
    <figcaption>{N['kept']} objects per row.</figcaption>
  </section>
  <section class="find">
    <h2>Conclusions</h2>
    <ul>
      <li><b>Faster R-CNN ignores the scene</b> (H1 {fmt(*N[(frc, 'H1 scene')])}) and the edge
        (H2 {fmt(*N[(frc, 'H2 paste')])}); any paste costs it {signed(N[(frc, 'paste cost')][0])} log-odds versus the original.</li>
      <li><b>YOLO26m scores objects lower in the wrong scene</b> (H1 {fmt(*N[(yolo, 'H1 scene')])}; the interval just reaches 0).
        With a blended paste it misses {mi.loc[yolo, 'incongruent_blended']} of {N['kept']} objects in incongruent scenes,
        versus {mi.loc[yolo, 'congruent_blended']} in congruent ones.</li>
      <li><b>Sharp edges help YOLO26m</b>, the opposite of H2: {h2_pos} of {N['kept']} objects score higher with a hard paste
        (H2 {fmt(*N[(yolo, 'H2 paste')])}).</li>
      <li><b>The scene matters most when the edge is soft</b>, the opposite of H3: YOLO26m's scene drop is
        {signed(sdrop_hard)} with a hard paste and {signed(sdrop_blend)} with a blended one (H3 {fmt(*N[(yolo, 'H3 interaction')])}).
        Reading: a sharp cut-out adds object evidence; context weighs more when that evidence is weak.</li>
    </ul>
  </section>
  <section>
    <h2>Limitations</h2>
    <ul>
      <li>Preliminary: {N['kept']} objects; H1 and H3 intervals include 0.</li>
      <li>No image was checked by eye: some objects float or are off-scale, and COCO labels two urinals as toilets.</li>
      <li>Fallback placements are mostly congruent ({fb.get('congruent', 0)} vs {fb.get('incongruent', 0)}). With scale-rule placements only
        ({so[3]} objects), YOLO26m's H1 is {fmt(*so[:3])}.</li>
      <li>Faster R-CNN is near ceiling (median score ≥ {N['frcnn_min_median']:.3f} in every version).</li>
    </ul>
  </section>
  <section>
    <h2>Future Work</h2>
    <ul>
      <li>Rate every image for paste quality and scene fit, to confirm the manipulations work as intended.</li>
      <li>Check placements by eye, then rerun with more objects per category.</li>
      <li>Test whether the detectors' wrong labels belong to the host scene.</li>
    </ul>
  </section>
</div>
</main>
</body></html>"""


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------
def find_browser():
    for p in [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("msedge")]:
        if p and Path(p).exists():
            return p
    raise FileNotFoundError("Chrome or Edge is needed to print the poster to PDF")


def main():
    P, K, keep, res, placements, objects, man = load()
    N = numbers(P, K, keep, res, placements, objects)
    chart_style()
    chart_intervals(N, OUT / "fig_intervals.svg")
    chart_interaction(N, OUT / "fig_interaction.svg")
    files, scores, scene = export_images(man, K)
    (OUT / "poster.html").write_text(poster_html(N, files, scores, scene), encoding="utf-8")
    pdf = OUT / "poster.pdf"
    subprocess.run([find_browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    "--run-all-compositor-stages-before-draw", "--virtual-time-budget=10000",
                    f"--print-to-pdf={pdf}", (OUT / "poster.html").as_uri()],
                   check=True, capture_output=True, timeout=180)
    print("wrote", pdf)
    tile_poster.main()


if __name__ == "__main__":
    main()

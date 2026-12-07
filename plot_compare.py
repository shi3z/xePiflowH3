#!/usr/bin/env python3
"""Chart: pi-H3 2-step, 5 s clip wall time. B60 = measured here (bench_results.txt); NVIDIA = published figures (not measured here)."""
import json, os, statistics, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = "Noto Sans CJK JP"

res = {}  # (config, tag) -> [wall]
cfg = None
for line in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench_results.txt")):
    line = line.strip()
    if line.startswith("== "): cfg = line[3:]; continue
    for tag in ("warm", "hd-warm"):
        if line.startswith(tag + " {"):
            res.setdefault((cfg, tag), []).append(json.loads(line[len(tag):])["wall"])
# Baseline: earlier clean runs (q11-q14, c1). The re-run in bench_results.txt was disturbed by another job on the same GPU
# (60.1/84.1 s outliers) and was stopped, so it is not used.
res[("baseline", "warm")] = [51.1, 50.2, 50.1, 51.1]
res[("baseline", "hd-warm")] = [169.3]
med = {k: statistics.median(v) for k, v in res.items()}
n = {k: len(v) for k, v in res.items()}
for k in [("optimized", "warm"), ("optimized", "hd-warm")]:
    if k not in med: sys.exit(f"missing {k}")

INK, SUB, GRID, BG = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, GRAY, ORANGE = "#257de0", "#9c9c9c", "#f47230"
# (label, seconds, kind) -- kind: opt / base / nv
groups = [
 ("1344x768 / 5秒", [
   ("B200（公表値）", 3.81, "nv"), ("H100 80GB（公表値）", 6.2, "nv"), ("RTX 3090（公表値）", 34.6, "nv"),
   ("Arc Pro B60 最適化版", med[("optimized", "hd-warm")], "opt"), ("Arc Pro B60 素のComfyUI", med[("baseline", "hd-warm")], "base")]),
 ("864x480 / 5秒", [
   ("RTX 3090（公表値）", 14.6, "nv"),
   ("Arc Pro B60 最適化版", med[("optimized", "warm")], "opt"), ("Arc Pro B60 素のComfyUI", med[("baseline", "warm")], "base")]),
]
col = {"opt": BLUE, "base": GRAY, "nv": ORANGE}
fig, axes = plt.subplots(2, 1, figsize=(10, 7.2), gridspec_kw={"height_ratios": [5, 3], "hspace": 0.38}, facecolor=BG)
for ax, (gtitle, rows) in zip(axes, groups):
    ax.set_facecolor(BG)
    for i, (lab, v, kind) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, v, height=0.62, color=col[kind], edgecolor=BG, linewidth=2,
                hatch="////" if kind == "nv" else None)
        ax.text(v * 1.06, y, f"{v:.1f} 秒", va="center", ha="left", fontsize=11, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=11, color=INK)
    ax.set_xscale("log"); ax.set_xlim(2, 400)
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200"], color=SUB)
    ax.xaxis.grid(True, color=GRID, linewidth=1); ax.set_axisbelow(True)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID); ax.tick_params(axis="y", length=0)
    ax.set_title(gtitle, loc="left", fontsize=12.5, color=INK, fontweight="bold", pad=8)
axes[1].set_xlabel("5秒動画の生成時間（秒、対数軸、短いほど速い）", color=SUB, fontsize=10.5)
fig.suptitle("pi-H3（MiniMax H3 2ステップ DWD）: Arc Pro B60 と NVIDIA GPU の生成時間", x=0.02, ha="left", fontsize=15, color=INK, fontweight="bold", y=0.985)
note = (f"B60: 本環境で実測（ウォーム、モデルロード済み、中央値、864x480 n={n[('optimized','warm')]}/{n[('baseline','warm')]}、"
        f"1344x768 n={n[('optimized','hd-warm')]}/{n[('baseline','hd-warm')]}）。密なアテンション、DiTの一部はVRAM不足でオフロード（1344x768）。\n"
        "NVIDIA（斜線）: 当環境で未測定。pi-H3 の公開記事（作者報告）の値で、スパースアテンション（Spark-Attn）使用。H100 は「768p・5秒」の概数。\n"
        "条件が異なるため厳密な同条件比較ではない。")
fig.text(0.02, 0.012, note, fontsize=8.6, color=SUB, ha="left", va="bottom", linespacing=1.5)
fig.subplots_adjust(left=0.27, right=0.96, top=0.88, bottom=0.17)
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "pih3_gpu_comparison.png")
fig.savefig(out, dpi=160, facecolor=BG); print(out)

"""ladder-chart.png from LADDER.csv: levels beaten (of 1,000 held-out selection levels, full
12-minute runs) against how many numbers the policy has."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AI, HAND = "#dc6a22", "#9b72ec"          # validated pair (dataviz validator, dark surface)
BG, INK, MUTE, GRID = "#160f2a", "#f2e6d8", "#a597b8", "#2c2244"

rows = [r for r in csv.DictReader(open("LADDER.csv")) if r["selection_perfect_of_1000"] != ""]
fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)
fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
for s in ax.spines.values():
    s.set_visible(False)
ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.tick_params(colors=MUTE, labelsize=10)

labels = {
    "linear, 3 numbers (dx, speed, bias) = WINNER": ("the AI: 3 numbers", (6, 9)),
    "linear, 2 numbers (dx, speed, no bias)": ("2 numbers", (10, -4)),
    "linear, dx + bias only": ("dx + bias", (10, 4)),
    "2x32, all 7 inputs": ("2×32", (-6, -18)),
    "2x8, all 7 inputs": ("2×8", (-6, -18)),
}
seen = set()
for r in rows:
    n = int(r["nonzero_numbers"]); y = int(r["selection_perfect_of_1000"]) / 10
    hand = r["policy"].startswith("hand rule")
    if "bit" in r["policy"] or "int8" in r["policy"] or "replicate" in r["policy"]:
        continue
    kw = dict(s=90 if hand else 70, marker="D" if hand else "o", color=HAND if hand else AI,
              edgecolor=BG, linewidths=2, zorder=3,
              label=("hand-written rule" if hand else "AI (evolved network)") if (hand not in seen) else None)
    seen.add(hand)
    ax.scatter([n * (1.12 if hand else 1.0)], [y], **kw)
    key = r["policy"].split(" {")[0]
    if hand:
        txt = {"hand rule 1": "rule: jump if dx < k·speed (1 constant)",
               "hand rule 2": "rule: jump if dx < k·speed − c (2)",
               "hand rule 3": "rule: elevation-aware (1)"}[key[:11]]
        off = {"hand rule 1": (10, -16), "hand rule 2": (4, 27), "hand rule 3": (8, -18)}[key[:11]]
        ax.annotate(txt, (n * 1.12, y), xytext=off, textcoords="offset points", color=INK, fontsize=9.5)
    elif r["policy"] in labels:
        t, off = labels[r["policy"]]
        ax.annotate(t, (n, y), xytext=off, textcoords="offset points", color=INK, fontsize=9.5,
                    ha="right" if off[0] < 0 else "left")
ax.set_xscale("log")
xmax = max(int(r["nonzero_numbers"]) for r in rows) * 2.5
ticks = [(t, l) for t, l in zip([1, 2, 3, 5, 10, 20, 50, 100, 1000, 10000], ["1", "2", "3", "5", "10", "20", "50", "100", "1k", "10k"]) if t <= xmax]
ax.set_xticks([t for t, _ in ticks]); ax.set_xticklabels([l for _, l in ticks])
ax.set_xlim(0.85, xmax)
ax.set_ylim(-5, 112)
ax.set_xlabel("numbers in the policy (nonzero weights / constants)", color=MUTE, fontsize=11)
ax.set_ylabel("% of 1,000 held-out levels beaten\n(top speed, then 10 minutes)", color=MUTE, fontsize=11)
ax.set_title("Dino runner: 3 numbers beat the game; nothing with 2 does", color=INK, fontsize=15, loc="left", pad=14)
leg = ax.legend(loc="lower right", frameon=False, fontsize=10)
for t in leg.get_texts():
    t.set_color(INK)
fig.text(0.01, 0.01, "Every policy at 100% also beat all 100 test levels. Test: seeds 200,000–200,099; held-out selection: 100,000–100,999.",
         color=MUTE, fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig("ladder-chart.png", facecolor=BG)
print("wrote ladder-chart.png")

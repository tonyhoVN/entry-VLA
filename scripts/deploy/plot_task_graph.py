#!/usr/bin/env python3
"""Draw a deployment task graph (task_graph.json from compose_and_execute.py plan) as a per-arm state machine.

One lane per arm; skills are boxes in plan order (a two-arm skill gets a box in both lanes, joined by a "sync" line);
solid arrows = next state on success, dashed arrows = waits for a skill of the other arm, dotted red = failure exit.

  python scripts/deploy/plot_task_graph.py runs/deploy/hanging_mug/ep0/task_graph.json   # -> task_graph.png beside it
"""

import argparse
import json
import os
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch  # noqa: E402

KIND_COLOR = {"grasp": "#f4a259", "place": "#8cc084", "contact": "#e06c75", "held": "#c792ea", "handover": "#61afef"}
BOX_W, BOX_H, R, STEP = 1.7, 0.72, 0.17, 2.6


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("graph", help="task_graph.json")
    ap.add_argument("--out", default=None, help="image path (default: task_graph.png beside the graph)")
    ap.add_argument("--dpi", type=int, default=200)
    a = ap.parse_args()
    g = json.load(open(a.graph))
    nodes, arms = g["nodes"], g["arms"]
    by_id = {n["id"]: n for n in nodes}
    lane = {arm: (len(arms) - 1 - i) * 1.9 for i, arm in enumerate(arms)}          # first arm on top
    col = {n["id"]: STEP * (i + 1) for i, n in enumerate(nodes)}
    x_end = STEP * (len(nodes) + 1)
    fig, ax = plt.subplots(figsize=(2.3 * (len(nodes) + 2), 1.5 + 1.9 * len(arms)))

    def arrow(p, q, style="-", color="black", lw=1.4, rad=0.0, text=None):
        ax.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", ls=style, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                              connectionstyle=f"arc3,rad={rad}"))
        if text:
            ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.06, text, ha="center", va="bottom", fontsize=6.5,
                    color=color)

    def terminal(x, y, label, color="white"):
        ax.add_patch(Circle((x, y), R + 0.1, fc=color, ec="black", lw=1.2))
        ax.text(x, y, label, ha="center", va="center", fontsize=7)

    for arm in arms:
        y = lane[arm]
        seq = [n["id"] for n in nodes if arm in n["arms"]]
        ax.text(-0.9, y, f"{arm}\narm", ha="right", va="center", fontsize=10, fontweight="bold")
        terminal(0.0, y, "start")
        terminal(x_end, y, "done", "#e8e8e8")
        prev_x = 0.0 + R + 0.1
        for nid in seq:
            n, x = by_id[nid], col[nid]
            ax.add_patch(FancyBboxPatch((x - BOX_W / 2, y - BOX_H / 2), BOX_W, BOX_H, boxstyle="round,pad=0.02",
                                        fc=KIND_COLOR.get(n["kind"], "#dddddd"), ec="black", lw=1.2))
            role = f" ({n['roles'][arm]})" if n.get("roles") else ""
            obj = "\n".join(textwrap.wrap(n["object"], 18)[:2])
            ax.text(x, y + 0.18, f"{nid}  {n['skill']}{role}", ha="center", va="center", fontsize=8.5,
                    fontweight="bold")
            ax.text(x, y - 0.12, obj, ha="center", va="center", fontsize=6.5, linespacing=1.1)
            arrow((x, y - BOX_H / 2), (x, y - BOX_H / 2 - 0.32), ":", "#c0392b", 0.9)
            ax.text(x, y - BOX_H / 2 - 0.36, "failed", ha="center", va="top", fontsize=6.5, color="#c0392b")
            arrow((prev_x, y), (x - BOX_W / 2, y), text="success" if prev_x > R + 0.2 else None)
            prev_x = x + BOX_W / 2
        arrow((prev_x, y), (x_end - R - 0.1, y), text="success" if seq else None)

    for n in nodes:                                         # cross-arm dependencies and two-arm sync
        for d in n["depends_on"]:
            for a_ in n["arms"]:
                for b in by_id[d]["arms"]:
                    if a_ != b:
                        p = (col[d] + BOX_W / 2, lane[b] + (-1 if lane[b] > lane[a_] else 1) * BOX_H / 2)
                        q = (col[n["id"]] - BOX_W / 2, lane[a_] + (1 if lane[b] > lane[a_] else -1) * BOX_H / 2)
                        arrow(p, q, "--", "#3a6ea5", text=f"waits for {d}")
        if len(n["arms"]) == 2:
            ys = sorted(lane[x] for x in n["arms"])
            ax.plot([col[n["id"]]] * 2, [ys[0] + BOX_H / 2, ys[1] - BOX_H / 2], color="#3a6ea5", lw=3)
            ax.text(col[n["id"]] + 0.08, sum(ys) / 2, "sync", fontsize=7, color="#3a6ea5", va="center")

    used = sorted({n["kind"] for n in nodes})
    for i, k in enumerate(used):
        ax.add_patch(FancyBboxPatch((x_end - 1.3 * (len(used) - i), max(lane.values()) + 0.75), 0.25, 0.18,
                                    boxstyle="round,pad=0.01", fc=KIND_COLOR.get(k, "#ddd"), ec="black", lw=0.8))
        ax.text(x_end - 1.3 * (len(used) - i) + 0.32, max(lane.values()) + 0.84, k, fontsize=7, va="center")
    ax.set_title(textwrap.fill(f'"{g["instruction"]}"', 110), fontsize=9)
    ax.set_xlim(-1.6, x_end + 0.6)
    ax.set_ylim(min(lane.values()) - 1.0, max(lane.values()) + 1.1)
    ax.set_aspect("equal")
    ax.axis("off")
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.graph)), "task_graph.png")
    fig.savefig(out, dpi=a.dpi, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

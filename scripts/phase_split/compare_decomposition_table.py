#!/usr/bin/env python3
"""One PNG table per task comparing four skill decompositions of the same episode:
  DeepSeek / Qwen3.8 coarse   Stage 0 + 1 only (skill_segment.py): arm and frames of that arm's claim;
  ground truth                hierarchical Stages 0-2 with simulator contacts (skill_library_s2gt);
  contact estimation          hierarchical Stages 0-2 with the wrist depth ROI + gripper estimate (skill_library_wrist).
Rows are the Qwen3.8 plan (the plan both libraries were built from). A DeepSeek skill is matched by id when the verb
agrees, else by the n-th occurrence of the same verb (the two plans may order skills differently); DeepSeek skills
left unmatched get rows of their own. All frames are data frames (== video frames).

  python scripts/phase_split/compare_decomposition_table.py --tasks hanging_mug place_dual_shoes handover_block lift_pot
"""

import argparse
import json
import os
import textwrap

E_DEFAULT = "episode_0000000"
COLUMNS = ("Skill", "DeepSeek-V4.1-Flash\n(coarse, Stage 0+1)", "Qwen3.8-27B\n(coarse, Stage 0+1)",
           "Hierarchical decomposition,\nground truth (sim. contacts)",
           "Hierarchical decomposition,\ncontact estimation\n(wrist depth ROI + gripper)")


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def coarse_cell(s):
    """Stage 1 result of one merged coarse skill: the assigned arm's claim, else every arm's claim."""
    if s is None:
        return "not in plan"
    cl = s.get("claims", {})
    arm = s.get("stage1_arm")
    if arm and arm in cl:
        return f"{arm} {cl[arm]['start_frame']}-{cl[arm]['end_frame']}"
    if cl:
        return "unassigned (both arms claim)\n" + ", ".join(f"{a} {c['start_frame']}-{c['end_frame']}"
                                                            for a, c in sorted(cl.items()))
    return "not found"


def library_cell(s):
    if s is None:
        return "-"
    if not s.get("phases"):
        return f"{s.get('arm') or s.get('stage1_arm') or '?'}: no physical event"
    vla = [p for p in s["phases"] if p["executor"] == "vla"]
    v = f"\nVLA {vla[0]['start_frame']}-{vla[-1]['end_frame']}" if vla else "\nno VLA phase"
    return f"{s['arm']} {s['start_frame']}-{s['end_frame']}{v}\n{s.get('label', '')}"


def match(rows, other):
    """rows, other: skill lists -> {row id: other skill}, plus the unmatched other skills."""
    by_id = {s["id"]: s for s in other}
    out, used = {}, set()
    for r in rows:
        o = by_id.get(r["id"])
        if o is not None and o["skill"] == r["skill"]:
            out[r["id"]] = o
            used.add(o["id"])
    for r in rows:
        if r["id"] in out:
            continue
        n = [x["id"] for x in rows if x["skill"] == r["skill"]].index(r["id"])
        cand = [o for o in other if o["skill"] == r["skill"]]
        if n < len(cand) and cand[n]["id"] not in used:
            out[r["id"]] = cand[n]
            used.add(cand[n]["id"])
    return out, [o for o in other if o["id"] not in used]


def skill_label(s, width=34):
    t = f"{s['id']} {s['skill']} '{s['object']}'" + (f" -> {s['target']}" if s.get("target") else "")
    return "\n".join(textwrap.wrap(t, width))


def table_rows(qwen, deep, gt, est):
    rows = qwen["skills"]
    dmap, extra = match(rows, deep["skills"]) if deep else ({}, [])
    gt_by = {s["id"]: s for s in gt["skills"]} if gt else {}
    est_by = {s["id"]: s for s in est["skills"]} if est else {}
    out = []
    for r in rows:
        d = dmap.get(r["id"])
        dc = coarse_cell(d) if deep else "not run"
        if d is not None and (d["id"] != r["id"] or d["object"] != r["object"]):
            dc = f"as {d['id']} '{d['object'][:22]}'\n" + dc
        out.append([skill_label(r), dc, coarse_cell(r), library_cell(gt_by.get(r["id"])),
                    library_cell(est_by.get(r["id"]))])
    for d in extra:
        out.append([f"(DeepSeek plan only)\n{skill_label(d)}", coarse_cell(d), "-", "-", "-"])
    return out


def render(task, instruction, rows, n_frames, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lines = [max(c.count("\n") + 1 for c in r) for r in rows]
    h = 1.3 + 0.24 * (sum(lines) + 2 * len(rows)) + 0.5
    fig, ax = plt.subplots(figsize=(17, h), facecolor="white")
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=COLUMNS, cellLoc="left", colLoc="left", loc="upper center",
                  colWidths=[0.2, 0.2, 0.17, 0.215, 0.215])
    tb.auto_set_font_size(False)
    tb.set_fontsize(9)
    total = 3 + sum(lines) + 2 * len(rows)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor("#c8c8c4")
        c.set_height((3.5 if i == 0 else lines[i - 1] + 2) / total * 0.92)
        if i == 0:
            c.set_facecolor("#ebebe7")
            c.set_text_props(weight="bold")
        elif j == 0:
            c.set_facecolor("#f7f7f5")
    ax.set_title(f"{task}\n", fontsize=13, weight="bold", loc="left")
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(
        f"Instruction: {instruction}   |   {n_frames} frames.  Cells: arm, frames of the skill; libraries add the VLA "
        "phase frames and the label (Stage 3 not run on DeepSeek; coarse cells have no physical grounding).", 190)),
        fontsize=8, color="#555")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--episode", default=E_DEFAULT)
    ap.add_argument("--root", default="data/entry_process")
    ap.add_argument("--deepseek-tag", default="deepseek_skill_v1")
    ap.add_argument("--qwen-tag", default="qwen38_skill_v1")
    ap.add_argument("--out-dir", default=None, help="default: <root>/skill_coarse_media/<task>/<episode>")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for t in a.tasks:
        c = f"{a.root}/skill_coarse/{t}/{a.episode}"
        paths = {"deep": f"{c}/{a.deepseek_tag}.json", "qwen": f"{c}/{a.qwen_tag}.json",
                 "gt": f"{a.root}/skill_library_s2gt/{t}/{a.episode}/{a.qwen_tag}/skill_library.json",
                 "est": f"{a.root}/skill_library_wrist/{t}/{a.episode}/{a.qwen_tag}/skill_library.json"}
        if a.dry_run:
            print(t, {k: os.path.exists(p) for k, p in paths.items()})
            continue
        d = {k: load(p) for k, p in paths.items()}
        if d["qwen"] is None:
            print(f"{t}: no {paths['qwen']}, skipped")
            continue
        rows = table_rows(d["qwen"], d["deep"], d["gt"], d["est"])
        out = a.out_dir or f"{a.root}/skill_coarse_media/{t}/{a.episode}"
        os.makedirs(out, exist_ok=True)
        p = os.path.join(out, "method_comparison.png")
        n = (d["gt"] or {}).get("num_frames") or d["qwen"].get("num_video_frames")
        render(t, d["qwen"]["instruction"], rows, n, p)
        print("wrote", p)


if __name__ == "__main__":
    main()

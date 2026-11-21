"""Reproduce the explanatory timeline using synthetic signals and the real Stage 2 code.

Run from the repository root: MPLCONFIGDIR=/tmp/stage2-mpl python3 docs/figures/stage1_stage2_example/build_example.py
No model, simulator, dataset download, or rollout is used.
"""
from pathlib import Path
import json
import sys
import textwrap

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
from test_event_segment import pick_place
from entry_vla.perception import event_segment as es, skill_decompose as sd

OUT = Path(__file__).resolve().parent
BLUE, ORANGE, GREEN, GRAY = '#285A86', '#B36C2E', '#3D766A', '#DDE1E5'
INK, MUTED = '#243747', '#586875'


def compute_example():
    """Synthetic Stage 1 answers plus actual event extraction, matching and phase refinement."""
    # 1. The unit-test fixture supplies a left-arm pick/place; the right arm stays idle.
    left, obj = pick_place()
    count = len(left.t)
    right = es.ArmSignals('right', left.t, np.tile([.5, -.4, .3], (count, 1)), np.ones(count),
                          'measured', 0., np.full(count, .3), np.zeros(count), 'sim_contact', left.ee_rot)
    signals = {'left': left, 'right': right}
    results = {a: es.label_arm(s, obj) for a, s in signals.items()}

    # 2. Mock the semantic output only: Stage 1 incorrectly credits both skills to the right arm.
    skills = sd.validate_plan({'skills': [{'skill': 'pick_up', 'object': 'mug'},
                                         {'skill': 'place', 'object': 'mug', 'target': 'table'}]})[0]
    claims = {'right': {'skills': {
        'S1': {'performed': True, 'start_frame': 0, 'end_frame': 45, 'start_time': 0., 'end_time': 4.5,
               'evidence': 'Synthetic coarse claim'},
        'S2': {'performed': True, 'start_frame': 46, 'end_frame': 119, 'start_time': 4.6, 'end_time': 11.9,
               'evidence': 'Synthetic coarse claim'}}},
        'left': {'skills': {'S1': {'performed': False}, 'S2': {'performed': False}}}}

    # 3. Run the existing pipeline, using its default rules-based entry selector.
    merged = sd.merge_arms(skills, claims, count)
    refined = sd.refine_skills(merged, results, signals)
    return signals, results, claims, merged, refined


def bar(ax, start, end, label, color, y=.5, height=.62, text_color='white', hatch=None, size=12):
    """Frame-inclusive intervals become half-open plotting bins, with a 0.1 s sampling period."""
    x, width = start / 10., (end + 1 - start) / 10.
    ax.broken_barh([(x, width)], (y-height/2, height), facecolors=color,
                   edgecolors='white', linewidth=1.5, hatch=hatch)
    if label:
        ax.text(x+width/2, y, label, ha='center', va='center', color=text_color, fontsize=size)


def note(ax, title, body):
    ax.axis('off')
    ax.text(0, .96, title, fontsize=13, fontweight='bold', color=INK, va='top')
    ax.text(0, .64, textwrap.fill(body, 44), fontsize=12, color=MUTED, va='top', linespacing=1.4)


def make_figure(signals, results, claims, merged, refined):
    """Align all representations on one time axis, with explanations of changes in the right column."""
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'svg.fonttype': 'none'})
    fig = plt.figure(figsize=(20, 17.5), facecolor='white')
    gs = fig.add_gridspec(8, 2, width_ratios=[4.0, 1.6],
                         height_ratios=[1.3, 1.2, 1.6, 1.3, 1.2, 1.8, 1.3, 1.6],
                         left=.13, right=.98, top=.88, bottom=.15, hspace=.55, wspace=.10)
    axes = [fig.add_subplot(gs[i, 0]) for i in range(8)]
    notes = [fig.add_subplot(gs[i, 1]) for i in range(8)]
    labels = ['1  Stage 1\ncoarse claims', '2  Measured\ngripper opening', '3  Contact and\nholding states',
              '4  Motion\nevidence', '5  Physical\nprimitives', '6  Candidate\nfamily events',
              '7  Stage 2\nskill segments', '8  Internal\nexecutor phases']
    for i, ax in enumerate(axes):
        ax.set_xlim(0, 12)
        ax.set_xticks(np.arange(0, 13))
        ax.grid(axis='x', color='#E5E9ED', lw=.8)
        ax.set_axisbelow(True)
        ax.text(-.025, .5, labels[i], transform=ax.transAxes, ha='right', va='center',
                fontweight='bold', fontsize=13, color=INK)
        ax.tick_params(axis='x', labelbottom=i==7, length=0, pad=7)
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    # Coarse semantic intervals are uncertain, and name the wrong physical arm in this example.
    axes[0].set_ylim(0, 1)
    bar(axes[0], 0, 45, 'S1: pick_up  [right arm]', BLUE)
    bar(axes[0], 46, 119, 'S2: place  [right arm]', ORANGE)
    note(notes[0], 'Stage 1: coarse estimate',
         'Instruction: “Pick up the mug and place it on the table.” Mock Stage 1 boundary: 4.6 s. Arm claim: right.')

    left = signals['left']; t = left.t
    axes[1].plot(t, left.aperture, lw=2.8, color=INK)
    axes[1].set_ylim(-.12, 1.12)
    axes[1].text(.12, .98, '1 = open', fontsize=11, va='top', color=MUTED)
    axes[1].text(5.0, .27, '0.2 = stopped around mug', fontsize=11, color=INK)
    axes[1].axvspan(3., 3.6, color=BLUE, alpha=.12)
    axes[1].axvspan(9.5, 10., color=ORANGE, alpha=.14)
    axes[1].text(3.3, .79, 'close', ha='center', fontsize=10)
    axes[1].text(9.75, .79, 'open', ha='center', fontsize=10)
    note(notes[1], 'Gripper transitions',
         'Closing begins at 3.1 s. Opening begins at 9.5 s. Nonzero opening after closure supports holding an object.')

    # Contact, holding and support remain separate states; an idle arm has no contact event.
    series = [('C left', results['left'].masks['contact'], INK),
              ('H left', results['left'].masks['holding'], GREEN),
              ('Support S', es.hysteresis(np.where((t<4.) | (t>=9.2), 1., 0.), .6, .4, 2, 2), MUTED),
              ('C right', results['right'].masks['contact'], '#A0A8AF')]
    for j, (name, values, color) in enumerate(series):
        base = 4.5 - j*1.4
        axes[2].step(np.r_[t, 12.], base + .7*np.r_[values, values[-1]], where='post', lw=2.3, color=color)
        axes[2].text(.10, base+.35, name, fontsize=10, color=color,
                     bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 1})
    axes[2].set_ylim(-.1, 5.7)
    note(notes[2], 'Contact and holding',
         'C is on from 3.0 to 10.0 s. H is on from 3.4 to 9.7 s. Support ends at 4.0 s and resumes at 9.2 s. Right contact stays off.')

    axes[3].plot(t, (left.ee_pos[:, 2]-.02)*100, lw=2.8, color=GREEN)
    axes[3].set_ylim(-1, 26)
    axes[3].text(6., 24, 'TCP height above grasp height (cm)', fontsize=10, va='top', color=MUTED)
    axes[3].hlines(4, 4., 4.4, lw=1.5, colors=BLUE, linestyles=':')
    axes[3].plot([4.3], [4.], 'o', color=BLUE, ms=5)
    axes[3].annotate('4 cm rise', (4.3, 4), (5.05, 15), fontsize=10,
                     arrowprops={'arrowstyle': '-', 'color': BLUE}, color=BLUE)
    note(notes[3], 'Lift and placement',
         'The TCP reaches a 4 cm rise at 4.3 s. This extends the pick manipulation through frame 43. Lowering and release locate placement.')

    # Primitive labels are detected from signals before matching them to the semantic plan.
    axes[4].set_ylim(0, 1)
    short = {'idle': 'idle', 'approach': 'approach', 'grasp': 'grasp', 'lift': '', 'transport': 'transport',
             'place': 'place', 'release': 'release', 'retreat': 'retreat'}
    for seg in results['left'].segments:
        color = BLUE if seg['label'] in ('grasp', 'lift') else ORANGE if seg['label'] in ('place', 'release') else GRAY
        bar(axes[4], seg['start_frame'], seg['end_frame'], short[seg['label']], color,
            text_color='white' if color!=GRAY else INK, size=10)
    axes[4].annotate('lift', (4.1, .8), (4.1, 1.15), ha='center', fontsize=10, color=BLUE)
    note(notes[4], 'Primitive detection',
         'A grasp, lift, transport, place and release form one continuous mug interaction. Short primitive labels differ from the final skill phases.')

    axes[5].set_ylim(-.45, 3.6)
    ev_by_kind = {e['kind']: e for e in refined['events']}
    for k, y, color, name in [('contact', 3., MUTED, 'whole contact interaction'),
                              ('grasp', 2., BLUE, 'grasp → S1'),
                              ('held', 1., GRAY, 'held interval: no planned tool skill'),
                              ('place', 0., ORANGE, 'place → S2')]:
        ev = ev_by_kind[k]
        bar(axes[5], ev['s'], ev['e'], name, color, y=y, height=.66,
            text_color=INK if color==GRAY else 'white', size=10)
    note(notes[5], 'Event matching',
         'Match S1 to the grasp event and S2 to the place event of the same interaction. Right arm has no candidate. Both skills become arm_corrected: left.')

    axes[6].set_ylim(0, 1)
    s1, s2 = refined['skills']
    bar(axes[6], s1['start_frame'], s1['end_frame'], 'S1: pick_up  [left arm]', BLUE)
    bar(axes[6], s2['start_frame'], s2['end_frame'], 'S2: place  [left arm]', ORANGE)
    note(notes[6], 'Skill boundary',
         'The boundary moves from 4.6 to 4.4 s, immediately after the 4 cm lift. C and H remain on across this boundary. Carry belongs to S2.')

    # The VLA spans start before contact; MP and VLA intervals tile the final skill timeline.
    axes[7].set_ylim(-.1, 1.7)
    for skill in refined['skills']:
        for ph in skill['phases']:
            vla = ph['executor']=='vla'
            color = BLUE if vla and skill['id']=='S1' else ORANGE if vla else GREEN if ph['executor']=='motion_planner' else GRAY
            label = ph['phase'] + ('\n(VLA)' if vla else '\n(MP)' if ph['executor']=='motion_planner' else '\n(pause)')
            bar(axes[7], ph['start_frame'], ph['end_frame'], label, color,
                y=1.15 if vla else .25, height=.62, text_color=INK if color==GRAY else 'white', size=10)
    axes[7].set_xlabel('Time (s), shared across every row', labelpad=12, fontsize=13)
    note(notes[7], 'Final phases and entry',
         'S1 VLA: 2.2–4.4 s. S2 VLA: 7.8–10.0 s. Entry poses are measured TCP poses at 2.2 and 7.8 s. The right-arm output is idle throughout.')

    # Reference lines expose which boundaries coincide, and which do not.
    for i, ax in enumerate(axes):
        ax.axvline(4.4, color=INK, linestyle=(0,(5,4)), lw=1.2, alpha=.7)
        if i>=4:
            ax.axvline(2.2, color=BLUE, linestyle=':', lw=1.4)
            ax.axvline(7.8, color=ORANGE, linestyle=':', lw=1.4)
    fig.text(.13, .965, 'How Stage 1 becomes a physically grounded skill timeline', fontsize=24, weight='bold', color=INK)
    fig.text(.13, .929, 'Worked example: pick up a mug, then place it on a table', fontsize=18, color=INK)
    fig.text(.13, .902, 'SYNTHETIC EXAMPLE  ·  120 frames at 10 Hz  ·  Stage 1 mocked; Stage 2 executed with the repository implementation', fontsize=11, color=MUTED)
    fig.text(.13, .055, 'Dashed black: refined skill boundary (4.4 s). Dotted blue/orange: VLA entries (2.2 s / 7.8 s).\n'
             'Intervals use frame bins [start/10, (end+1)/10). The last sample is at 11.9 s; the plotted recording ends at 12.0 s.\n'
             'Raised binary trace = Yes, lowered = No. MP = motion planner. Default rules-based entry selection is shown.', fontsize=11, color=MUTED, linespacing=1.6)
    fig.savefig(OUT/'stage1_stage2_timeline.png', dpi=170)
    fig.savefig(OUT/'stage1_stage2_timeline.svg')
    plt.close(fig)


if __name__ == '__main__':
    sig, res, claims, merged, refined = compute_example()
    # Check the key claims used by the figure against the algorithm output.
    s1, s2 = refined['skills']
    assert all(s['arm'] == 'left' and s['status'] == 'arm_corrected' for s in (s1, s2))
    assert (s1['end_frame'], s2['start_frame']) == (43, 44)
    assert [s['entry']['frame'] for s in (s1, s2)] == [22, 78]
    assert not res['right'].masks['contact'].any()
    covered = [f for s in (s1, s2) for p in s['phases']
               for f in range(p['start_frame'], p['end_frame'] + 1)]
    assert covered == list(range(120)), 'Phases must cover the trace exactly once.'
    # Save the actual algorithm output, not hand-written timeline labels.
    evidence = {'provenance': 'Synthetic tests/test_event_segment.py pick_place; mocked Stage 1; actual Stage 2',
                'frame_period_s': .1, 'stage1_claims': claims, 'stage1_merged': merged, 'stage2': refined,
                'primitives': {a: r.segments for a,r in res.items()},
                'holding_runs_left': es.runs(res['left'].masks['holding'])}
    (OUT/'example_output.json').write_text(json.dumps(evidence, indent=2, default=lambda x: x.tolist() if isinstance(x,np.ndarray) else int(x) if isinstance(x,np.integer) else float(x)))
    make_figure(sig, res, claims, merged, refined)
    print('Wrote PNG, SVG and exact Stage 2 output')

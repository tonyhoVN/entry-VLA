"""Render the evidence-reviewed comparison as a report table, CSV and editable SVG."""
from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
HEADERS=['Method','Tactile\nsensing','Gripper\nsignal','Camera / visual\nobservations','Robot motion /\ntorque cues','VLM in offline\ndecomposition','How boundaries / labels are obtained']
ROWS=[
 ['STACK [1]','NR','Yes\nwidth','Yes\nvideo','Yes\njoint torques','Yes\nvideo','Video-LM proposal + refinement,\nconditioned on proprioceptive cues'],
 ['AtomSkill [2]','NR','Yes\nstate changes','Yes\nobservations','NR','Yes\nsemantic labels','Gripper-change keyframes;\nVLM labels each segment'],
 ['InSight [3]','NR','Yes\ncommand changes','Yes\nvideo frames','Yes\nEE pose / motion','Yes\nvideo + motion','Primitive plan aligned to gripper / motion\ncues; local visual boundary refinement'],
 ['DeCo [4]','NR','Yes\nopen / close','—*','Yes\nvelocity keyframes','—*','Gripper interaction cycles define atomic\ntasks; near-zero velocity adds keyframes'],
 ['Decompose &\nRecompose [5]','NR','Yes\nstate changes','Yes\nkeyframe pairs','Yes\njoint velocities','Yes\nimage pairs','Gripper / stopping keyframes; VLM labels\nwith gripper-transition constraints'],
 ['Ours†','Yes\nreal runs','Yes\nwidth / command','Yes\nRGB; depth gap†','Yes\nTCP trajectory','Yes\nvideo','Semantic hypotheses + physical events;\nDP matching and within-skill phase refinement']
]
SOURCES=[
 dict(id=1,method='STACK',url='https://jiajunwu.com/papers/stack_icra.pdf',section='IV-A, Temporal segmentation'),
 dict(id=2,method='AtomSkill',url='https://arxiv.org/html/2512.18368v2#S3.SS1',section='III-A'),
 dict(id=3,method='InSight',url='https://arxiv.org/pdf/2606.24884v2',section='III-B; Appendix C-A'),
 dict(id=4,method='DeCo',url='https://arxiv.org/html/2505.00527v2#S3.SS2',section='III-A/III-B; III-C for inference VLM'),
 dict(id=5,method='Decompose and Recompose',url='https://arxiv.org/html/2605.01448v1#S3.SS2',section='3.2 Atomic Skill Collection')
]


def build():
    """Export the same reviewed cells to image, vector and spreadsheet-friendly formats."""
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
    fig,ax=plt.subplots(figsize=(20,8.6));fig.subplots_adjust(left=.025,right=.975,top=.97,bottom=.03);ax.axis('off')
    ax.text(0,.98,'Inputs used for demonstration decomposition',fontsize=25,weight='bold',color='#243747',va='top')
    ax.text(0,.915,'Scope: offline temporal boundaries and semantic segment labels — not policy inputs or test-time planning.',fontsize=13,color='#52616D',va='top')
    table=ax.table(cellText=ROWS,colLabels=HEADERS,colWidths=[.13,.07,.11,.13,.13,.15,.28],
                   cellLoc='left',colLoc='left',bbox=[0,.235,1,.62])
    table.auto_set_font_size(False);table.set_fontsize(12)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#BCC5CD');cell.set_linewidth(.65);cell.PAD=.10
        cell.set_text_props(color='#243747',va='center')
        if r==0:
            cell.set_facecolor('#E7EDF1');cell.set_text_props(weight='bold',fontsize=12)
        elif r==6:
            cell.set_facecolor('#EAF2F6');cell.set_text_props(weight='bold')
        else:cell.set_facecolor('white' if r%2 else '#F7F8F9')
    notes=[
      'Yes = explicitly used in the described decomposition pipeline. NR = not reported as a decomposition input; not evidence of impossibility.',
      '* DeCo uses RGB-D and a VLM in its wider framework, but its described offline decomposition is driven by gripper interactions / keyframes.',
      '† Ours: tactile is used in recorded real runs; depth gap is an optional geometry cue. Available contact takes priority; distance fills missing contact.',
      '“Motion / torque” is broader than motion alone: STACK explicitly provides joint torques. A VLM on image pairs is not necessarily a video model.',
      'Sources: [1] STACK IV-A · [2] AtomSkill v2 III-A · [3] InSight v2 III-B, App. C-A · [4] DeCo v2 III-A/B/C · [5] Decompose & Recompose v1 §3.2.'
    ]
    for i,note in enumerate(notes):ax.text(0,.185-i*.035,note,fontsize=11,color='#52616D',va='top')
    fig.savefig(OUT/'decomposition_comparison.png',dpi=180)
    fig.savefig(OUT/'decomposition_comparison.svg');plt.close(fig)
    with (OUT/'decomposition_comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow([x.replace('\n',' ') for x in HEADERS]);writer.writerows([[x.replace('\n',' ') for x in row] for row in ROWS])
    (OUT/'sources.json').write_text(json.dumps(SOURCES,indent=2))
    # A compact LaTeX variant retains the same scope and uncertainty convention.
    latex=r'''% Requires \usepackage{booktabs,tabularx,array}; replace source numbers with your BibTeX citations.
\begin{table*}[t]
\centering\small
\caption{Inputs used for offline demonstration decomposition (boundary detection and semantic labeling). NR: not reported as a decomposition input.}
\label{tab:decomposition-inputs}
\begin{tabularx}{\textwidth}{@{}lccXXXX@{}}
\toprule
Method & Tactile & Gripper & Visual input & Motion / torque & Offline VLM & Decomposition mechanism \\
\midrule
STACK [1] & NR & Yes & Video & Joint torques & Video & Proposal and refinement with proprioceptive cues \\
AtomSkill [2] & NR & Yes & Observations & NR & Semantic labels & Gripper-change boundaries; VLM annotation \\
InSight [3] & NR & Yes & Video & EE motion & Video + motion & Primitive-plan alignment; local refinement \\
DeCo [4] & NR & Yes & --$^*$ & Joint velocity & --$^*$ & Gripper cycles; velocity keyframes \\
Decompose \& Recompose [5] & NR & Yes & Keyframe pairs & Joint velocity & Image pairs & Keyframes; gripper-constrained labels \\
\textbf{Ours}$^\dagger$ & Yes & Yes & RGB; depth gap & TCP motion & Video & Physical events; DP; within-skill phases \\
\bottomrule
\end{tabularx}
\par\raggedright\footnotesize
$^*$DeCo uses vision and a VLM elsewhere, including inference-time planning; these are not credited as offline decomposition inputs.\\
$^\dagger$Tactile is used in real recordings; depth gap is optional. Contact has priority over distance fallback. NR does not mean the modality cannot be used.
\end{table*}
'''
    (OUT/'decomposition_comparison.tex').write_text(latex)
    print('Wrote PNG, SVG, CSV, LaTeX and source manifest.')


if __name__=='__main__':build()

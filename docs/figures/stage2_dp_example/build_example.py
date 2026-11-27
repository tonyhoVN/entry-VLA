"""Synthetic multi-skill DP explanation, using the repository's actual matcher and cost."""
from pathlib import Path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/'src'))
from entry_vla.perception.skill_decompose import match_skills, skill_units, _cost
OUT = Path(__file__).resolve().parent
INK, BLUE, GREEN, RED, GRAY = '#243747', '#285A86', '#39786A', '#A34C45', '#E7EBEE'


def example():
    """Build noisy semantic timing hypotheses and physically detected event candidates."""
    specs = [('open','contact','drawer','left',70,90),
             ('pick_up','grasp','mug','left',35,50),
             ('insert','place','mug','left',51,65),
             ('press','contact','button','right',45,55),
             ('close','contact','drawer','left',70,90)]
    skills = []
    for i,(skill,kind,obj,arm,s,e) in enumerate(specs):
        skills.append(dict(id=f'S{i+1}',order=i+1,skill=skill,kind=kind,object=obj,
                           target='drawer' if skill=='insert' else None,arm=arm,
                           claims={arm:dict(start_frame=s,end_frame=e)}))
    events = [dict(kind=k,arm=a,object=o,s=s,e=e,iid=iid)
              for k,a,o,s,e,iid in [('contact','left','drawer',10,30,'left:0'),
                                  ('grasp','left','mug',40,50,'left:1'),
                                  ('place','left','mug',60,65,'left:1'),
                                  ('contact','right','button',45,55,'right:0'),
                                  ('contact','left','drawer',70,90,'left:2')]]
    actors = {s['id']:s['object'] for s in skills}
    matches, roles = match_skills(skills, events, 120, actor_of=actors)
    # Verify both the global solution and the numeric costs printed in the illustration.
    assert matches == [0,1,2,3,4], (matches, roles)
    assert not roles.get('_second_pass'), 'Example must illustrate the ordered DP, without recovery.'
    costs = [[_cost(s,e,120,60,60,30,200,30,actors[s['id']])
              if s['kind']==e['kind'] else None for e in events] for s in skills]
    assert costs[0][0] == 90 and costs[0][4] == 0
    assert sum(costs[i][j] for i,j in enumerate(matches)) == 90
    return skills,events,matches,costs,list(skill_units(skills))


def draw(skills, events, matches, costs, units):
    """Show raw hypotheses, candidate costs, and two DP histories converging on one state."""
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none'})
    fig=plt.figure(figsize=(18,15),facecolor='white')
    gs=fig.add_gridspec(3,2,left=.14,right=.96,top=.85,bottom=.10,
                        height_ratios=[1.2,1.0,1.3],width_ratios=[1.2,1.0],hspace=.45,wspace=.28)
    ax=fig.add_subplot(gs[0,:])
    fig.text(.14,.963,'Stage 2 DP: choose the best complete explanation',fontsize=25,weight='bold',color=INK)
    fig.text(.14,.930,'Open drawer → pick mug → insert mug → press button → close drawer',fontsize=16,color=INK)
    fig.text(.14,.901,'SYNTHETIC EXAMPLE · 120 frames · costs and final assignment checked against actual match_skills() · no support signal S',fontsize=10,color=INK)

    # The shared frame axis makes the late false claim and parallel right-arm event visible.
    for i,s in enumerate(skills):
        c=next(iter(s['claims'].values())); y=7-i
        ax.broken_barh([(c['start_frame'],c['end_frame']-c['start_frame']+1)],(y-.32,.64),
                       facecolor=RED if i==0 else GRAY,edgecolor='white')
        ax.text(c['start_frame']+.5*(c['end_frame']-c['start_frame']+1),y,s['id'],ha='center',va='center',fontsize=10,
                color='white' if i==0 else INK)
        ax.text(-2,y,f"Stage 1 {s['id']}: {s['skill']}",ha='right',va='center',fontsize=10,color=INK)
    for j,e in enumerate(events):
        y=1.5 if e['arm']=='left' else .3
        ax.broken_barh([(e['s'],e['e']-e['s']+1)],(y-.35,.7),facecolor=BLUE if e['arm']=='left' else GREEN,edgecolor='white')
        ax.text((e['s']+e['e']+1)/2,y,f"E{j+1}\n{e['kind']}",ha='center',va='center',fontsize=9,color='white')
    ax.text(-2,1.5,'Physical events: left',ha='right',va='center',fontsize=10,color=INK)
    ax.text(-2,.3,'Physical events: right',ha='right',va='center',fontsize=10,color=INK)
    ax.axhline(2.3,color='#BAC4CA',lw=.8)
    ax.set(xlim=(0,120),ylim=(-.4,7.8),xlabel='Frame index (inclusive event bounds)')
    ax.set_xticks(range(0,121,10));ax.set_yticks([]);ax.grid(axis='x',alpha=.15)
    ax.set_title('1. Inputs: noisy Stage 1 timing and physical event candidates',loc='left',fontsize=15,weight='bold',pad=12,color=INK)
    for sp in ax.spines.values():sp.set_visible(False)

    # Only same-family events are eligible; actual arm/object penalties remain in the displayed matrix.
    ax=fig.add_subplot(gs[1,0]); mat=np.array([[np.nan if v is None else v for v in row] for row in costs])
    ax.imshow(np.ma.masked_invalid(mat),cmap='Blues',vmin=0,vmax=400,aspect='auto')
    for i,row in enumerate(costs):
        for j,v in enumerate(row):
            ax.text(j,i,'×' if v is None else str(int(v)),ha='center',va='center',fontsize=13,
                    color='white' if v is not None and v>=240 else INK)
    for i,j in enumerate(matches):
        ax.add_patch(plt.Rectangle((j-.46,i-.44),.92,.88,fill=False,ec=GREEN,lw=3))
    ax.set_xticks(range(5),[f'E{j+1}' for j in range(5)])
    ax.set_yticks(range(5),[f"{s['id']} {s['skill']}" for s in skills],fontsize=10)
    ax.set_xlabel('Physical event candidate');ax.set_ylabel('Planned skill')
    ax.set_title('2. Local matching cost (lower is better)',loc='left',fontsize=15,weight='bold',pad=12,color=INK)
    ax.text(0,-.30,'× = incompatible family. Green outline = final DP match.\nUnits: frame-based heuristic cost; not a probability.',transform=ax.transAxes,fontsize=10,color=INK)
    for sp in ax.spines.values():sp.set_visible(False)

    ax=fig.add_subplot(gs[1,1]);ax.axis('off')
    ax.text(0,1,'3. Build matching units',fontsize=15,weight='bold',color=INK,va='top')
    lines=[('U1 = [S1 open]','One left-arm contact event.'),
           ('U2 = [S2 pick_up, S3 insert]','Grasp + place must share one interaction ID.\nE2 and E3 share left:1; reserve left frames 40–65.'),
           ('U3 = [S4 press]','Right-arm event E4 can overlap left-arm U2.'),
           ('U4 = [S5 close]','Another left-arm contact event, after U2.')]
    for n,(title,body) in enumerate(lines):
        y=.82-n*.23;ax.text(0,y,title,fontsize=12,weight='bold',color=INK,va='top')
        ax.text(0,y-.075,body,fontsize=11,color=INK,va='top',linespacing=1.4)

    # Two histories reach exactly the same final state: retain the one with lower cumulative cost.
    ax=fig.add_subplot(gs[2,:]);ax.axis('off');ax.set_xlim(-.5,4.5);ax.set_ylim(-.8,2.3)
    ax.text(-.5,2.25,'4. DP keeps alternative histories until the complete assignment is scored',fontsize=15,weight='bold',color=INK)
    labels=['Start','After U1: open','After U2: pick + insert','After U3: press','After U4: close']
    good=[('(-1, −1)','cost 0'),('(30, −1)','cost 90'),('(65, −1)','cost 90'),('(65, 55)','cost 90'),('(90, 55)','cost 90')]
    bad=[('',''),('(90, −1)','cost 0'),('(90, −1)','cost 300'),('(90, 55)','cost 300'),('(90, 55)','cost 450')]
    for x,label in enumerate(labels):ax.text(x,1.91,label,ha='center',fontsize=11,weight='bold',color=INK)
    for row,y,color in [(good,1.3,GREEN),(bad,.05,RED)]:
        for x,(state,cost) in enumerate(row):
            if not state:continue
            ax.text(x,y,state+'\n'+cost,ha='center',va='center',fontsize=12,color=color,
                    bbox=dict(boxstyle='round,pad=.5',fc='white',ec=color,lw=1.5))
            if x:
                prev_y=1.3 if row is good or x==1 else .05
                ax.add_patch(FancyArrowPatch((x-1+.23,prev_y),(x-.24,y),arrowstyle='->',mutation_scale=13,color=color,lw=1.6))
    annotations=[(1,1.66,'Choose earlier E1 (+90)',GREEN),(2,1.66,'Use E2 + E3 (+0)',GREEN),
                 (3,1.66,'Use right E4 (+0)',GREEN),(4,1.66,'Use E5 (+0)',GREEN),
                 (1,-.33,'Tempting late E5 (+0)',RED),(2,-.33,'Cannot go back: skip 2 × 150',RED),
                 (3,-.33,'Use right E4 (+0)',RED),(4,-.33,'Cannot reuse E5: skip 150',RED)]
    for x,y,label,color in annotations:ax.text(x,y,label,ha='center',fontsize=10,color=color)
    ax.text(-.45,-.72,'State = (last used LEFT frame, last used RIGHT frame). Same final state: keep cost 90, discard cost 450.',fontsize=12,color=INK)
    fig.text(.14,.045,'Outcome: S1→E1, S2→E2, S3→E3, S4→E4, S5→E5. The right-arm press overlaps the mug interaction.\nSynthetic candidate events and coarse claims; actual matcher and cost function. Object identities are assumed resolved for this example.\nDP assigns events. Later Stage 2 logic refines skill boundaries, execution phases and entry poses; those are not DP decisions.',fontsize=10,color=INK,linespacing=1.5)
    fig.savefig(OUT/'stage2_dp_multitask.png',dpi=160)
    fig.savefig(OUT/'stage2_dp_multitask.svg')
    plt.close(fig)


if __name__=='__main__':
    skills,events,matches,costs,units=example()
    (OUT/'example_output.json').write_text(json.dumps(dict(provenance='Synthetic inputs; actual repository matcher and costs',
        num_frames=120,skills=skills,events=events,units=units,costs=costs,matches=matches,dp_cost=90,greedy_path_cost=450),indent=2))
    draw(skills,events,matches,costs,units)
    print('Verified actual match_skills assignment and costs; wrote PNG, SVG, JSON.')

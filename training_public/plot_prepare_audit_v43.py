# SPDX-License-Identifier: Apache-2.0
"""Visualize measured native PREPARE gate trajectories, no interpolation."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from training_public.terrain_prepare_recovery_v43 import ROOT,read
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=ROOT/'evidence/prepare_recovery_v43');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    selected=(40000,40424,40480)
    rows={r['seed']:r for r in read(a.data,'diagnostic','v40')}
    plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'go2-v43'})
    fig,ax=plt.subplots(3,3,figsize=(11,8),layout='constrained')
    for i,seed in enumerate(selected):
        r=rows[seed];s=r['second_controller']['foot_skill'];audit=s['prepare_audit'];t=np.array([q['control'] for q in audit])*0.02;v=[q['values'] for q in audit];loads=np.array([q['loads'] for q in audit]);leg=s['onset']['selected_leg']
        for j in range(4):ax[i,0].plot(t,loads[:,j],label=('selected ' if j==leg else '')+str(j),ls='--' if j==leg else '-')
        ax[i,0].axhline(5,c='k',lw=.8,ls=':');ax[i,0].set_ylabel(f'{seed}  {r["domain"]}\nFoot load (N)')
        ax[i,0].legend(fontsize=7,ncol=2)
        ax[i,1].plot(t,[q['nonfoot'] for q in v],c='#c44e52');ax[i,1].axhline(12,c='k',ls=':',lw=.8);ax[i,1].set_ylabel('Nonfoot load (N)')
        ax[i,2].plot(t,[q['upright'] for q in v],c='#4c72b0',label='upright');ax[i,2].axhline(.86,c='#4c72b0',ls=':',lw=.8)
        b=ax[i,2].twinx();b.plot(t,[min(q['outer'],q['inner']) for q in v],c='#dd8452',label='margin');b.axhline(.04,c='#dd8452',ls=':',lw=.8);b.set_ylabel('Margin (m)',color='#dd8452')
        ax[i,2].set_ylabel('Upright',color='#4c72b0');ax[i,2].set_title(s['status'],fontsize=9)
        for j in range(3):ax[i,j].set_xlabel('PREPARE time (s)');ax[i,j].grid(alpha=.15)
    fig.suptitle('Native PREPARE: load recovery and independent hard guards',fontsize=14)
    fig.savefig(a.out,metadata={'Date':None})
    if a.out.suffix=='.svg':
        a.out.write_text('\n'.join(line.rstrip() for line in a.out.read_text().splitlines())+'\n')
if __name__=='__main__':main()

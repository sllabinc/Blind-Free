# -*- coding: utf-8 -*-
"""leo_pass_metrics.py — passes_*_3d.csv -> metric A (interruption ratio by maximum altitude), B (per object), interruption time and link-weighted loss
Usage: python leo_pass_metrics.py passes_lat+37.32_2026-11-23_3d.csv --out .
Interruption = the required axis rate exceeds the limit L above 15 deg altitude. az: Alt-Az azimuth axis, ha: equatorial polar axis, t1: AADD axis 1.
Interruption time = lag model (the axis follows at L until it catches up; re-acquisition time excluded). Link weight = integral of 1/R^2."""
import argparse, os, numpy as np, pandas as pd
LIMS = (5, 10, 20, 50); AX = (('Alt-Az', 'az'), ('Equatorial', 'ha'), ('AADD', 't1'))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--out', default='.'); a = ap.parse_args()
    d = pd.read_csv(a.csv); base = os.path.basename(a.csv)[7:-4]
    for L in LIMS:
        d[f'out_t1_{L}'] = 0.0; d[f'wl_t1_{L}'] = 0.0
    sets = {'all': d, 'excl. Starlink': d[d.starlink == 0]}
    bins = [15, 30, 45, 60, 70, 80, 85, 88, 90.01]; rowsA, rowsB, rowsP = [], [], []
    for sn, df in sets.items():
        df = df.assign(b=pd.cut(df.elmax, bins, right=False)); Wt = df.W_arc.sum()
        for mount, nm in AX:
            for L in LIMS:
                blk = df[f'{nm}max_15'] > L; g = df[blk]
                rowsP.append(dict(set=sn, mount=mount, limit=L, N_pass=len(df), pct_pass=100*blk.mean(),
                                  outage_med_s=g[f'out_{nm}_{L}'].median() if len(g) else 0, outage_p90_s=g[f'out_{nm}_{L}'].quantile(.9) if len(g) else 0,
                                  link_loss_per_blocked_pass_med_pct=100*(g[f'wl_{nm}_{L}']/g.W_arc).median() if len(g) else 0,
                                  link_loss_aggregate_pct=100*df[f'wl_{nm}_{L}'].sum()/Wt))
                for b, gb in df.groupby('b', observed=True):
                    rowsA.append(dict(set=sn, mount=mount, limit=L, elmax_bin=str(b), N_pass=len(gb), pct_blocked=100*(gb[f'{nm}max_15'] > L).mean(), link_share_pct=100*gb.W_arc.sum()/Wt))
                o = df.assign(k=blk).groupby('obj').agg(n=('k', 'size'), nb=('k', 'sum'))
                rowsB.append(dict(set=sn, mount=mount, limit=L, N_obj=len(o), passes_per_obj_med=o.n.median(),
                                  pct_obj_any_blocked=100*(o.nb > 0).mean(), pct_obj_all_blocked=100*(o.nb == o.n).mean()))
    P, A, B = pd.DataFrame(rowsP), pd.DataFrame(rowsA), pd.DataFrame(rowsB)
    for nm, T in (('pass', P), ('A_elmax', A), ('B_object', B)): T.to_csv(os.path.join(a.out, f'metrics_{nm}_{base}.csv'), index=False, float_format='%.3f', encoding='utf-8-sig')
    pd.set_option('display.width', 250); print(P.round(2).to_string()); print(B.round(2).to_string())
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2)); col = {'Alt-Az': '#c0392b', 'Equatorial': '#1f618d', 'AADD': '#1e8449'}
    df = d; eb = np.arange(15, 90.1, 2.5); cen = 0.5*(eb[1:]+eb[:-1]); idx = np.clip(np.digitize(df.elmax, eb)-1, 0, len(cen)-1)
    for mount, nm in AX:
        for L, ls in ((5, ':'), (10, '-'), (20, '--')):
            y = [100*(df[f'{nm}max_15'][idx == i] > L).mean() for i in range(len(cen))]
            axs[0].plot(cen, y, ls, color=col[mount], lw=1.8 if L == 10 else 1.0, label=f'{mount}, {L}°/s')
    axs[0].set_xlabel('Maximum elevation of pass (deg)'); axs[0].set_ylabel('Passes interrupted (%)'); axs[0].set_xlim(15, 90); axs[0].set_ylim(-2, 102)
    axs[0].legend(fontsize=7, ncol=3, loc='upper center'); axs[0].grid(alpha=0.3); axs[0].set_title(f'(a) by pass elevation, N = {len(df):,} passes', fontsize=10)
    Ba = B[B.set == 'all']; x = np.arange(len(LIMS)); w = 0.27
    for j, (mount, _) in enumerate(AX):
        v = Ba[Ba.mount == mount].pct_obj_any_blocked.values; axs[1].bar(x+(j-1)*w, v, w, color=col[mount], label=mount, edgecolor='k', lw=0.5)
        for xi, vi in zip(x+(j-1)*w, v): axs[1].text(xi, vi+1, f'{vi:.1f}', ha='center', fontsize=8)
    axs[1].set_xticks(x); axs[1].set_xticklabels([f'{L}°/s' for L in LIMS]); axs[1].set_xlabel('Axis rate limit'); axs[1].set_ylabel('Objects with ≥ 1 interrupted pass in 3 days (%)')
    axs[1].set_ylim(0, 70); axs[1].legend(fontsize=8); axs[1].grid(axis='y', alpha=0.3); axs[1].set_title(f'(b) by object, N = {int(Ba.N_obj.iloc[0]):,} objects', fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, f'Fig_pass_metrics_{base}.png'), dpi=300)
if __name__ == '__main__': main()

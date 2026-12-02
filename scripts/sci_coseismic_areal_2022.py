#!/usr/bin/env python
"""(2026-12-01, user: 'ok try that') Coseismic surface areal strain of the 2022 M6.4 from Shelly et al. (2024) slip models.
Uses the reviewed mesh/cutde code of scripts/sci_fd_stress.py (3 vertical segments from the FSP, Gaussian-smoothed slip,
moment-preserving; half-space, nu 0.25). Areal strain = e_EE + e_NN at 50 m depth (just below the free surface).
Models: depth-constrained (preferred) and unconstrained.
Check against data: GNSS coseismic offsets from the same data release (gps_data -> gps_data_coseismic.txt) turned into
areal strain on our Delaunay triangles (same triangles as scripts/sci_gnss_areal_strain.py), observed vs predicted.
Outputs data/sci/ferndale_stress/coseismic_areal_2022.csv (stations), figures/coseismic_areal_2022.png."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import SymLogNorm  # noqa: E402

R0 = '/home/seismic/LFE'
sys.argv = sys.argv[:1] + ['8']
sys.path.insert(0, f'{R0}/scripts')
import sci_fd_stress as FS  # noqa: E402
HS = FS.HS
KX, KY, EPI = FS.KX, FS.KY, FS.EPI


def en(lat, lon):
    return (np.asarray(lon) - EPI[1]) * KX, (np.asarray(lat) - EPI[0]) * KY


def model(m):
    a, zs, ends, SS, DS = FS.build(m)
    tris, ss, ds, su, info = FS.mesh(zs, ends, SS, DS, h=0.8, smooth='gauss')
    return tris, FS.slips_cutde(tris, ss, ds, su), info, ends


def areal(tris, sl, e, n, z=-0.05):
    obs = np.ascontiguousarray(np.c_[e, n, np.full(len(e), z)] * 1e3)
    out = []
    for c in np.array_split(np.arange(len(obs)), max(1, len(obs) // 500)):
        s = HS.strain_free(np.ascontiguousarray(obs[c]), tris, sl, FS.NU)
        out.append(s[:, 0] + s[:, 1])
    return np.concatenate(out)


def disp(tris, sl, e, n):
    obs = np.ascontiguousarray(np.c_[e, n, np.zeros(len(e))] * 1e3)
    return HS.disp_free(obs, tris, sl, FS.NU)


LO, LA = np.linspace(-124.75, -123.45, 131), np.linspace(40.05, 41.05, 101)
GLO, GLA = np.meshgrid(LO, LA)
ge, gn = en(GLA.ravel(), GLO.ravel())
GPS = pd.read_csv(f'{R0}/data/faults/ffm/shelly2024/gps_data_coseismic.txt', sep=r'\s+', skiprows=2, header=None,
                  names=['sta', 'lon', 'lat', 'de', 'dn', 'du', 'sde', 'sdn', 'sdu'])
TRI = pd.read_csv(f'{R0}/data/sci/gnss/areal_strain_triangles.csv.gz', nrows=1, index_col=0).columns.tolist()
ST = pd.read_csv(f'{R0}/data/sci/repeater_stations/final_stations.csv')
ST = ST[(ST.lat.between(40.05, 41.05)) & (ST.lon.between(-124.75, -123.45))].drop_duplicates('station')

res = {}
for m in ['Model_Depth_Constrained', 'Model_Unconstrained']:
    tris, sl, info, ends = model(m)
    print(m, 'ntri', info['ntri'], 'moment %.3g N m (Mw %.2f)' % (info['M_cell'], (np.log10(info['M_cell']) - 9.1) / 1.5), flush=True)
    A = areal(tris, sl, ge, gn).reshape(GLA.shape)
    se, sn = en(ST.lat.values, ST.lon.values)
    a_st = areal(tris, sl, se, sn)
    # predicted and observed triangle areal strain from station displacements
    g = GPS.set_index('sta')
    rows = []
    for k in TRI:
        v = k.split('-')
        if not all(s in g.index for s in v):
            continue
        e3, n3 = en(g.loc[v, 'lat'].values, g.loc[v, 'lon'].values)
        P = np.c_[e3, n3] * 1e3
        Ai = np.linalg.inv(np.c_[np.ones(3), P - P.mean(0)])
        d = disp(tris, sl, e3, n3)
        pred = (Ai @ d[:, 0])[1] + (Ai @ d[:, 1])[2]
        obs = (Ai @ g.loc[v, 'de'].values)[1] + (Ai @ g.loc[v, 'dn'].values)[2]
        sig = np.sqrt(np.sum((Ai[1] * g.loc[v, 'sde'].values) ** 2) + np.sum((Ai[2] * g.loc[v, 'sdn'].values) ** 2))
        rows.append(dict(tri=k, pred=pred * 1e9, obs=obs * 1e9, sig=sig * 1e9, ce=e3.mean(), cn=n3.mean(), P=P / 1e3))
    res[m] = dict(A=A, a_st=a_st, tri=pd.DataFrame(rows), ends=ends)

T = res['Model_Depth_Constrained']['tri']
print('\ntriangle areal strain, coseismic (nanostrain): observed (Shelly GNSS offsets) vs predicted (depth-constrained / unconstrained)')
for i, r in T.iterrows():
    print(f"  {r.tri:16s} obs {r.obs:+7.0f} ± {r.sig:4.0f}   pred {r.pred:+7.0f} / {res['Model_Unconstrained']['tri'].pred[i]:+7.0f}")
out = ST[['station', 'lat', 'lon']].copy()
out['areal_dc_nstrain'] = res['Model_Depth_Constrained']['a_st'] * 1e9
out['areal_unc_nstrain'] = res['Model_Unconstrained']['a_st'] * 1e9
out.to_csv(f'{R0}/data/sci/ferndale_stress/coseismic_areal_2022.csv', index=False)
print('\nseismic stations (dv/v), predicted coseismic areal strain (nanostrain), depth-constrained / unconstrained:')
print(out.sort_values('areal_dc_nstrain').round(0).to_string(index=False))

coast = pd.read_csv(f'{R0}/data/maps/coast_ne10m_mtj.csv')
fig, axs = plt.subplots(1, 3, figsize=(20, 7.2), gridspec_kw=dict(width_ratios=[1, 1, 0.8], wspace=0.22))
norm = SymLogNorm(linthresh=30, vmin=-3000, vmax=3000, base=10)
cmap = plt.get_cmap('RdBu_r')
for ax, m, ttl in ((axs[0], 'Model_Depth_Constrained', '(a) Depth-constrained slip (Shelly preferred, slip ≥ 15 km)'),
                   (axs[1], 'Model_Unconstrained', '(b) Unconstrained slip (slip up to ~5 km)')):
    A = res[m]['A'] * 1e9
    pc = ax.pcolormesh(GLO, GLA, A, cmap=cmap, norm=norm, shading='auto')
    ax.contour(GLO, GLA, A, levels=[-1000, -100, 100, 1000], colors='k', linewidths=0.4, alpha=0.5)
    for _, gg in coast.groupby('seg'):
        ax.plot(gg.lon, gg.lat, color='k', lw=0.9)
    for p0, p1, u, nx, stk in res[m]['ends']:
        la0, lo0 = EPI[0] + p0[1] / KY, EPI[1] + p0[0] / KX
        la1, lo1 = EPI[0] + p1[1] / KY, EPI[1] + p1[0] / KX
        ax.plot([lo0, lo1], [la0, la1], color='#333', lw=2.5)
    ax.plot(GPS.lon, GPS.lat, '^', color='w', mec='k', ms=6)
    ax.plot(ST.lon, ST.lat, 'v', color='#ffd92f', mec='k', ms=7)
    ax.plot(-124.086, 40.586, '*', color='#5e3c99', ms=14, mec='k'); ax.plot(EPI[1], EPI[0], '*', color='#d95f02', ms=16, mec='k')  # noqa: E702
    ax.set_xlim(LO[0], LO[-1]); ax.set_ylim(LA[0], LA[-1]); ax.set_aspect(1 / np.cos(np.radians(40.5)))  # noqa: E702
    ax.set_title(ttl, loc='left', fontsize=11)
cb = fig.colorbar(pc, ax=axs[:2], orientation='horizontal', fraction=0.05, pad=0.08, shrink=0.6,
                  ticks=[-3000, -1000, -300, -100, -30, 0, 30, 100, 300, 1000, 3000])
cb.ax.set_xticklabels(['−3000', '−1000', '−300', '−100', '−30', '0', '30', '100', '300', '1000', '3000'], fontsize=8)
cb.set_label('coseismic areal strain at the surface (nanostrain; red = expansion, blue = contraction)')
axs[0].plot([], [], '^', color='w', mec='k', label='GNSS'); axs[0].plot([], [], 'v', color='#ffd92f', mec='k', label='seismic stations (dv/v)')  # noqa: E702
axs[0].plot([], [], color='#333', lw=2.5, label='fault segments (surface projection)')
axs[0].legend(loc='lower left', fontsize=8.5)
ax = axs[2]
U_ = res['Model_Unconstrained']['tri']
h161 = T.tri.str.contains('P161')
ax.errorbar(T.pred[~h161], T.obs[~h161], yerr=T.sig[~h161], fmt='o', color='#d95f02', ms=6, capsize=2, label='depth-constrained')
ax.errorbar(T.pred[h161], T.obs[h161], yerr=T.sig[h161], fmt='o', mfc='w', color='#d95f02', ms=6, capsize=2,
            label='depth-constrained, triangles with P161')
ax.plot(U_.pred, U_.obs, 's', mfc='none', mec='#1b9e77', ms=7, label='unconstrained')
lim = max(T.obs.abs().max() + T.sig.max(), T.pred.abs().max(), U_.pred.abs().max()) * 1.1
ax.plot([-lim, lim], [-lim, lim], 'k--', lw=0.8); ax.axhline(0, color='0.6', lw=0.5); ax.axvline(0, color='0.6', lw=0.5)  # noqa: E702
ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')                                    # noqa: E702
ax.set_xlabel('predicted areal strain (nanostrain)'); ax.set_ylabel('observed from GNSS offsets (nanostrain)')  # noqa: E702
ax.set_title('(c) GNSS triangles: observed vs predicted', loc='left', fontsize=11)
ax.legend(loc='upper left', fontsize=8)
ax.text(0.98, 0.03, 'P161: 3 cm offset that Shelly\'s model\ncannot fit (their Fig. 3)', transform=ax.transAxes, ha='right', fontsize=8, color='0.3')
fig.suptitle('Coseismic surface areal strain of the 2022 M6.4 from Shelly et al. (2024) slip models', fontsize=14, fontweight='bold', y=0.98)
fig.savefig(f'{R0}/figures/coseismic_areal_2022.png', dpi=160, bbox_inches='tight')

"""Minimal shapefile (PolyLine) + DBF reader for the USGS Qfaults 2020 database; clips to the MTJ box and writes
data/faults/qfaults_mtj.csv (one row per vertex: fid, part, lon, lat + attributes). Usage: read_qfaults.py <shp-basename> <out.csv>"""
import sys, struct, numpy as np, pandas as pd
base, out = sys.argv[1], sys.argv[2]; BOX = (-126.5, -122.5, 39.0, 42.0)
def dbf(fn):
    b = open(fn, 'rb').read(); n, hl, rl = struct.unpack('<IHH', b[4:12]); fl = []; p = 32
    while b[p] != 0x0D:
        nm = b[p:p + 11].split(b'\0')[0].decode('latin1'); fl.append((nm, chr(b[p + 11]), b[p + 16])); p += 32
    rows = []
    for i in range(n):
        r = b[hl + i * rl: hl + (i + 1) * rl]; q = 1; d = {}
        for nm, t, ln in fl: d[nm] = r[q:q + ln].decode('latin1', 'replace').strip(); q += ln
        rows.append(d)
    return pd.DataFrame(rows)
A = dbf(base + '.dbf'); b = open(base + '.shp', 'rb').read(); p = 100; recs = []; i = 0
while p < len(b):
    num, ln = struct.unpack('>II', b[p:p + 8]); st = struct.unpack('<i', b[p + 8:p + 12])[0]; q = p + 12
    if st in (3, 13, 23, 5, 15, 25):
        bb = struct.unpack('<4d', b[q:q + 32]); npart, npt = struct.unpack('<ii', b[q + 32:q + 40]); q += 40
        parts = np.frombuffer(b, '<i4', npart, q); q += 4 * npart; pts = np.frombuffer(b, '<f8', 2 * npt, q).reshape(-1, 2)
        if bb[2] >= BOX[0] and bb[0] <= BOX[1] and bb[3] >= BOX[2] and bb[1] <= BOX[3]:
            for k in range(npart):
                s = pts[parts[k]: parts[k + 1] if k + 1 < npart else npt]
                recs.append(pd.DataFrame({'fid': i, 'part': k, 'lon': s[:, 0], 'lat': s[:, 1]}))
    p += 8 + 2 * ln; i += 1
V = pd.concat(recs); V = V.merge(A, left_on='fid', right_index=True); V.to_csv(out, index=False)
print(len(A), 'features;', V.fid.nunique(), 'in box;', list(A.columns))

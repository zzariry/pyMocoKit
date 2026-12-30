"""Physical slice position of each table SLC from the .seq itself: z = f_RF / G_ss (pypulseq units Hz and Hz/m).

For each excitation RF (use 'excitation') owning ADCs: the RF frequency offset, the slice-select gradient of that block
(the channel carrying a trapezoid during the RF; amplitude at the RF centre, sign kept) and the SLC/SET labels of the ADCs
that follow it. For MB the imaging RF is a multiband pulse (one offset per group); the SBRef (SET=1) single-band RFs give
one offset per slice, so z per SLC is taken from SET=1 when present, else from SET=0.

Usage  : python slice_z_from_seq.py -o OUT_DIR sequence.seq [...]      (needs pypulseq 1.5)
Outputs: OUT_DIR/<seqstem>_slicez.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

try:
    import pypulseq as pp
except ImportError:
    raise SystemExit('pypulseq is needed to read .seq files: pip install "pypulseq>=1.5,<1.6"')


def grad_at(g, t):
    """amplitude (Hz/m) of a pypulseq gradient event at block time t."""
    if g is None:
        return 0.0
    if g.type == 'trap':
        t0 = g.delay + g.rise_time
        if t0 <= t <= t0 + g.flat_time:
            return float(g.amplitude)
        return np.nan  # RF centre not on the flat top
    return float(np.interp(t, g.delay + g.tt, g.waveform))


def slice_z(p):
    s = pp.Sequence()
    s.read(str(p))
    labels = s.evaluate_labels(evolution='adc')
    n_adc = len(next(iter(labels.values()), []))
    labels = {k: labels.get(k, np.zeros(n_adc, int)) for k in ('SET', 'SLC', 'NOISE')}      # a label that is not used is 0
    res = {}   # (set, slc) -> list of (f, G, axis)
    cur = None
    ia = 0
    for bi in s.block_events:
        b = s.get_block(bi)
        if b.rf is not None and getattr(b.rf, 'use', 'excitation') in ('excitation', 'e', 'undefined', 'u'):
            tc = b.rf.delay + b.rf.center if hasattr(b.rf, 'center') else b.rf.delay + b.rf.t[-1] / 2
            gs = {ax: grad_at(getattr(b, 'g' + ax), tc) for ax in 'xyz'}
            ax = max(gs, key=lambda a: abs(np.nan_to_num(gs[a])))
            cur = dict(block=bi, f=float(b.rf.freq_offset), G=gs[ax], axis=ax, Gall=gs, used=False)
        if b.adc is not None:
            if cur is not None and not cur['used'] and labels['NOISE'][ia] == 0:
                key = (int(labels['SET'][ia]), int(labels['SLC'][ia]))
                res.setdefault(key, set()).add((round(cur['f'], 3), round(cur['G'], 3), cur['axis']))
                cur['used'] = True
            ia += 1
    out = dict(seq=p.name, entries=[])
    for (st, sl), v in sorted(res.items()):
        for f, G, ax in sorted(v):
            out['entries'].append(dict(SET=st, SLC=sl, f_Hz=f, G_Hz_per_m=G, axis=ax, z_mm=1e3 * f / G))
    sets = sorted({e['SET'] for e in out['entries']})
    use = 1 if 1 in sets else 0
    zs = {}
    for e in out['entries']:
        if e['SET'] == use:
            zs.setdefault(e['SLC'], []).append(e['z_mm'])
    out['z_by_SLC_from_SET'] = use
    out['z_mm_by_SLC'] = {int(k): float(np.mean(v)) for k, v in sorted(zs.items())}
    out['z_spread_mm_by_SLC'] = {int(k): float(np.ptp(v)) for k, v in sorted(zs.items())}
    out['slice_positions_definition_mm'] = [1e3 * x for x in np.atleast_1d(s.definitions.get('SlicePositions', []))]
    return out


def main():
    p = argparse.ArgumentParser(description="Slice positions (mm) of Pulseq .seq files")
    p.add_argument("seq", nargs="+", type=Path)
    p.add_argument("-o", dest="out_dir", type=Path, required=True)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for f in a.seq:
        o = slice_z(f)
        (a.out_dir / f'{f.stem}_slicez.json').write_text(json.dumps(o, indent=1))
        print(f.stem, o['z_by_SLC_from_SET'], {k: round(v, 2) for k, v in o['z_mm_by_SLC'].items()}, flush=True)


if __name__ == '__main__':
    main()

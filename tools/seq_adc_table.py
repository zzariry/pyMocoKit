"""Per-ADC table of a Pulseq .seq file, needed by mocokit.pulseq_epi.

One row per ADC in play order: block index, resolved label values (evaluate_labels, set/inc applied), label ops written
in that block, num_samples, dwell, delay, ADC freq/phase offset, freq/phase offset of the owning excitation RF (last RF
with use 'excitation' before the ADC), and the k-space trajectory at every ADC sample (calculate_kspace, kx/ky/kz in 1/m).

Usage  : python seq_adc_table.py -o OUT_DIR sequence.seq [...]      (needs pypulseq 1.5)
Outputs: OUT_DIR/<seqstem>.npz (arrays; k_adc is flat (3, total samples), adc_offset gives the start sample of each ADC)
         and <seqstem>_summary.json (definitions, label ranges, counts).
"""
import argparse
import json
from pathlib import Path

import numpy as np

try:
    import pypulseq as pp
except ImportError:
    raise SystemExit('pypulseq is needed to read .seq files: pip install "pypulseq>=1.5,<1.6"')


def table(seq_path: Path):
    s = pp.Sequence()
    s.read(str(seq_path))
    labels = s.evaluate_labels(evolution='adc')
    rows = dict(block=[], num_samples=[], dwell=[], delay=[], adc_freq_offset=[], adc_phase_offset=[],
                adc_freq_ppm=[], adc_phase_ppm=[], rf_block=[], rf_freq_offset=[], rf_phase_offset=[],
                rf_freq_ppm=[], rf_phase_ppm=[], label_ops=[])
    last_rf = None
    for bi in s.block_events:
        b = s.get_block(bi)
        if b.rf is not None and getattr(b.rf, 'use', 'excitation') in ('excitation', 'e', 'undefined', 'u'):
            last_rf = (bi, b.rf)
        if b.adc is None:
            continue
        a = b.adc
        rows['block'].append(bi)
        rows['num_samples'].append(int(a.num_samples))
        rows['dwell'].append(float(a.dwell))
        rows['delay'].append(float(a.delay))
        rows['adc_freq_offset'].append(float(a.freq_offset))
        rows['adc_phase_offset'].append(float(a.phase_offset))
        rows['adc_freq_ppm'].append(float(getattr(a, 'freq_ppm', 0.0)))
        rows['adc_phase_ppm'].append(float(getattr(a, 'phase_ppm', 0.0)))
        if last_rf is None:
            rows['rf_block'].append(-1)
            for k in ('rf_freq_offset', 'rf_phase_offset', 'rf_freq_ppm', 'rf_phase_ppm'):
                rows[k].append(np.nan)
        else:
            rb, rf = last_rf
            rows['rf_block'].append(rb)
            rows['rf_freq_offset'].append(float(rf.freq_offset))
            rows['rf_phase_offset'].append(float(rf.phase_offset))
            rows['rf_freq_ppm'].append(float(getattr(rf, 'freq_ppm', 0.0)))
            rows['rf_phase_ppm'].append(float(getattr(rf, 'phase_ppm', 0.0)))
        ops = []
        if b.label:
            for lab in b.label.values():
                ops.append(f"{lab.label}{'=' if lab.type == 'labelset' else '+='}{lab.value}")
        rows['label_ops'].append(' '.join(ops))
    k_adc, k_all, t_exc, t_ref, t_adc = s.calculate_kspace()
    n = len(rows['block'])
    assert k_adc.shape[1] == sum(rows['num_samples']), 'kspace samples != sum ADC samples'
    out = {k: np.asarray(v) for k, v in rows.items()}
    out['adc_offset'] = np.concatenate([[0], np.cumsum(out['num_samples'])[:-1]])
    out['k_adc'] = k_adc.astype(np.float64)
    out['t_adc'] = np.asarray(t_adc)
    for k, v in labels.items():
        assert len(v) == n, f'label {k}: {len(v)} != {n} ADCs'
        out['lab_' + k] = np.asarray(v, dtype=np.int32)
    defs = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in s.definitions.items()}
    summ = dict(seq=seq_path.name,
                pypulseq=pp.__version__, n_blocks=len(s.block_events), n_adc=n,
                n_imaging_adc=int(n - (out['lab_NOISE'] > 0).sum()) if 'lab_NOISE' in out else n,
                samples_per_adc=sorted(set(map(int, out['num_samples']))),
                dwell_s=sorted(set(map(float, out['dwell']))),
                labels={k: dict(min=int(v.min()), max=int(v.max()), n_nonzero=int((v != 0).sum()))
                        for k, v in labels.items()},
                n_per_flag={f: int((out['lab_' + f] > 0).sum()) for f in ('NAV', 'REV', 'REF', 'IMA', 'NOISE', 'SEG')
                            if 'lab_' + f in out},
                definitions=defs, k_max_abs=[float(np.abs(k_adc[i]).max()) for i in range(3)])
    return out, summ


def main():
    p = argparse.ArgumentParser(description="Per-ADC table of Pulseq .seq files")
    p.add_argument("seq", nargs="+", type=Path)
    p.add_argument("-o", dest="out_dir", type=Path, required=True)
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for f in a.seq:
        out, summ = table(f)
        np.savez_compressed(a.out_dir / f'{f.stem}.npz', **out)
        (a.out_dir / f'{f.stem}_summary.json').write_text(json.dumps(summ, indent=1))
        print(f.stem, summ['n_adc'], summ['samples_per_adc'], summ['n_per_flag'], flush=True)


if __name__ == '__main__':
    main()

## cli_pulseq.py
"""CLI for mocokit.pulseq_epi: python -m mocokit.cli_pulseq DAT TABLE_NPZ OUT_DIR [--reps 0 1] [--combine rms]"""
import argparse
import logging

from .pulseq_epi import recon_pulseq


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dat")
    p.add_argument("table")
    p.add_argument("out_dir")
    p.add_argument("--stem")
    p.add_argument("--reps", type=int, nargs="+", default=[0])
    p.add_argument("--combine", choices=["espirit", "rms"], default="espirit")
    p.add_argument("--lamda", type=float, default=0.01)
    p.add_argument("--replicas", type=int, default=8)
    p.add_argument("--geom", type=int, choices=[1, 2], default=2)
    p.add_argument("--nav", choices=["own", "echo1", "none"], default="own")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    qc = recon_pulseq(a.dat, a.table, a.out_dir, a.stem, a.reps, a.combine, a.lamda, a.replicas, a.nav, a.geom)
    for r in qc["per_echo"]:
        print({k: v for k, v in r.items() if not k.endswith("per_slice")})


if __name__ == "__main__":
    main()

"""Pulseq EPI recon keeping volumes of every SET.

PulseqEPI.run() keeps only SET == 0 imaging ADCs (SET 1 = SBRef). In some sequences SET is a type of volume and
every REP is one volume, so SET must not be filtered. This
subclass reports SET = 0 to run() / geometry() (all volumes kept, one per REP); the true SET per REP is in .set_by_rep.
Partial Fourier is zero-filled by the existing assembly (missing rows stay 0).
"""
import numpy as np

from .pulseq_epi import PulseqEPI


class PulseqEPIAllSets(PulseqEPI):
    def lab(self, k):
        if k == "SET":
            return np.zeros(len(self.tab["block"]), np.int32)
        return super().lab(k)

    def true_lab(self, k):
        return super().lab(k)

    def labels_by_rep(self):
        img = (self.true_lab("NOISE") == 0) & (self.true_lab("NAV") == 0)
        out = {}
        for r in np.unique(self.true_lab("REP")[img]):
            m = img & (self.true_lab("REP") == r)
            out[int(r)] = {k: sorted({int(v) for v in self.true_lab(k)[m]}) for k in ("SET", "PHS", "AVG")}
        return out

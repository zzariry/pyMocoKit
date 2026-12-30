## pulseq_mb.py
"""
Multiband (SMS) Pulseq EPI: split-slice GRAPPA (Cauley et al. 2014) calibrated on the single-band references (SBRef,
SET=1), on top of pulseq_epi.PulseqEPI (table-driven readout, navigator correction per shot and echo).

    collapsed group g (SET 0, label SLC = g)  ->  slices g + n_groups * b, b = 0..MB-1 (from the SBRef SLC labels and
                                                  the seq RF offsets: tools/slice_z_from_seq.py)
    CAIPI phase per line (state = kz moment of the line, from the table) is estimated from the data: collapsed k-space
    = sum_b phi_b(state) SBRef_b, least squares over coils and samples, per group and echo; it is compared with the
    prediction exp(-2 i pi kz z_b) (z_b: seq slice position, logical z; console offset given separately)
    split-slice GRAPPA kernel (kx 5 x ky 5 x coils) per target slice and echo: sources = phi_i SBRef_i of every slice
    i of the group, targets = phi_j SBRef_j for i = j and 0 otherwise (Tikhonov); the output is demodulated with
    conj(phi_j(state))
    leakage (L-factor, synthetic): kernel of slice j applied to phi_i SBRef_i alone (i != j), energy in the image
    relative to the slice-i signal through its own kernel
"""
import numpy as np

from .pulseq_epi import PulseqEPI, fftc, ifftc  # noqa: F401

KX, KY = 5, 5


def patches(k, ky=KY, kx=KX):
    """k (ny, c, nx) -> (ny*nx, ky*kx*c) neighbourhoods (zero-padded)."""
    ny, c, nx = k.shape
    p = np.pad(k, ((ky // 2, ky // 2), (0, 0), (kx // 2, kx // 2)))
    cols = []
    for dy in range(ky):
        for dx in range(kx):
            cols.append(p[dy:dy + ny, :, dx:dx + nx])                  # (ny, c, nx)
    a = np.stack(cols, 0)                                               # (K, ny, c, nx)
    return a.transpose(1, 3, 0, 2).reshape(ny * nx, -1)


def flat(k):
    ny, c, nx = k.shape
    return k.transpose(0, 2, 1).reshape(ny * nx, c)


def unflat(v, ny, nx):
    return v.reshape(ny, nx, -1).transpose(0, 2, 1)


class PulseqMB(PulseqEPI):
    def __init__(self, *a, lam_sg=1e-3, kernel=(KY, KX), **kw):
        super().__init__(*a, **kw)
        self.lam_sg = lam_sg
        self.kernel = tuple(kernel)                 # (ky, kx)

    def pt(self, k):
        return patches(k, *self.kernel)

    def line_states(self, sel):
        """per (group, echo): array over PE rows of the kz moment of the line (rounded, 1/m)."""
        st = {}
        for (_, e), idxs in self.shots(sel).items():
            g = int(self.lab("SLC")[idxs[0]])
            for i in idxs:
                if self.lab("NAV")[i]:
                    continue
                o, n = self.tab["adc_offset"][i], self.tab["num_samples"][i]
                ky = self.tab["k_adc"][1, o:o + n].mean()
                kz = self.tab["k_adc"][2, o:o + n].mean()
                r = self.ny // 2 - int(np.rint(ky * self.fovy))
                st.setdefault((g, e), np.full(self.ny, np.nan))[r] = round(float(kz), 1)   # states ~6.3 1/m apart
        return st

    def run_mb(self, slice_z_mm, group_centre_hint=None):
        self._ops, self._navphase = {}, []
        self.whitening()
        noise = self.lab("NOISE") > 0
        sb_sel = ~noise & (self.lab("SET") == 1)
        sbk, _ = self.assemble(sb_sel)                     # (21, E, ny, c, nx), index = slice
        self.acq = np.abs(sbk[0, 0]).sum(axis=(1, 2)) > 0    # acquired PE rows (R>1: SBRef is undersampled too)
        self.R = int(round(self.ny / self.acq.sum()))
        rowsel = np.repeat(self.acq, self.nx)               # rows of the flattened (ny*nx) patch matrices
        mb_sel = ~noise & (self.lab("SET") == 0) & (self.lab("REF") == 0) & np.isin(self.lab("REP"), self.reps)
        Ssb, E = sbk.shape[:2]
        G = int(self.lab("SLC")[mb_sel].max()) + 1
        MB = Ssb // G
        self.G, self.MB = G, MB
        states = self.line_states(mb_sel & (self.lab("REP") == self.reps[0]))
        out = {}
        self.caipi, self.kernels, self.leak = {}, {}, {}
        for rep in self.reps:
            k, _ = self.assemble(mb_sel & (self.lab("REP") == rep))          # (G, E, ny, c, nx)
            out[rep] = k
        rows = np.arange(self.ny)
        for g in range(G):
            sl = [g + G * b for b in range(MB)]
            for e in range(E):
                stt = states[g, e]
                uniq = sorted(set(stt[~np.isnan(stt)].tolist()))
                # CAIPI phase per state and slice, from rep-0 collapsed data
                y = out[self.reps[0]][g, e]
                phi = np.zeros((len(uniq), MB), complex)
                for u, kz in enumerate(uniq):
                    rr = rows[stt == kz]
                    A = np.stack([sbk[s, e][rr].ravel() for s in sl], 1)
                    phi[u] = np.linalg.lstsq(A, y[rr].ravel(), rcond=None)[0]
                pred = np.array([[np.exp(-2j * np.pi * kz * slice_z_mm[s] * 1e-3) for s in sl] for kz in uniq])
                self.caipi[g, e] = dict(kz=uniq, phi=phi, pred=pred)
                ph = np.ones((MB, self.ny), complex)
                for u, kz in enumerate(uniq):
                    ph[:, stt == kz] = (phi[u] / np.abs(phi[u]))[:, None]
                src = [sbk[s, e] * ph[b][:, None, None] for b, s in enumerate(sl)]   # phi_i SBRef_i
                P = [self.pt(x)[rowsel] for x in src]
                T = [flat(x)[rowsel] for x in src]
                ker = {}
                for j in range(MB):
                    A = np.concatenate(P, 0)
                    B = np.concatenate([T[i] if i == j else np.zeros_like(T[i]) for i in range(MB)], 0)
                    AhA = A.conj().T @ A
                    lam = self.lam_sg * np.trace(AhA).real / AhA.shape[0]
                    ker[j] = np.linalg.solve(AhA + lam * np.eye(AhA.shape[0]), A.conj().T @ B)
                self.kernels[g, e] = (ker, ph)
                # leakage: kernel j on slice i alone, vs kernel i on slice i (image-domain energy, coil RSS)
                for j in range(MB):
                    for i in range(MB):
                        if i == j:
                            continue
                        lk = P[i] @ ker[j]
                        sig = P[i] @ ker[i]
                        self.leak[(g, e, sl[j], sl[i])] = float(np.linalg.norm(lk) / np.linalg.norm(sig))
        # in-plane GRAPPA (R>1): weights per slice and echo from the single-band REF shots (fully sampled)
        self.weights = {}
        self.kref = None
        ref = ~noise & (self.lab("REF") > 0)
        if ref.any():
            from pygrappa import mdgrappa
            from .pulseq_epi import KERNEL
            self.kref, _ = self.assemble(ref)
            if self.R > 1:
                for s_ in range(Ssb):
                    for e in range(E):
                        if not np.any(self.kref[s_, e]):
                            continue            # no REF lines for this echo: grappa() uses echo-1 weights
                        pat = np.zeros((self.nx, self.ny, self.nc), np.complex64)
                        pat[:, self.acq] = 1
                        calib = np.ascontiguousarray(self.kref[s_, e].transpose(2, 0, 1))
                        _, w = mdgrappa(pat, calib, kernel_size=KERNEL, coil_axis=-1, lamda=self.lamda, ret_weights=True)
                        self.weights[s_, e] = (w, calib)
        self.sbk = sbk
        self.sb_full = self.grappa(sbk)
        return {rep: self.unalias(k) for rep, k in out.items()}

    def unalias(self, k):
        """collapsed (G, E, ny, c, nx) -> per slice (S, E, ny, c, nx): split-slice kernels, CAIPI demodulation,
        unacquired rows zeroed, then in-plane GRAPPA (R>1)."""
        G, MB, E = self.G, self.MB, k.shape[1]
        full = np.zeros((G * MB, E) + k.shape[2:], np.complex64)
        for g in range(G):
            for e in range(E):
                ker, ph = self.kernels[g, e]
                pk = self.pt(k[g, e])
                for j in range(MB):
                    full[g + G * j, e] = unflat(pk @ ker[j], self.ny, self.nx) * np.conj(ph[j])[:, None, None]
        full[:, :, ~self.acq] = 0
        return self.grappa(full)

    def combine_all(self, kspace):
        """ESPIRiT maps per slice from the SBRef (echo 1) and SENSE-1 combine."""
        from sigpy.mri.app import EspiritCalib
        if not hasattr(self, "maps") or self.maps.shape[0] != kspace.shape[0]:
            src = self.kref if self.kref is not None else self.sbk        # fully sampled source for the maps
            self.maps = np.stack([EspiritCalib(src[s, 0].transpose(1, 0, 2), crop=0, show_pbar=False).run()
                                  for s in range(src.shape[0])])
        return self.coil_combine(kspace)

    def geometry(self):
        """slice index (SBRef SLC) -> MDH position, from the SBRef scans (SET=1)."""
        from twixtools.geometry import quat_to_rotmat
        pos, quat = {}, None
        for i, m in enumerate(self.mdbs):
            if self.lab("NOISE")[i] or self.lab("SET")[i] != 1:
                continue
            p = m.mdh.SliceData.SlicePos
            pos.setdefault(int(self.lab("SLC")[i]), np.array([p.Sag, p.Cor, p.Tra]))
            quat = m.mdh.SliceData.Quaternion
        rot = quat_to_rotmat(*quat)
        rot[:, :2] *= -1
        P, Rd, Sd = rot[:, 0], rot[:, 1], rot[:, 2]
        slcs = sorted(pos, key=lambda s: float(pos[s] @ Sd))
        return pos, slcs, P, Rd, Sd

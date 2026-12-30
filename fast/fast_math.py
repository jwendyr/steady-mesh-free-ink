"""Quicker mathematics for the mesh-free ink method, with the same results up to rounding.

- largest_eig: the largest eigenvalue, its gap and its direction for a field of symmetric 3x3 matrices in closed form, on the GPU,
  instead of an iterative solver on the CPU;
- structure_tensor: blur and halving in one strided pass per axis instead of a blur at full resolution, which is the same sum of voxels;
- directions: every tensor is computed once and kept as its six different entries;
- Heights: the conjugate gradients that shape the sheet surfaces, compiled so that five steps are a few GPU calls instead of 200;
- Reader: the ink network compiled by PyTorch, in the half precision that the hardware has natively."""
import math

import torch
import torch.nn.functional as F

PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))                 # order of the six entries: zz, yy, xx, zy, zx, yx


def gauss(s, dev):
    r = max(1, int(3 * s + 0.5)); x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32); k = torch.exp(-0.5 * (x / s) ** 2); return k / k.sum()


def along(v, k, ax, stride=1, pad=None):
    """one-dimensional filter k along axis ax (2, 3, 4) of v (N,1,D,H,W); the border voxel is repeated, or zeros with pad="zeros" """
    r = (len(k) - 1) // 2; shape = [1, 1, 1, 1, 1]; shape[ax] = len(k); st = [1, 1, 1]; st[ax - 2] = stride
    p = [0] * 6; p[2 * (4 - ax)] = p[2 * (4 - ax) + 1] = r
    return F.conv3d(F.pad(v, p) if pad == "zeros" else F.pad(v, p, mode="replicate"), k.view(shape), stride=st)


def structure_tensor(x, sig_grad, sig_int, inside):
    """the six entries (6,D/4,H/4,W/4) of the smoothed structure tensor of x (D,H,W)"""
    k = gauss(sig_grad, x.device); k = 0.5 * (F.pad(k, (0, 1)) + F.pad(k, (1, 0)))       # Gaussian, then mean of two voxels
    v = x[None, None]
    for ax in (2, 3, 4): v = along(v, k, ax, 2)
    g = []
    for ax in (2, 3, 4):
        p = [0] * 6; p[2 * (4 - ax)] = p[2 * (4 - ax) + 1] = 1; q = F.pad(v, p, mode="replicate"); n = q.shape[ax]
        g.append((q.narrow(ax, 2, n - 2) - q.narrow(ax, 0, n - 2)) * inside)
    J = torch.cat([F.avg_pool3d(g[a] * g[b], 2) for a, b in PAIRS]); k = gauss(sig_int / 4, x.device)
    for ax in (2, 3, 4): J = along(J, k, ax)
    return J[:, 0]


def largest_eig(J):
    """J (6,...) entries of symmetric 3x3 matrices. Returns the unit eigenvector (3,...) of the largest eigenvalue and the gap to the
    second one. Trigonometric solution in double precision; the vector is the longest cross product of two rows of A - l1*I. Where
    the two largest eigenvalues coincide the direction is undefined for any solver, and the gap, which is its weight, is zero."""
    a, b, c, d, e, f = J.double(); q = (a + b + c) / 3; a0, b0, c0 = a - q, b - q, c - q
    p = torch.sqrt((a0 * a0 + b0 * b0 + c0 * c0 + 2 * (d * d + e * e + f * f)) / 6); s = p.clamp_min(1e-100)
    det = a0 * (b0 * c0 - f * f) - d * (d * c0 - f * e) + e * (d * f - b0 * e)
    phi = torch.acos((det / (2 * s ** 3)).clamp(-1, 1)) / 3; l1 = 2 * p * torch.cos(phi); l3 = 2 * p * torch.cos(phi + 2 * math.pi / 3)
    a1, b1, c1 = a0 - l1, b0 - l1, c0 - l1
    V = torch.stack([torch.stack([d * f - e * b1, e * d - a1 * f, a1 * b1 - d * d]),            # rows 1 x 2, 1 x 3, 2 x 3
                     torch.stack([d * c1 - e * f, e * e - a1 * c1, a1 * f - d * e]),
                     torch.stack([b1 * c1 - f * f, f * e - d * c1, d * f - b1 * e])])
    m = (V * V).sum(1); i = m.argmax(0); v = V.gather(0, i[None, None].expand(1, 3, *i.shape))[0]; m = m.amax(0)
    v = v / torch.sqrt(m).clamp_min(1e-300); v[0] = torch.where(m > 0, v[0], 1.0)
    return v.float(), (2 * l1 + l3).clamp_min(0).float()                 # l1 - l2 with l2 = -l1 - l3


def eig_lapack(J):
    """the same with the iterative solver on the CPU (the reference)"""
    M = torch.stack([J[0], J[3], J[4], J[3], J[1], J[5], J[4], J[5], J[2]], -1).reshape(*J.shape[1:], 3, 3)
    ev, vec = torch.linalg.eigh(M.double().cpu()); return vec[..., 2].float().to(J.device).movedim(-1, 0), (ev[..., 2] - ev[..., 1]).float().to(J.device)


def directions(x, steady=True, tensor=None, eig=largest_eig, sigma=4.0):
    """x (256,256,256) CT. Returns (normals, confidence) as in the original method, which orient the crop, and those along which the
    layers are unrolled: the same pair, or with steady=True the steadier ones. For these the structure tensor is taken at twice the
    scale, normalised to trace one, made traceless, and smoothed with a Gaussian of `sigma` cells (one cell = 4 voxels)."""
    if tensor is None:
        inside = (F.avg_pool3d((x[None, None] > 0).float(), 2) > 0.99).float(); inside = -F.max_pool3d(-inside, 5, 1, 2)   # no gradients at the masked border
        field = lambda a, b: structure_tensor(x, a, b, inside)
    else:
        def field(a, b): M = tensor(x, a, b); return torch.stack([M[..., i, j] for i, j in PAIRS])
    A = field(1.0, 4.0); t1 = A[:3].sum(0); inner = t1 > 0.02 * t1[t1 > 0].median() if (t1 > 0).any() else t1 > 0
    n0, c0 = eig(A / (t1 + 1e-6)); c0 = c0 * inner
    if not steady: return (n0, c0), (n0, c0)
    B = field(2.0, 8.0); t2 = B[:3].sum(0); known = t2 > 0.02 * t2[t2 > 0].median() if (t2 > 0).any() else t2 > 0; B = B / (t2 + 1e-6) * known
    B[:3] -= B[:3].sum(0) * inner / 3
    r = int(3 * sigma) + 1; g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device) / sigma) ** 2); g = g / g.sum(); y = B[:, None]
    for ax in (2, 3, 4): y = along(y, g, ax, pad="zeros")
    n, c = eig(y[:, 0]); c = c * known
    return (n0, c0), (n, c * (c0.median() / c.median().clamp_min(1e-6)))


def reader_dtype(device):
    """half precision that the device computes natively: bfloat16 on newer GPUs and some CPUs, float16 on older GPUs such as the T4"""
    if torch.device(device).type != "cuda":                              # None: full precision
        c = torch.backends.cpu.get_cpu_capability(); has = getattr(torch.cpu, "_is_avx512_bf16_supported", lambda: False)
        return torch.bfloat16 if "AVX512" in c and has() else None
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


class Reader:
    """the ink network in channels-last layout, compiled at the first call; if the machine cannot compile it, it runs as it is"""

    def __init__(self, net, device):
        if torch.device(device).type == "cuda": torch.backends.cudnn.benchmark = True
        net.depth_fusion.to(memory_format=torch.channels_last_3d); net.network.to(memory_format=torch.channels_last); self.net = net
        self.run = torch.compile(self.plain); self.tried = False

    def plain(self, x):
        o = self.net.network(self.net.depth_fusion(x).contiguous(memory_format=torch.channels_last)); o = o["ink"] if isinstance(o, dict) else o
        return o[0] if isinstance(o, (list, tuple)) else o

    def __call__(self, x):
        x = x.contiguous(memory_format=torch.channels_last_3d)
        if self.tried: return self.run(x)
        self.tried = True
        try: return self.run(x)
        except torch.OutOfMemoryError: raise
        except Exception as e:                                          # no compiler, for example
            print(f"torch.compile is not available here ({type(e).__name__}); the reader runs uncompiled", flush=True); self.run = self.plain; return self.run(x)


class Compiled:
    """a function compiled by PyTorch at its first call; if the machine cannot compile it, it runs as it is"""

    def __init__(self, f): self.f, self.run, self.tried = f, torch.compile(f), False

    def __call__(self, *a):
        if self.tried: return self.run(*a)
        self.tried = True
        try: return self.run(*a)
        except torch.OutOfMemoryError: raise
        except Exception as e: print(f"torch.compile is not available here ({type(e).__name__})", flush=True); self.run = self.f; return self.run(*a)


def places(base, h, w, n, ks, half, unit):
    """where the reader's layers lie: (B,K,T,T,3), xyz in grid_sample's units, and whether that is inside the crop"""
    q = (base[None] + h[..., None] * w)[:, None] + ks.view(1, -1, 1, 1, 1) * n[:, None]; return (q / unit).flip(-1), (q.abs() <= half).all(-1)


def back(g, u, v, w, unit, w0, n):
    """for every voxel of the crop, its place in the stack of answers (D,H,W,3)"""
    z, y, x = g[:, None, None], g[None, :, None], g[None, None, :]; at = lambda a: z * a[0] + y * a[1] + x * a[2]
    return torch.stack([at(u) / unit, at(v) / unit, 2 * (at(w) - w0 + 0.5) / n - 1], -1)


BINS = 2048                                                             # histogram of 0..256 in steps of 1/8, as in fast_mad


def _bins(x, valid): return torch.where(valid, (x * (BINS / 256)).int().clamp(0, BINS - 1) + BINS * torch.arange(x.shape[0], device=x.device, dtype=torch.int32).view(-1, 1, 1, 1), BINS * x.shape[0])


def _scale(x, valid, lo, hi, med, m, enough): return torch.where(valid & enough, (torch.minimum(torch.maximum(x, lo), hi) - med) / m.clamp_min(1e-3), 0.0)


class Mad:
    """fast_mad with the invalid voxels in a bin of their own, so that nothing has to be picked out on the GPU"""

    def __init__(self): self.bins, self.scale = Compiled(_bins), Compiled(_scale)

    def __call__(self, x, valid):
        N, nb, bw, dev = x.shape[0], BINS, 256 / BINS, x.device; h = torch.bincount(self.bins(x, valid).flatten(), minlength=N * nb + 1)[:-1].view(N, nb).double(); n = h.sum(1, keepdim=True); c = h.cumsum(1)

        def qt(f):
            t = f * n; i = torch.searchsorted(c, t).clamp(max=nb - 1); p = c.gather(1, i) - h.gather(1, i); return (i + ((t - p) / h.gather(1, i).clamp_min(1)).clamp(0, 1)) * bw
        lo, hi, med = qt(.01), qt(.99), qt(.5); d = (((torch.arange(nb, device=dev) + .5) * bw)[None] - med).abs(); o = d.argsort(1)
        i = torch.searchsorted(h.gather(1, o).cumsum(1), .5 * n).clamp(max=nb - 1); m = 1.4826 * d.gather(1, o).gather(1, i)
        return self.scale(x, valid, *(t.float().view(N, 1, 1, 1) for t in (lo, hi, med, m)), n.view(N, 1, 1, 1) >= 2000)


def _system(t, wu, wv, anchor, lam):
    """the matrix of the least-squares surfaces times t (S,G,G): slopes, thin plate, weak anchor"""
    du = wu * (t[:, :, 1:] - t[:, :, :-1]); dv = wv * (t[:, 1:] - t[:, :-1]); o = anchor * t
    o = o - F.pad(du, (0, 1)) + F.pad(du, (1, 0)) - F.pad(dv, (0, 0, 0, 1)) + F.pad(dv, (0, 0, 1, 0))
    ku = t[:, :, 2:] - 2 * t[:, :, 1:-1] + t[:, :, :-2]; kv = t[:, 2:] - 2 * t[:, 1:-1] + t[:, :-2]
    return o + lam * (F.pad(ku, (0, 2)) - 2 * F.pad(ku, (1, 1)) + F.pad(ku, (2, 0)) + F.pad(kv, (0, 0, 0, 2)) - 2 * F.pad(kv, (0, 0, 1, 1)) + F.pad(kv, (0, 0, 2, 0)))


def _steps(x, r, p, rs, wu, wv, anchor, lam):
    for _ in range(5):
        Ap = _system(p, wu, wv, anchor, lam); al = rs / (p * Ap).sum((1, 2), keepdim=True).clamp_min(1e-12); x = x + al * p; r = r - al * Ap
        rn = (r * r).sum((1, 2), keepdim=True); p = r + rn / rs.clamp_min(1e-12) * p; rs = rn
    return x, r, p, rs


class Heights:
    """Lift.heights without a surface map: the same equations and the same number of steps"""

    def __init__(self): self.run = Compiled(_steps)

    def __call__(self, L, n, conf, u, v, w, size, blur):
        G = L.tile // L.grid; a = (torch.arange(G, device=L.dev) + 0.5) * L.grid - L.tile / 2; R = 0.5 * size * math.sqrt(3); s = torch.arange(-R, R, L.step, device=L.dev)
        ext = (size / 2 - 0.5) * w.abs().sum(); s = s[(s >= -ext) & (s <= ext) & (s.abs() <= L.smax)]; S = len(s)
        nw = torch.einsum("azyx,a->zyx", n, w); sg = torch.where(nw < 0, -1.0, 1.0); nw = (nw * sg).clamp_min(0.25)
        fld = torch.stack([-torch.einsum("azyx,a->zyx", n, u) * sg / nw, -torch.einsum("azyx,a->zyx", n, v) * sg / nw, torch.ones_like(nw)]) * conf; fld = blur(fld[:, None], L.smooth / 4).transpose(0, 1)
        V, U = torch.meshgrid(a, a, indexing="ij"); base = U[..., None] * u + V[..., None] * v; anchor = L.anch * torch.exp(-(U ** 2 + V ** 2) / (2 * (2 * L.grid) ** 2))
        h = s[:, None, None].expand(S, G, G).contiguous()
        for it in range(L.iters):
            f = F.grid_sample(fld, ((base[None] + h[..., None] * w) / (size / 2)).flip(-1)[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]; k = f[2].clamp_min(1e-4); gu, gv, cw = f[0] / k, f[1] / k, f[2] + 1e-3
            wu = 0.5 * (cw[:, :, 1:] + cw[:, :, :-1]); wv = 0.5 * (cw[:, 1:] + cw[:, :-1]); tu = wu * 0.5 * (gu[:, :, 1:] + gu[:, :, :-1]) * L.grid; tv = wv * 0.5 * (gv[:, 1:] + gv[:, :-1]) * L.grid
            b = anchor * s[:, None, None] - F.pad(tu, (0, 1)) + F.pad(tu, (1, 0)) - F.pad(tv, (0, 0, 0, 1)) + F.pad(tv, (0, 0, 1, 0))
            x = h; r = b - _system(x, wu, wv, anchor, L.lam); p = r; rs = (r * r).sum((1, 2), keepdim=True)
            for _ in range(L.cg // 5): x, r, p, rs = self.run(x, r, p, rs, wu, wv, anchor, L.lam)
            h = 0.3 * h + 0.7 * x if it < L.iters - 1 else x
        return s, torch.cummax(h, 0)[0] + 1e-3 * torch.arange(S, device=L.dev)[:, None, None]

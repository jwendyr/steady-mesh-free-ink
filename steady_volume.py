"""Yupeng Tang's mesh-free ink volume (github.com/yupengtang/vesuvius-3d-ink, MIT) with two changes:
1. the sheet directions come from a wider, smoothed estimate, so that the unrolled layers stay on one sheet;
2. ink is read on a sharpened copy of the crop (one fixed filter, Xtardy/incrop-fast, MIT); sheets are still found on the original.
Nothing is trained, no mesh is used, and every scroll gets the same settings. Same arguments and output as his ink3d_volume.py:
  python steady_volume.py PATH_TO_TANG_REPO VOLUME UMBILICUS OUT --reader argus-v3.pth --um 8.64 [other options of ink3d_volume.py]"""
import runpy, sys, types
from pathlib import Path
import torch, torch.nn.functional as F

SIGMA = 4.0          # smoothing of the direction field, in cells of 4 voxels


def steady_normals(L, x):
    """x (256,256,256) CT. Returns (normals, confidence) of the original method and the steadier ones, on its grid of 4-voxel cells."""
    n0, c0 = L.sheet_normals(x)
    tr1 = L.tensor_field(x, 1.0, 4.0).diagonal(dim1=-2, dim2=-1).sum(-1); inside = tr1 > 0.02 * tr1[tr1 > 0].median()
    M = L.tensor_field(x, 2.0, 8.0); tr = M.diagonal(dim1=-2, dim2=-1).sum(-1); known = tr > 0.02 * tr[tr > 0].median()
    M = M / (tr[..., None, None] + 1e-6) * known[..., None, None]
    M = M - torch.eye(3, device=x.device) * (torch.diagonal(M, dim1=-2, dim2=-1).sum(-1) * inside / 3)[..., None, None]
    r = int(3 * SIGMA) + 1; g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device) / SIGMA) ** 2); g = g / g.sum()
    y = M.reshape(*M.shape[:3], 9).permute(3, 0, 1, 2)[:, None]
    for shape, pad in (((1, 1, -1, 1, 1), (r, 0, 0)), ((1, 1, 1, -1, 1), (0, r, 0)), ((1, 1, 1, 1, -1), (0, 0, r))): y = F.conv3d(y, g.view(shape), padding=pad)
    ev, vec = torch.linalg.eigh(y[:, 0].permute(1, 2, 3, 0).reshape(*M.shape).double().cpu())
    c = (ev[..., 2] - ev[..., 1]).float().clamp_min(0).to(x.device) * known
    return (n0, c0), (vec[..., 2].float().to(x.device).permute(3, 0, 1, 2), c * (c0.median() / c.median().clamp_min(1e-6)))


def patched_lift(repo):
    """His ink3d_lift module with the two changes; stops if his code is not the version this was written for (commit ed4f05e)."""
    s = (Path(repo) / "ink3d_lift.py").read_text()
    for old, new in (("n, conf = sheet_normals(x, m7=m7, mix=self.mix); u, v, w = self.frame(n, conf, outward)",
                      "(n0, c0), (n, conf) = self.steady(x); u, v, w = self.frame(n0, c0, outward)"),
                     ("vol = x[None, None]", "vol = self.sharpen(x).float()[None, None]"),
                     ('ev, vec = torch.linalg.eigh(M.double().cpu() if x.device.type == "cpu" else M)', "ev, vec = torch.linalg.eigh(M.double().cpu())")):
        if s.count(old) != 1: sys.exit("ink3d_lift.py is not the version this patch was written for (commit ed4f05e)")
        s = s.replace(old, new)
    from sharpen import Sharpen
    L = types.ModuleType("ink3d_lift"); L.__file__ = str(Path(repo) / "ink3d_lift.py"); exec(compile(s, L.__file__, "exec"), L.__dict__)
    init = L.Lift.__init__
    def __init__(self, *a, **k): init(self, *a, **k); self.sharpen = Sharpen(256, self.dev); self.steady = lambda x: steady_normals(L, x)
    L.Lift.__init__ = __init__; return L


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    repo = sys.argv[1]; sys.path[:0] = [str(Path(__file__).resolve().parent), repo]
    sys.modules["ink3d_lift"] = patched_lift(repo); sys.argv = [str(Path(repo) / "ink3d_volume.py")] + sys.argv[2:]
    runpy.run_path(sys.argv[0], run_name="__main__")

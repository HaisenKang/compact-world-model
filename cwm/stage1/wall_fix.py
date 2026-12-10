"""Wall: dot positions measured from the images.

The stored Wall positions (states.pth) are right at step 0 and then move by 1 x the action per step, while the
simulator (location + 2 x action) and the stored images move by 2 x the action. This script measures the dot in every
frame and writes $CWM_WORK/cache/wall/true_positions.pt, float32 [1920, 50, 2], (x, y) in room units.

    python -m cwm.stage1.wall_fix
"""
import os

import torch

from cwm.stage1 import data as D

OUT = os.path.join(D.cache_dir("wall"), "true_positions.pt")
GRID = 65.0   # side of the simulator's render, in room units (img_size=65 in the official wall_gym_wrap.py)


def measure_positions(img):
    """img [T, 3, H, W], values 0..255 or 0..1 -> [T, 2] float32 (x, y) in room units.

    The dot is drawn as a Gaussian in red (R - G > 0 on a white background, zero on the black walls). Its centre comes
    from a fit of log(R - G) = a (x^2 + y^2) + b x + c y + d over the bright part of the dot, which also works when a
    wall hides part of it; the centroid of R - G is the fallback."""
    img = img.double()
    if img.max() > 1.5:
        img = img / 255.0
    red = (img[:, 0] - img[:, 1]).clamp_min(0)                       # [T, H, W]
    h, wd = img.shape[-2:]
    # column j of the frame sits at room coordinate (j + 0.5) * 65 / W - 0.5
    ys = ((torch.arange(h).double() + 0.5) * GRID / h - 0.5).view(1, h, 1)
    xs = ((torch.arange(wd).double() + 0.5) * GRID / wd - 0.5).view(1, 1, wd)
    w = torch.where(red > 0.02, red, torch.zeros_like(red))
    tot = w.sum((1, 2))
    cx, cy = (w * xs).sum((1, 2)) / tot, (w * ys).sum((1, 2)) / tot  # centroid
    x = (xs - cx.view(-1, 1, 1)).expand_as(red)                      # coordinates relative to the centroid
    y = (ys - cy.view(-1, 1, 1)).expand_as(red)
    m = (red > 0.2).double() * red * red                             # fit weights: the bright, visible part
    f = torch.stack([x * x + y * y, x, y, torch.ones_like(x)], dim=-1).flatten(1, 2)      # [T, HW, 4]
    mw = m.flatten(1).unsqueeze(-1)
    lhs = (f * mw).transpose(1, 2) @ f                               # [T, 4, 4]
    rhs = ((f * mw).transpose(1, 2) @ red.clamp_min(1e-6).log().flatten(1).unsqueeze(-1))  # [T, 4, 1]
    sol = torch.linalg.solve(lhs + 1e-9 * torch.eye(4, dtype=torch.float64), rhs).squeeze(-1)
    a, b, c = sol[:, 0], sol[:, 1], sol[:, 2]
    fx, fy = cx - b / (2 * a), cy - c / (2 * a)
    good = (a < 0) & ((red > 0.2).flatten(1).sum(1) >= 30) & ((fx - cx).abs() < 4) & ((fy - cy).abs() < 4)
    return torch.stack([torch.where(good, fx, cx), torch.where(good, fy, cy)], dim=1).float()


class Episodes(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, e):
        return measure_positions(torch.load(f"{D.DSET}/wall_single/obses/episode_{e:03d}.pth"))


def main():
    stored = torch.load(f"{D.DSET}/wall_single/states.pth").float()          # [N, 50, 2]
    actions = torch.load(f"{D.DSET}/wall_single/actions.pth").float()        # [N, 50, 2]
    n = stored.shape[0]
    loader = torch.utils.data.DataLoader(Episodes(n), batch_size=32, num_workers=4)
    every = torch.cat([b for b in loader]).float()                           # [N, frames per file, 2]
    steps = stored.shape[1]
    # each file holds one frame more than the stored steps (51 against 50); the official loader reads frames 0..49
    print(f"frames per file {every.shape[1]}, stored steps {steps}")
    assert every.shape[0] == n and every.shape[1] >= steps, (every.shape, stored.shape)
    true = every[:, :steps]
    bad = int(true.isnan().any(-1).sum())
    print(f"episodes {n}, frames used {n * steps}, frames with no visible dot {bad}")
    if every.shape[1] > steps:
        last = (every[:, steps] - every[:, steps - 1] - 2.0 * actions[:, steps - 1]).norm(dim=-1)
        print(f"extra frame: move from frame {steps - 1} to {steps} minus 2 x last action, median "
              f"{float(last.median()):.3f} (the extra frame is not used by the loader)")

    # check 1: no action has been applied at step 0, so stored and measured positions must agree
    g0 = (true[:, 0] - stored[:, 0]).norm(dim=1)
    off = (true[:, 0] - stored[:, 0]).mean(0)
    print(f"step 0, measured vs stored: median gap {float(g0.median()):.3f}, mean {float(g0.mean()):.3f}, "
          f"95th pct {float(g0.quantile(0.95)):.3f}, max {float(g0.max()):.3f} room units; "
          f"share above 0.5 units {float((g0 > 0.5).float().mean()):.3f}; "
          f"mean offset ({float(off[0]):+.3f}, {float(off[1]):+.3f})")

    # check 2: between frames the measured dot moves by 2 x the action, as in the simulator (except at walls)
    res = (true[:, 1:] - true[:, :-1] - 2.0 * actions[:, :-1]).norm(dim=-1).flatten()
    res1 = (true[:, 1:] - true[:, :-1] - 1.0 * actions[:, :-1]).norm(dim=-1).flatten()
    print(f"measured move minus 2 x action: median {float(res.median()):.3f}, share below 0.2 units "
          f"{float((res < 0.2).float().mean()):.3f}, share above 1 unit {float((res > 1).float().mean()):.3f}")
    print(f"measured move minus 1 x action: median {float(res1.median()):.3f} (for comparison)")
    sres = (stored[:, 1:] - stored[:, :-1] - actions[:, :-1]).norm(dim=-1).flatten()
    print(f"stored move minus 1 x action:   median {float(sres.median()):.3f}, share below 0.2 units "
          f"{float((sres < 0.2).float().mean()):.3f}")
    gap = (true - stored).norm(dim=-1)
    print("measured vs stored, mean gap by step:", {t: round(float(gap[:, t].mean()), 2) for t in (0, 1, 5, 10, 20, 49)})
    print(f"range of measured positions: x {float(true[..., 0].min()):.1f}..{float(true[..., 0].max()):.1f}, "
          f"y {float(true[..., 1].min()):.1f}..{float(true[..., 1].max()):.1f}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({"positions": true, "source": "centroid of R - G in the stored frames", "frames": n * 50}, OUT)
    keep = os.path.join(os.environ.get("CWM_HOME", "."), "data")
    os.makedirs(keep, exist_ok=True)
    torch.save({"positions": true, "source": "centroid of R - G in the stored frames", "frames": n * 50},
               os.path.join(keep, "wall_true_positions.pt"))
    print("saved", OUT)


if __name__ == "__main__":
    main()

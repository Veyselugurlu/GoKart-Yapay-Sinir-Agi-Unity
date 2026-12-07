"""
Track centre line for measuring lap progress.
Input: terrain heights exported by the editor menu (Tools > Go-Kart > Export Terrain Heights).
Output: Assets/GoKart/Resources/centerline.csv (x,z world coordinates, one point every ~2 units, driving direction).
  python tools/make_centerline.py <heights.csv>
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt

TERRAIN_POS = (-252.6, -228.0)  # world x, z of the terrain corner
SIZE = 500.0
START = (0.0, -133.4)            # Kart start position, facing +z
STEP = 2.0

h = np.loadtxt(sys.argv[1], delimiter=",")
res = h.shape[0]
cell = SIZE / (res - 1)
road = h < 1.0
dist = distance_transform_edt(road) * cell  # distance to the wall, world units


def sample(x, z):
    i = (x - TERRAIN_POS[0]) / cell
    j = (z - TERRAIN_POS[1]) / cell
    i0, j0 = int(i), int(j)
    if not (0 <= i0 < res - 1 and 0 <= j0 < res - 1):
        return 0.0
    fi, fj = i - i0, j - j0
    d = dist
    return ((d[j0, i0] * (1 - fi) + d[j0, i0 + 1] * fi) * (1 - fj) +
            (d[j0 + 1, i0] * (1 - fi) + d[j0 + 1, i0 + 1] * fi) * fj)


# March forward, each step picking the heading (within +-35 deg) that stays farthest from the walls
x, z, heading = START[0], START[1], 0.0  # heading 0 = +z, positive = turn right (clockwise seen from above)
pts = [(x, z)]
for step in range(5000):
    best = None
    for dh in np.linspace(-35, 35, 71):
        a = math.radians(heading + dh)
        nx, nz = x + 6 * math.sin(a), z + 6 * math.cos(a)
        score = sample(nx, nz) - 0.02 * abs(dh)
        if best is None or score > best[0]:
            best = (score, heading + dh)
    heading = 0.7 * heading + 0.3 * best[1]
    a = math.radians(heading)
    x, z = x + STEP * math.sin(a), z + STEP * math.cos(a)
    pts.append((x, z))
    # closed when we come back to a point already on the line (the start itself is off-centre)
    if step > 100 and math.hypot(x - pts[10][0], z - pts[10][1]) < STEP:
        pts = pts[10:-1]
        break
else:
    raise SystemExit("centre line did not close")

pts = np.array(pts)
length = float(np.sum(np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T)))
widths = [sample(px, pz) for px, pz in pts]
out = Path("Assets/GoKart/Resources/centerline.csv")
out.write_text("x,z\n" + "\n".join(f"{px:.3f},{pz:.3f}" for px, pz in pts) + "\n", encoding="utf-8")
print(f"{len(pts)} points, lap length {length:.1f} units, distance to wall min {min(widths):.1f} mean {np.mean(widths):.1f}")

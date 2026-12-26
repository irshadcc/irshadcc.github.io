"""Learn a car's centre from simulated lidar returns. Run with Python and CPU PyTorch.

Each scene has one axis-aligned box, with no clutter or ground returns. This is
a geometry and training exercise, not a driving model. All distances are metres.
"""

import torch
from torch import nn

CELL, SIDE = 0.8, 32
ORIGIN = torch.tensor([0.0, -12.8])  # x forward, y left
SENSOR = torch.tensor([0.0, 0.0, 1.8])


def scan(centres, length=4.6):
    """First hit of each ray on each scene's box. Return scene IDs and xyz."""
    # Forward sector of the article's 32 x 360 sensor. All boxes fit in it.
    az = torch.deg2rad(torch.arange(-60, 60) + 0.5)
    el = torch.deg2rad(torch.linspace(-30.67, 10.67, 32))
    a, e = torch.meshgrid(az, el, indexing="ij")
    rays = torch.stack([e.cos() * a.cos(), e.cos() * a.sin(), e.sin()], -1)
    rays = rays.reshape(-1, 3)  # no zero components at these angles

    # In each axis the ray is inside the box for a range of distances.
    # Intersect the three intervals. The latest entry is the visible surface.
    half = torch.tensor([length / 2, 0.95, 0.8])
    xyz = torch.cat([centres, torch.full_like(centres[:, :1], half[2])], 1)
    relative = xyz[:, None, :] - SENSOR
    t1, t2 = (relative - half) / rays, (relative + half) / rays
    entry = torch.minimum(t1, t2).amax(-1)
    exit_ = torch.maximum(t1, t2).amin(-1)
    scene, ray = torch.where((entry > 0) & (entry <= exit_))
    return scene, SENSOR + entry[scene, ray, None] * rays[ray]


def rasterise(scene, points, batch_size):
    """Group by (scene, row, column), keeping the maximum height per cell."""
    col, row = ((points[:, :2] - ORIGIN) / CELL).floor().long().T
    valid = (col >= 0) & (col < SIDE) & (row >= 0) & (row < SIDE)
    key = (scene * SIDE + row) * SIDE + col
    grid = points.new_zeros(batch_size * SIDE * SIDE)
    grid.scatter_reduce_(0, key[valid], points[valid, 2], reduce="amax")
    return grid.view(batch_size, 1, SIDE, SIDE)


def examples(n, seed):
    rng = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=rng) * torch.tensor([14.0, 12.0]) + torch.tensor(
        [7.0, -6.0]
    )
    scene, points = scan(xy)
    assert torch.bincount(scene, minlength=n).min() > 0
    return rasterise(scene, points, n), xy


def detector():
    # Four 3 x 3 layers give each output cell a 9 x 9 neighbourhood.
    layers = []
    for channels in (1, 16, 16, 16):
        layers.extend([nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU()])
    # One centre logit and two fractional offsets. No size or yaw head.
    head = nn.Conv2d(16, 3, 1)
    nn.init.constant_(head.bias[0], -2.19)
    return nn.Sequential(*layers, head)


def loss(pred, xy):
    uv = (xy - ORIGIN) / CELL
    col, row = uv.floor().long().T
    b = torch.arange(len(xy))
    # A small Gaussian softens the background penalty near each centre.
    axis = torch.arange(SIDE)
    d2 = (axis - col[:, None]).square()[:, None, :] + (axis - row[:, None]).square()[
        :, :, None
    ]
    target = torch.exp(-d2 / (2 * (5 / 6) ** 2))
    p = pred[:, 0].sigmoid().clamp(1e-5, 1 - 1e-5)
    positive = -(1 - p).square() * p.log()
    negative = -((1 - target) ** 4) * p.square() * torch.log1p(-p)
    heat = torch.where(d2 == 0, positive, negative).sum() / len(xy)
    # Learn offsets only at the labelled centre, even when the model misses it.
    offset = pred[b, 1:, row, col]
    error = (offset - (uv - uv.floor())).abs().sum(1).mean()
    return heat + 0.25 * error


@torch.no_grad()
def decode(pred):
    # Exactly one car per scene, so keep one peak and read its offsets.
    peak = pred[:, 0].flatten(1).argmax(1)
    row, col = peak // SIDE, peak % SIDE
    offset = pred[torch.arange(len(peak)), 1:, row, col]
    return ORIGIN + CELL * (torch.stack([col, row], 1) + offset)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    train_x, train_y = examples(512, seed=1)
    val_x, val_y = examples(128, seed=2)
    scene, points = scan(torch.tensor([[14.0, 0.2]]))
    example = rasterise(scene, points, 1)
    print(f"Lead car: {len(points)} returns in {example.count_nonzero()} cells")
    # Change the unobserved length but keep the rear at x = 11.7 m.
    other, longer = scan(torch.tensor([[15.6, 0.2]]), length=7.8)
    torch.testing.assert_close(points, longer)
    torch.testing.assert_close(example, rasterise(other, longer, 1))
    print("Same input grid for centres at 14.0 m and 15.6 m")
    model = detector()
    optim = torch.optim.Adam(model.parameters(), lr=0.003)
    for step in range(301):
        if step in (0, 30, 100, 300):
            model.eval()
            with torch.no_grad():
                err = (decode(model(val_x)) - val_y).norm(dim=1)
                x, y = decode(model(example))[0]
                print(
                    f"Step {step:3d}   median error {err.quantile(0.5):.3f} m"
                    f"   lead car ({x:.2f}, {y:.2f}) m"
                )
        if step == 300:
            break
        model.train()
        ids = torch.randint(len(train_x), (16,))
        optim.zero_grad()
        objective = loss(model(train_x[ids]), train_y[ids])
        objective.backward()
        optim.step()


if __name__ == "__main__":
    main()

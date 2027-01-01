"""Equivariance and invariance tests for the GATr models. They hold for any weights, so none are loaded.

    python -m tests.test_equivariance

Equivariant: multivector features transform with the input, f(u x u^-1) = u f(x) u^-1.
Invariant: scalar outputs (the predicted property) do not change at all.

The sensitivity checks matter as much as the invariance checks: a model that ignores atom
positions is trivially invariant, so moving one atom must change the output by far more
than rotating the whole crystal does.
"""
import contextlib
import io
import sys

import torch

with contextlib.redirect_stdout(io.StringIO()):
    from torch_geometric.data import Batch, Data

    from gatr.GATr import GATrEncoder, GATrModel
    from gatr.flow_matching import GATrVelocityModel
    from gatr.GeoBiLinear import CAYLEY_TABLE

from gatr.pga import point_to_mv

# sign of each component under reversion (u^-1 of a unit versor) and grade involution
REVERSE = torch.tensor([1.0] * 5 + [-1.0] * 10 + [1.0])
INVOLUTION = torch.tensor([1.0] + [-1.0] * 4 + [1.0] * 6 + [-1.0] * 4 + [1.0])
# blade positions (see pga.py)
ONE, E1, E01, E02, E03, E12, E13, E23 = 0, 2, 5, 6, 7, 8, 9, 10


def geometric_product(a, b):
    return torch.einsum("...i,...j,ijk->...k", a, b, CAYLEY_TABLE)


def act(versor, x, odd=False):
    """Apply a rotor, translator (even) or reflection (odd) to multivectors: u x u^-1."""
    if odd:
        x = x * INVOLUTION
    return geometric_product(geometric_product(versor, x), versor * REVERSE)


def rotor(angle, axis):
    """Rotation by `angle` about the unit vector `axis`."""
    u = torch.zeros(16)
    s = torch.sin(torch.tensor(angle / 2.0))
    u[ONE] = torch.cos(torch.tensor(angle / 2.0))
    u[E23], u[E13], u[E12] = -s * axis[0], s * axis[1], -s * axis[2]
    return u


def translator(shift):
    u = torch.zeros(16)
    u[ONE] = 1.0
    u[E01], u[E02], u[E03] = -shift[0] / 2, -shift[1] / 2, -shift[2] / 2
    return u


def mirror():
    """Reflection x -> -x."""
    u = torch.zeros(16)
    u[E1] = 1.0
    return u


def rotation(seed=0, angle=None):
    """Proper rotation about a random axis, by a random angle unless one is given."""
    g = torch.Generator().manual_seed(seed)
    if angle is None:
        angle = float(torch.rand(1, generator=g)) * 6.2831853
    axis = torch.randn(3, generator=g)
    axis = axis / axis.norm()
    K = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return torch.matrix_exp(angle * K)


def crystal(n_atoms=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    xyz = torch.rand(n_atoms, 3, generator=g) * 6 - 3
    features = torch.rand(n_atoms, 7, generator=g)
    return xyz, features


def property_model(seed=0, channels=(8, 16), heads=2, layers=2):
    torch.manual_seed(seed)
    return GATrModel(*channels, heads, layers, n_tasks=1).eval()


def velocity_model(seed=0):
    torch.manual_seed(seed)
    return GATrVelocityModel(GATrEncoder(8, 16, 2, 1), freeze_encoder=False).eval()


@torch.no_grad()
def embed(model, xyz, features, batch=None):
    """Graph embedding (the input of the property head), one row per crystal."""
    batch = torch.zeros(len(xyz), dtype=torch.long) if batch is None else batch
    return model.encoder(point_to_mv(xyz), features, batch)


@torch.no_grad()
def node_features(model, atom_mvs, features):
    """Per-atom multivector features of the encoder, (atoms, channels, 16)."""
    batch = torch.zeros(len(atom_mvs), dtype=torch.long)
    return model.encoder(atom_mvs, features, batch, return_node_mvs=True)[2]


def equivariance_error(model, xyz, features, versor, odd=False):
    """(error of f(u x u^-1) against u f(x) u^-1, how much the features changed)."""
    atoms = point_to_mv(xyz)
    base = node_features(model, atoms, features)
    after = node_features(model, act(versor, atoms, odd), features)
    return relative(act(versor, base, odd), after), relative(base, after)


@torch.no_grad()
def velocities(model, frac, cell, features):
    batch = Batch.from_data_list([Data(x=features)])
    return model.velocity_in_cell(frac, cell, torch.tensor([0.4]), batch)


def relative(a, b):
    return float((a - b).norm() / a.norm().clamp(min=1e-12))


def check(name, value, limit, above=False):
    ok = value > limit if above else value < limit
    print(f"{'PASS' if ok else 'FAIL'}  {name:<48} {value:.2e}  ({'>' if above else '<'} {limit:.0e})")
    return ok


def main():
    model = property_model()
    xyz, features = crystal()
    base = embed(model, xyz, features)
    moved = xyz.clone()
    moved[0] += torch.tensor([0.5, -0.3, 0.4])
    R, shift = rotation(1), torch.tensor([2.0, -1.0, 3.0])
    other_xyz, other_features = crystal(seed=7)
    pair = embed(model, torch.cat([xyz, other_xyz]), torch.cat([features, other_features]),
                 torch.arange(2).repeat_interleave(8))
    invariance = [relative(base, embed(model, xyz @ R.T, features)), relative(base, embed(model, xyz + shift, features))]
    results = [
        check("property: rotation", invariance[0], 2e-5),
        check("property: translation", invariance[1], 2e-5),
        check("property: unchanged by another crystal in batch", relative(base, pair[:1]), 2e-5),
        check("property: moving one atom changes it", relative(base, embed(model, moved, features)),
              50 * max(invariance + [1e-7]), above=True),
    ]

    axis = torch.tensor([0.48, -0.6, 0.64])
    motions = [("rotation", rotor(1.1, axis), False), ("translation", translator(shift), False),
               ("reflection", mirror(), True)]
    for name, versor, odd in motions:
        error, change = equivariance_error(model, xyz, features, versor, odd)
        results += [check(f"multivectors: {name} equivariance", error, 2e-5),
                    check(f"multivectors: {name} does change them", change, 1e-2, above=True)]

    flow = velocity_model()
    frac = torch.rand(8, 3, generator=torch.Generator().manual_seed(2))
    cell = torch.tensor([[4.0, 0.0, 0.0], [0.8, 4.5, 0.0], [0.5, 0.7, 5.0]])
    v, V = velocities(flow, frac, cell[None], features)
    v_rot, V_rot = velocities(flow, frac, (cell @ R.T)[None], features)
    frac_moved = frac.clone()
    frac_moved[0] += 0.15
    v_moved, _ = velocities(flow, frac_moved, cell[None], features)
    results += [
        check("flow: atom velocities under rotation", relative(v, v_rot), 1e-3),
        check("flow: lattice velocity under rotation", relative(V, V_rot), 1e-3),
        check("flow: moving one atom changes the velocities", relative(v, v_moved), 1e-2, above=True),
    ]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

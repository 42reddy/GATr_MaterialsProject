"""Conventions of G(3,0,1) shared by the whole model.

Component order is by grade, which every layer assumes:

    0       1-4          5-10                        11-14                    15
    1       e0 e1 e2 e3  e01 e02 e03 e12 e13 e23     e012 e013 e023 e123      e0123

A point (x, y, z) is the trivector  e123 - x e023 + y e013 - z e012.
"""
import torch


def point_to_mv(xyz):
    """(..., 3) Cartesian positions -> (..., 16) PGA points."""
    mv = xyz.new_zeros(*xyz.shape[:-1], 16)
    mv[..., 11] = -xyz[..., 2]
    mv[..., 12] = xyz[..., 1]
    mv[..., 13] = -xyz[..., 0]
    mv[..., 14] = 1.0
    return mv


def mv_to_vector(mv):
    """Euclidean part of the trivector components, (..., 16) -> (..., 3); inverse of point_to_mv."""
    return torch.stack([-mv[..., 13], mv[..., 12], -mv[..., 11]], dim=-1)


def upgrade_graphs(graphs):
    """Re-embed atoms of graphs cached before the layout fix (mp_data.pt, piezo_data.pt).

    The old layout was [11] = 1, [12:15] = (x, y, z). Graphs already in the new layout are untouched.
    """
    for g in graphs:
        mv = g.node_mvs
        if torch.all(mv[:, 11] == 1) and torch.all(mv[:, :11] == 0):
            g.node_mvs = point_to_mv(mv[:, 12:15])
    return graphs

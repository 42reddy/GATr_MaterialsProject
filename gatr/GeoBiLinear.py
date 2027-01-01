from kingdon import Algebra
import torch
import torch.nn as nn


def _build_table(op):
    """
    (16, 16, 16) table of a product of basis blades, in the grade order of pga.py.

    kingdon numbers blades by bitmask (1, e0, e1, e01, e2, ...), so its indices
    are mapped to grade order (1, e0, e1, e2, e3, e01, ...) by blade name.
    """
    alg = Algebra(3, 0, 1)
    bits = list(alg.canon2bin.values())          # kingdon lists names by grade
    position = {b: i for i, b in enumerate(bits)}
    basis = [alg.multivector({b: 1.0}) for b in bits]

    table = torch.zeros(16, 16, 16)
    for i in range(16):
        for j in range(16):
            for k, val in op(basis[i], basis[j]).items():
                table[i, j, position[k]] = float(val)

    return table


def build_cayley_table_kingdon():
    """Geometric product table for G(3,0,1)."""
    return _build_table(lambda a, b: a * b)


def build_outer_product_table_kingdon():
    """Outer (wedge) product table for G(3,0,1)."""
    return _build_table(lambda a, b: a ^ b)


# precompute once at module level
print("Building Cayley tables...")
CAYLEY_TABLE = build_cayley_table_kingdon()
OUTER_PRODUCT_TABLE = build_outer_product_table_kingdon()
print("Done.")

# right complement: blade i pairs with blade 15 - i, signed so that  b_i ∧ dual(b_i) = e0123
DUAL_SIGNS = OUTER_PRODUCT_TABLE[torch.arange(16), 15 - torch.arange(16), 15]


def geometric_product(x, y):
    """
    x, y   : (B, N, C, 16)
    returns : (B, N, C, 16)
    """
    cayley = CAYLEY_TABLE.to(x.device)
    return torch.einsum('...i, ...j, ijk -> ...k', x, y, cayley)


def outer_product(x, y):
    """
    x, y   : (B, N, C, 16)
    returns : (B, N, C, 16)
    """
    table = OUTER_PRODUCT_TABLE.to(x.device)
    return torch.einsum('...i, ...j, ijk -> ...k', x, y, table)


def dual(x):
    """
    Dual in G(3,0,1) — signed complement, maps grade k to grade 4 - k.
    x: (B, N, C, 16)
    returns: (B, N, C, 16)
    """
    return (x * DUAL_SIGNS.to(x.device, x.dtype)).flip(-1)


def undual(x):
    """Inverse of dual."""
    return x.flip(-1) * DUAL_SIGNS.to(x.device, x.dtype)


def equi_join(x, y, z):
    """
    Equivariant join: z₀₁₂₃ · (x* ∧ y*)*

    x, y, z : (B, N, C, 16)
    returns  : (B, N, C, 16)
    """
    # pseudoscalar component of z → (B, N, C, 1)
    z_pseudo = z[..., 15:16]

    # dual → outer product → dual
    result = z_pseudo * undual(outer_product(dual(x), dual(y)))

    return result


class GeoBilinear(nn.Module):
    def __init__(self):
        super().__init__()
        # fixed algebra, not learned: kept out of checkpoints so a file can never overwrite it
        self.register_buffer('cayley', CAYLEY_TABLE, persistent=False)
        self.register_buffer('outer', OUTER_PRODUCT_TABLE, persistent=False)

        # precompute sparse indices at init — do this ONCE
        cayley_idx, cayley_val = self._sparse_entries(CAYLEY_TABLE)
        outer_idx, outer_val = self._sparse_entries(OUTER_PRODUCT_TABLE)

        self.register_buffer('cayley_idx', cayley_idx, persistent=False)
        self.register_buffer('cayley_val', cayley_val, persistent=False)
        self.register_buffer('outer_idx', outer_idx, persistent=False)
        self.register_buffer('outer_val', outer_val, persistent=False)

    def _sparse_entries(self, table):
        """Extract nonzero (i, j, k, value) entries from a 16x16x16 table."""
        idx = torch.nonzero(table, as_tuple=False)  # (nnz, 3)
        val = table[idx[:, 0], idx[:, 1], idx[:, 2]]  # (nnz,)
        return idx, val

    def _sparse_product(self, x, y, idx, val):
        """
        Sparse geometric product.
        x, y : (..., 16)
        Only computes nonzero blade multiplications.
        """
        i, j, k = idx[:, 0], idx[:, 1], idx[:, 2]

        # for each nonzero entry: contribution = val * x[...,i] * y[...,j]
        contrib = val * x[..., i] * y[..., j]  # (..., nnz)

        out = torch.zeros_like(x)
        # scatter contributions into output blade k
        out.scatter_add_(-1, k.expand_as(contrib), contrib)
        return out

    def forward(self, x, y, z):
        gp = self._sparse_product(x, y, self.cayley_idx, self.cayley_val)
        ej = self._equi_join(x, y, z)
        return torch.cat([gp, ej], dim=-2)

    def _equi_join(self, x, y, z):
        z_pseudo = z[..., 15:16]
        wx = self._sparse_product(
            dual(x), dual(y),
            self.outer_idx, self.outer_val
        )
        return z_pseudo * undual(wx)


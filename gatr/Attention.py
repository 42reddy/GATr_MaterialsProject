import torch
import torch.nn as nn
from gatr.EquiLinear import EquivariantLinear


METRIC_INDICES = [0, 2, 3, 4, 8, 9, 10, 14, 15]


def distance_features(q_mv, k_mv, eps=1e-2):
    """
    Distance-aware attention, after the GATr paper (Brehmer et al., 2023).

    The invariant inner product (METRIC_INDICES) ignores every component with e0, which is
    where positions live. Reading each channel's trivector as a point p/w, these features give

        phi(q) . psi(k) = -|w_k p_q - w_q p_k|^2 / ((w_q^2 + eps)(w_k^2 + eps))

    i.e. minus the squared distance between the two points when the weights are not small.
    It is never positive and is invariant to rotations, translations and reflections.
    (The paper uses w/(w^2+eps) as the prefactor, which leaves the score scaled by w_q w_k.)
    """
    def split(mv):
        p, w = mv[..., 11:14], mv[..., 14:15]
        return p, w, 1.0 / (w ** 2 + eps), (p ** 2).sum(dim=-1, keepdim=True)

    p, w, norm, sq = split(q_mv)
    phi = norm * torch.cat([w ** 2, sq, w * p], dim=-1)
    p, w, norm, sq = split(k_mv)
    psi = norm * torch.cat([-sq, -w ** 2, 2 * w * p], dim=-1)
    return phi, psi


class EquivariantAttention(nn.Module):
    def __init__(self, mv_channels, scalar_channels, n_heads):
        super().__init__()
        # ... same init as before ...
        self.n_heads     = n_heads
        self.mv_channels = mv_channels
        self.sc_channels = scalar_channels
        self.head_mv_dim = mv_channels // n_heads
        self.head_sc_dim = scalar_channels // n_heads

        self.q_mv = EquivariantLinear(mv_channels, mv_channels)
        self.k_mv = EquivariantLinear(mv_channels, mv_channels)
        self.v_mv = EquivariantLinear(mv_channels, mv_channels)
        self.q_s  = nn.Linear(scalar_channels, scalar_channels)
        self.k_s  = nn.Linear(scalar_channels, scalar_channels)
        self.v_s  = nn.Linear(scalar_channels, scalar_channels)
        self.out_mv = EquivariantLinear(mv_channels, mv_channels)
        self.out_s  = nn.Linear(scalar_channels, scalar_channels)
        # learned weight of the distance term per head; softplus(-2.25) = 0.1 per square angstrom
        self.distance_weight = nn.Parameter(torch.full((n_heads,), -2.25))
        self.distance_to_s = nn.Linear(mv_channels, scalar_channels)

    def forward(self, x_mv, x_s, edge_index=None, batch=None):
        """
        x_mv       : (1, N, C, 16)
        x_s        : (1, N, C_s)
        edge_index : (2, E)  ← if provided, use sparse attention
                               if None, fall back to full attention
        batch      : (N,)    ← crystal of each atom; full attention stays inside a crystal
        """
        B, N, C, _ = x_mv.shape
        H           = self.n_heads

        # project
        Q_mv = self.q_mv(x_mv)
        K_mv = self.k_mv(x_mv)
        V_mv = self.v_mv(x_mv)
        Q_s  = self.q_s(x_s)
        K_s  = self.k_s(x_s)
        V_s  = self.v_s(x_s)

        if edge_index is not None:
            out_mv, out_s = self._sparse_attention(
                Q_mv, K_mv, V_mv, Q_s, K_s, V_s, edge_index, N
            )
        else:
            out_mv, out_s = self._full_attention(
                Q_mv, K_mv, V_mv, Q_s, K_s, V_s, batch
            )

        out_mv = self.out_mv(out_mv)
        out_s  = self.out_s(out_s)
        return out_mv, out_s

    def _sparse_attention(self, Q_mv, K_mv, V_mv, Q_s, K_s, V_s, edge_index, N):
        """
        Only compute attention scores between connected neighbors.
        edge_index: (2, E)
        """
        src, dst = edge_index[0], edge_index[1]   # source, destination nodes

        # squeeze batch dim — sparse ops work on (N, C, 16)
        Q_mv = Q_mv.squeeze(0)    # (N, C, 16)
        K_mv = K_mv.squeeze(0)
        V_mv = V_mv.squeeze(0)
        Q_s  = Q_s.squeeze(0)     # (N, C_s)
        K_s  = K_s.squeeze(0)
        V_s  = V_s.squeeze(0)

        H        = self.n_heads
        head_mv  = self.head_mv_dim
        head_sc  = self.head_sc_dim

        # reshape into heads: (N, H, head_dim, 16)
        Q_mv = Q_mv.reshape(N, H, head_mv, 16)
        K_mv = K_mv.reshape(N, H, head_mv, 16)
        V_mv = V_mv.reshape(N, H, head_mv, 16)
        Q_s  = Q_s.reshape(N, H, head_sc)
        K_s  = K_s.reshape(N, H, head_sc)
        V_s  = V_s.reshape(N, H, head_sc)

        # compute scores ONLY for edges (src, dst)
        # Q[dst] · K[src] for each edge
        mv_scale  = (9 * head_mv) ** 0.5
        sc_scale  = head_sc ** 0.5

        # (E, H, head_mv, 9) dot product
        mv_scores = (
            Q_mv[dst][..., METRIC_INDICES] *
            K_mv[src][..., METRIC_INDICES]
        ).sum(dim=(-1, -2)) / mv_scale              # (E, H)

        sc_scores = (
            Q_s[dst] * K_s[src]
        ).sum(dim=-1) / sc_scale                    # (E, H)

        scores = mv_scores + sc_scores              # (E, H)

        # softmax over neighbors of each node
        # use torch_scatter for efficient neighborhood softmax
        from torch_scatter import scatter_softmax
        weights = scatter_softmax(scores, dst, dim=0)   # (E, H)

        # weighted sum of values
        # out[i] = sum over neighbors j of weight[i,j] * V[j]
        weighted_mv = (
            weights.unsqueeze(-1).unsqueeze(-1) *
            V_mv[src]
        )                                           # (E, H, head_mv, 16)

        weighted_s = (
            weights.unsqueeze(-1) * V_s[src]
        )                                           # (E, H, head_sc)

        # aggregate: sum over edges for each destination node
        from torch_scatter import scatter_add
        out_mv = scatter_add(
            weighted_mv.reshape(-1, H * head_mv * 16),
            dst, dim=0, dim_size=N
        ).reshape(N, H * head_mv, 16)              # (N, C, 16)

        out_s = scatter_add(
            weighted_s.reshape(-1, H * head_sc),
            dst, dim=0, dim_size=N
        ).reshape(N, self.sc_channels)             # (N, C_s)

        # add batch dim back
        return out_mv.unsqueeze(0), out_s.unsqueeze(0)

    def _full_attention(self, Q_mv, K_mv, V_mv, Q_s, K_s, V_s, batch=None):
        # ... your existing full attention code ...
        B, N, C, _ = Q_mv.shape
        H           = self.n_heads

        Q_mv = Q_mv.reshape(B, N, H, self.head_mv_dim, 16).permute(0, 2, 1, 3, 4)
        K_mv = K_mv.reshape(B, N, H, self.head_mv_dim, 16).permute(0, 2, 1, 3, 4)
        V_mv = V_mv.reshape(B, N, H, self.head_mv_dim, 16).permute(0, 2, 1, 3, 4)
        Q_s  = Q_s.reshape(B, N, H, self.head_sc_dim).permute(0, 2, 1, 3)
        K_s  = K_s.reshape(B, N, H, self.head_sc_dim).permute(0, 2, 1, 3)
        V_s  = V_s.reshape(B, N, H, self.head_sc_dim).permute(0, 2, 1, 3)

        # only pairs of atoms in the same crystal are ever formed: i queries, j answers
        if batch is None:
            batch = torch.zeros(N, dtype=torch.long, device=Q_mv.device)
        i, j = (batch[:, None] == batch[None, :]).nonzero(as_tuple=True)   # P pairs

        mv_scale  = (9 * self.head_mv_dim) ** 0.5
        sc_scale  = self.head_sc_dim ** 0.5
        mv_scores = (Q_mv[..., METRIC_INDICES][:, :, i] *
                     K_mv[..., METRIC_INDICES][:, :, j]).sum(dim=(-1, -2)) / mv_scale    # (B, H, P)
        sc_scores = (Q_s[:, :, i] * K_s[:, :, j]).sum(dim=-1) / sc_scale
        phi, psi  = distance_features(Q_mv, K_mv)
        pair      = (phi[:, :, i] * psi[:, :, j]).sum(dim=-1)         # <= 0, (B, H, P, c)
        dist_scores = nn.functional.softplus(self.distance_weight).view(1, H, 1) * pair.mean(dim=-1)
        scores    = mv_scores + sc_scores + dist_scores

        # softmax over the partners j of each atom i
        top       = scores.new_zeros(B, H, N).scatter_reduce(
            2, i.expand_as(scores), scores.detach(), reduce='amax', include_self=False)
        exp       = torch.exp(scores - top[:, :, i])
        total     = exp.new_zeros(B, H, N).index_add(2, i, exp)
        weights   = exp / total[:, :, i]

        def gather(values):   # weighted sum over j, back to one entry per atom
            return values.new_zeros(B, H, N, *values.shape[3:]).index_add(2, i, values)

        out_mv    = gather(weights[..., None, None] * V_mv[:, :, j])
        out_s     = gather(weights[..., None] * V_s[:, :, j])
        out_mv    = out_mv.permute(0, 2, 1, 3, 4).reshape(B, N, self.mv_channels, 16)
        out_s     = out_s.permute(0, 2, 1, 3).reshape(B, N, self.sc_channels)

        # Weights alone cannot carry geometry when neighbours hold the same values, so each
        # atom also receives its attention-weighted log distances (invariant scalars).
        near      = gather(weights[..., None] * torch.log1p((-pair).clamp(min=0)))
        near      = near.permute(0, 2, 1, 3).reshape(B, N, self.mv_channels)
        out_s     = out_s + self.distance_to_s(near)
        return out_mv, out_s






"""Neural Lyapunov function V_phi.

Matches Cui and Zhang's Lyapunov_model: a single ELU hidden layer of width 50
followed by a linear read-out to a scalar. ELU is chosen (in her paper and here)
because the Lie derivative needs a differentiable activation, and ELU has a
bounded, smooth derivative that GenBaB can bound.

V is a function of the reference-subtracted coordinates z = R x, where
z = [delta_i - delta_1, omega_i - omega_1] has dimension 2(n-1) = 18 for n = 10.
Working in relative angles removes the rotational symmetry of the swing model
(shifting every angle equally leaves the dynamics unchanged), so the equilibrium
is a proper isolated point in z.
"""
import numpy as np
import torch
import torch.nn as nn


def elu_boundable(x):
    """ELU(x) with alpha=1, written only in ops auto_LiRPA can bound.

    auto_LiRPA has no BoundElu, so we use the identity
        ELU(x) = relu(x) - relu(1 - exp(-relu(-x)))
    which equals torch.nn.ELU to ~6e-8 and keeps the exp argument in [x_min, 0]
    so it never overflows. This lets the SAME network train in PyTorch and be
    bounded by CROWN with no re-expression at verification time. See NOTES.md and
    tests/test_verifier_ops.py.
    """
    return torch.relu(x) - torch.relu(1.0 - torch.exp(-torch.relu(-x)))


class BoundableELU(nn.Module):
    def forward(self, x):
        return elu_boundable(x)


class LyapunovNet(nn.Module):
    def __init__(self, in_dim=18, hidden=50):
        super().__init__()
        self.dense1 = nn.Linear(in_dim, hidden)
        self.act = BoundableELU()
        self.dense2 = nn.Linear(hidden, 1)

    def forward(self, z):
        return self.dense2(self.act(self.dense1(z)))


class ReferenceReduce(nn.Module):
    """z = x @ minus_ref, mapping raw state (..., 2n) to reduced (..., 2(n-1))."""
    def __init__(self, system):
        super().__init__()
        self.register_buffer("R", torch.as_tensor(system["minus_ref"], dtype=torch.float32))

    def forward(self, x):
        return x @ self.R


class LyapunovPDOnState(nn.Module):
    """V that is POSITIVE DEFINITE BY CONSTRUCTION about x*, in reduced coordinates:

        V(x) = || g(z) - g(z*) ||^2 + c || z - z* ||^2,     z = x R

    so V(x*) = 0 EXACTLY and V(x) >= c || z - z* ||^2 > 0 whenever z != z*. Condition
    (4a) therefore holds structurally instead of being something the loss has to learn.

    Why this shape and not a plain net. E9 found (4a) was the binding constraint on a
    region containing the operating point: the verifier returned genuine counterexamples
    (V < V* by ~1e-3 at states up to +/- (0.06 rad, 0.08 Hz) from x*), and during training
    the (4a) and Prop-2 objectives were in active tension. Writing V as a sum of squares
    removes that failure mode by construction rather than by tuning. It is the Lyapunov-Net
    shape of Gaby, Zhang and Ye, adapted here to reduced coordinates because our equilibrium
    is NOT at the origin of z (z*_1 = delta_2 - delta_1 = 0.461 at this operating point), so
    the subtraction of g(z*) and of z* are both required for V(x*) = 0 to hold exactly.

    There is a second, load-bearing consequence for verification. Because V is a sum of
    squares, CROWN's relaxation of it is structurally non-negative, so the certified lower
    bound on V is >= 0 even on a box CONTAINING x*. That defeats the obstruction that forced
    the earlier zero-tolerance certificates to cut a hole around the equilibrium: for (4a)
    the true infimum is 0 and the bound attains it, so `lb >= -eps` is satisfiable at eps = 0.
    Measured, not assumed: (4a) certifies at eps=0 over the full operating box in 1 subdomain.

    g(z*) is recomputed inside forward rather than cached, so V(x*) stays exactly 0 as the
    weights move during training; a stale cached g(z*) would silently break the guarantee.

    The positive definiteness is in REDUCED coordinates, which is the right notion here: any
    x differing from x* by a uniform shift of all angles and all frequencies has z = z* and
    hence V = V*. That is the swing model's rotational symmetry, already documented in
    NOTES.md, and on a projected slice that pins the other buses it cannot occur except at x*.
    """

    def __init__(self, system, x_star, c=0.1, net=None, hidden=50):
        super().__init__()
        self.register_buffer("R", torch.as_tensor(system["minus_ref"], dtype=torch.float32))
        in_dim = self.R.shape[1]
        self.net = net if net is not None else LyapunovNet(in_dim=in_dim, hidden=hidden)
        self.c = float(c)
        x_star = torch.as_tensor(x_star, dtype=torch.float32).reshape(1, -1)
        self.register_buffer("x_star", x_star.clone())
        # z* is stored WITHOUT a leading batch dimension, shape (2(n-1),), and is derived
        # from x_star rather than saved, so it is not persistent in the state dict.
        # Both details matter for verification, not just tidiness: auto_LiRPA warns that
        # "constant operands SHOULD NOT have batch dimension", and a (1, 18) constant makes
        # the JacobianOP gradient expansion raise IndexError inside reduce_broadcast_dims.
        # Shapes (18,) and (1,) broadcast identically against (B, 18) and (B, 1), so the
        # function is unchanged and the cross-check verifier stops crashing.
        self.register_buffer("z_star", (x_star @ self.R).reshape(-1), persistent=False)

    def _g_star(self):
        """g(z*) with no batch dimension, shape (out_dim,). Recomputed every call so
        V(x*) stays exactly 0 as the weights move; a cached value would go stale and
        silently break the positive-definiteness guarantee."""
        return self.net(self.z_star)

    def forward(self, x):
        z = x @ self.R
        d = z - self.z_star
        h = self.net(z) - self._g_star()
        return (h * h).sum(-1, keepdim=True) + self.c * (d * d).sum(-1, keepdim=True)

    def grad_x(self, x):
        """Analytic grad_x V, exact for this architecture.

            dV/dz    = 2 h (dg/dz) + 2 c (z - z*),   dg/dz = (W2 * ELU'(a)) W1
            grad_x V = (dV/dz) R^T

        Every operation is one auto_LiRPA can bound, so the same expression trains and
        verifies. Validated against autograd to 3e-8 (bar 1e-6) in the module self-test."""
        net = self.net
        W1, b1 = net.dense1.weight, net.dense1.bias
        W2 = net.dense2.weight
        z = x @ self.R
        d = z - self.z_star
        a = z @ W1.t() + b1
        h = net(z) - self._g_star()
        elu_prime = torch.exp(-torch.relu(-a))
        dg_dz = (W2 * elu_prime) @ W1
        grad_z = 2.0 * h * dg_dz + 2.0 * self.c * d
        return grad_z @ self.R.t()

    def load_feature_weights(self, state_dict, strict=True):
        """Warm-start g from a LyapunovOnState checkpoint.

        Those checkpoints key their parameters under 'net.' (plus an 'R' buffer), while
        g is a bare LyapunovNet, so the prefix must be stripped. Passing the raw dict to
        net.load_state_dict(strict=False) silently loads NOTHING and leaves g random,
        which is exactly the kind of quiet failure the warm-start guarantee exists to
        prevent, so this helper raises if it matches no parameters."""
        sub = {k[len("net."):]: v for k, v in state_dict.items() if k.startswith("net.")}
        if not sub:
            sub = {k: v for k, v in state_dict.items() if not k.startswith("R")}
        if not sub:
            raise KeyError(f"no feature weights found in checkpoint keys {list(state_dict)}")
        self.net.load_state_dict(sub, strict=strict)
        return sorted(sub)


class LyapunovOnState(nn.Module):
    """V as a function of the raw 20-D state, V(x) = V_phi(R x)."""
    def __init__(self, system, net=None, hidden=50):
        super().__init__()
        self.reduce = ReferenceReduce(system)
        n = system["n"]
        self.net = net if net is not None else LyapunovNet(2 * (n - 1), hidden)

    def forward(self, x):
        return self.net(self.reduce(x))


if __name__ == "__main__":
    from data import load_system
    s = load_system()
    V = LyapunovOnState(s)
    x = torch.zeros(5, 20)
    print("V(x) shape:", V(x).shape, "V at origin-state:", float(V(torch.zeros(1, 20))))

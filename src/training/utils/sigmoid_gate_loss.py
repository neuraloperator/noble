import math
import warnings
import torch
import torch.nn as nn

class SigmoidGatedLpLoss(nn.Module):
    """SigmoidGatedLpLoss provides an Lp norm plus a soft-gated threshold penalty.

    Total loss = base_Lp(x, y) + w * soft_threshold_Lp(x, y).

    The threshold region is selected via a smooth sigmoid gate,
    g(y) = sigmoid((y - threshold) / sharpness).

    Note that the absolute base term always averages over the spatial dimensions.
    The relative base term and the gated term do not use quadrature.

    .. note::
        In function space, the Lp norm is an integral over the
        entire domain. To ensure the norm converges to the integral,
        the absolute term scales the matrix norm by quadrature weights
        along each spatial dimension.

        If no quadrature is passed at a call to ``abs``, a regular
        discretization is assumed and ``1 / measure`` is taken as the
        quadrature weights.

    Parameters
    ----------
    d : int, optional
        dimension of data on which to compute, by default 1
    p : int, optional
        order of L-norm, by default 2
        L-p norm: [\\sum_{i=0}^n (x_i - y_i)**p] ** (1/p)
    w : float, optional
        weight on the gated threshold term, by default 1.0
    threshold : float, optional
        center of the sigmoid gate, by default -0.02
    sharpness : float, optional
        width of the sigmoid gate, by default 0.05.
        Smaller values make the gate steeper.
    measure : float or list, optional
        measure of the domain, by default 1.0
        either single scalar for each dim, or one per dim

        .. note::
            To perform quadrature, the absolute term scales ``measure`` by the size
            of each spatial dimension of ``x``, and multiplies them with
            ||x-y||, such that the final norm is a scaled average over the spatial
            dimensions of ``x``.
    reduction : str, optional
        whether to reduce across the batch and channel dimensions
        by summing ('sum') or averaging ('mean')

        .. warning::
            The absolute base term always reduces over the spatial dimensions
            according to ``self.measure``.
            `reduction` only applies to the batch and channel dimensions.
    eps : float, optional
        small number added to the denominator for numerical stability when using the relative loss
    """

    def __init__(
        self,
        d: int = 1,
        p: int = 2,
        w: float = 1.0,
        threshold: float = -0.02,
        sharpness: float = 0.05,
        measure=1.0,           
        reduction: str = "sum",
        eps: float = 1e-8,
    ):
        super().__init__()
        self.d = d
        self.p = p
        self.w = w
        self.threshold = threshold
        self.sharpness = sharpness
        self.reduction = reduction
        self.eps = eps

        if isinstance(measure, float):
            self.measure = [measure] * self.d
        else:
            self.measure = measure

    @property
    def name(self) -> str:
        return f"SigmoidGatedL{self.p}_{self.d}Dloss"

    def uniform_quadrature(self, x):
        """
        uniform_quadrature creates quadrature weights
        scaled by the spatial size of ``x`` to ensure that
        the absolute term computes the average over spatial dims.

        Parameters
        ----------
        x : torch.Tensor
            input data

        Returns
        -------
        quadrature : list
            list of quadrature weights per-dim
        """
        quadrature = [0.0] * self.d
        for j in range(self.d, 0, -1):
            quadrature[-j] = self.measure[-j] / x.size(-j)

        return quadrature

    def reduce_all(self, x):
        """
        reduce x across the batch according to `self.reduction`

        Parameters
        ----------
        x: torch.Tensor
            inputs
        """
        if self.reduction == "sum":
            x = torch.sum(x)
        else:
            x = torch.mean(x)

        return x

    def soft_threshold_lp(self, x, y, take_root=True, relative=False):
        """
        soft_threshold_lp computes a sigmoid gated Lp term.

        Gate: g(y) = sigmoid((y - threshold) / sharpness).

        The numerator sum is Σ g(y) |x - y|^p over the last ``d`` dimensions.
        If ``relative`` is True, the denominator sum is Σ g(y) |y|^p.
        Otherwise it is Σ g(y).

        If ``take_root`` is True and ``p != 1``, ``eps`` is added after the
        p-th root: num**(1/p) / (denom**(1/p) + eps).
        Otherwise ``eps`` is added to the sum: num / (denom + eps).

        Parameters
        ----------
        x : torch.Tensor
            inputs
        y : torch.Tensor
            targets
        take_root : bool, optional
            whether to take the p-th root of the norm, by default True
        relative : bool, optional
            whether to normalize by the gated target, by default False.
            Otherwise normalize by the sum of the gate.
        """
        diff_flat = torch.flatten(x, start_dim=-self.d) - torch.flatten(y, start_dim=-self.d)
        y_flat = torch.flatten(y, start_dim=-self.d)
        gate = torch.sigmoid((y_flat - self.threshold) / self.sharpness)

        if self.p == 1:
            diff = torch.sum(gate * torch.abs(diff_flat), dim=-1, keepdim=False)
            if relative:
                ynorm = torch.sum(gate * torch.abs(y_flat), dim=-1, keepdim=False)
            else:
                ynorm = torch.sum(gate, dim=-1, keepdim=False)
        elif self.p % 2 == 0:  
            diff = torch.sum(gate * (diff_flat ** self.p), dim=-1, keepdim=False)
            if relative:
                ynorm = torch.sum(gate * (y_flat ** self.p), dim=-1, keepdim=False)
            else:
                ynorm = torch.sum(gate, dim=-1, keepdim=False)
        else:
            diff = torch.sum(gate * (torch.abs(diff_flat) ** self.p), dim=-1, keepdim=False)
            if relative:
                ynorm = torch.sum(gate * (torch.abs(y_flat) ** self.p), dim=-1, keepdim=False)
            else:
                ynorm = torch.sum(gate, dim=-1, keepdim=False)

        if take_root and self.p != 1:
            diff = (diff ** (1.0 / self.p)) / (ynorm ** (1.0 / self.p) + self.eps)
        else:
            diff = diff / (ynorm + self.eps)

        diff = self.reduce_all(diff).squeeze()

        return diff

    def abs(self, x, y, quadrature=None, take_root=True):
        """absolute Lp-norm + sigmoid-gated absolute threshold term

        Parameters
        ----------
        x : torch.Tensor
            inputs
        y : torch.Tensor
            targets
        quadrature : float or list, optional
            quadrature weights for integral
            either single scalar or one per dimension
        take_root : bool, optional
            whether to take the p-th root of the norm, by default True
        """
        # Assume uniform mesh
        if quadrature is None:
            quadrature = self.uniform_quadrature(x)
        else:
            if isinstance(quadrature, float):
                quadrature = [quadrature]*self.d

        diff_flat = torch.flatten(x, start_dim=-self.d) - torch.flatten(y, start_dim=-self.d)

        if self.p == 1:
            const = math.prod(quadrature)
            diff = const * torch.sum(torch.abs(diff_flat), dim=-1, keepdim=False)
        elif self.p % 2 == 0:  # Even power p: no need for abs() since x^p > 0
            const = math.prod(quadrature)
            diff = const * torch.sum(diff_flat**self.p, dim=-1, keepdim=False)
        else:
            const = math.prod(quadrature)
            diff = const * torch.sum(
                torch.abs(diff_flat) ** self.p, dim=-1, keepdim=False
            )

        if take_root and self.p != 1:
            diff = diff ** (1.0 / self.p)

        diff = self.reduce_all(diff).squeeze()

        sigmoid_gate = self.soft_threshold_lp(x, y, take_root=take_root, relative=False)
        return diff + self.w * sigmoid_gate

    def rel(self, x, y, take_root=True):
        """relative Lp-norm + sigmoid-gated relative threshold term

        Parameters
        ----------
        x : torch.Tensor
            inputs
        y : torch.Tensor
            targets
        take_root : bool, optional
            whether to take the p-th root of the norm, by default True
        """

        diff_flat = torch.flatten(x, start_dim=-self.d) - torch.flatten(y, start_dim=-self.d)
        y_flat = torch.flatten(y, start_dim=-self.d)

        if self.p == 1:
            diff = torch.sum(torch.abs(diff_flat), dim=-1, keepdim=False)
            ynorm = torch.sum(torch.abs(y_flat), dim=-1, keepdim=False)
        elif self.p % 2 == 0:  # Even power p: no need for abs() since x^p > 0
            diff = torch.sum(diff_flat**self.p, dim=-1, keepdim=False)
            ynorm = torch.sum(y_flat**self.p, dim=-1, keepdim=False)
        else:
            diff = torch.sum(torch.abs(diff_flat) ** self.p, dim=-1, keepdim=False)
            ynorm = torch.sum(torch.abs(y_flat) ** self.p, dim=-1, keepdim=False)

        if take_root and self.p != 1:
            diff = (diff ** (1.0 / self.p)) / (ynorm ** (1.0 / self.p) + self.eps)
        else:
            diff = diff / (ynorm + self.eps)

        diff = self.reduce_all(diff).squeeze()

        sigmoid_gate = self.soft_threshold_lp(x, y, take_root=take_root, relative=True)
        return diff + self.w * sigmoid_gate

    def __call__(self, y_pred, y, **kwargs):
        if kwargs:
            warnings.warn(
                f"SigmoidGatedLpLoss.__call__() received unexpected keyword arguments: {list(kwargs.keys())}. "
                "These arguments will be ignored.",
                UserWarning,
                stacklevel=2
            )
        return self.rel(y_pred, y)
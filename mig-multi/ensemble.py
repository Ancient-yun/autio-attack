"""Equal weight per portrait, independent of the size of its lip mask."""
import math

import torch


def mean_gradient(delta, donors, evaluate):
    """Evaluate sequentially so donor-specific attention banks never share a graph."""
    if not donors or len(set(donors)) != len(donors):
        raise ValueError('Expected distinct donor IDs')
    total = torch.zeros_like(delta, dtype=torch.float32)
    losses, counts = {}, {}
    for donor in donors:
        x = delta.detach().requires_grad_(True)
        term, rows = evaluate(x, donor)
        if rows < 1 or term.ndim != 0 or not torch.isfinite(term):
            raise ValueError(f'Invalid bridge loss or mask for {donor}')
        # Same mixed-precision scaling as P. Finish backward before changing banks.
        g, = torch.autograd.grad(term * 16, x)
        total.add_(g.float() / 16)
        losses[donor], counts[donor] = term.item(), rows
        del term, g, x
    total.div_(len(donors))
    if not torch.isfinite(total).all():
        raise ValueError('Nonfinite mean gradient')
    return total, dict(bridge=math.fsum(losses.values()) / len(donors),
                       valid_rows=sum(counts.values()), donor_losses=losses, donor_rows=counts)

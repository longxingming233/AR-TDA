"""Inference corrections of AEGD and REGA, shared by MuLe and HGIB.

Inputs always belong to a single forward pass on the fitted graph. No
parameters, saved state, new scoring pass or additional random draws.
"""
import torch
from torch.nn.functional import normalize
from torch_scatter import scatter_add

from typing import NamedTuple


class ReadoutCoefficients(NamedTuple):
    view: float
    cart: float
    direction: float
    initial: float
    weighting: float



LEGACY = ReadoutCoefficients(.4, 0., .1, 0., 1.)
PRESETS = {
    'taobao': LEGACY,
    'tmall': LEGACY,
    'jdata': ReadoutCoefficients(.3, .1, 0., .1, 0.),
}

VIEW = "view_not_buy"
CART = "cart_not_buy"
_BLOCK = 100_000


def _standardized(edges, buy, source):
    """Outgoing dot products, standardized per sender in the original graph."""
    a, b = edges
    n = buy.size(0)
    scores = torch.cat([
        (buy[a[i:i + _BLOCK]] * source[b[i:i + _BLOCK]]).sum(1)
        for i in range(0, a.numel(), _BLOCK)
    ])
    count = torch.bincount(a, minlength=n).to(scores.dtype).clamp_min(1)
    centered = scores - (scatter_add(scores, a, dim=0, dim_size=n) / count)[a]
    std = (scatter_add(centered.square(), a, dim=0, dim_size=n) / count + 1e-6).sqrt()
    return (centered / std[a]).clamp(-2., 2.)


def _view_weights(edges, buy, first, last_input):
    half = edges.size(1) // 2
    early = _standardized(edges, buy, first)
    late = _standardized(edges, buy, last_input)
    s = (early[:half] + early[half:]) * .5
    keep = (late >= 0).to(s.dtype)
    m = (keep[:half] + keep[half:]) * .5
    return (.5 * s).exp() * (.5 + .5 * m)


def _neighbors(edges, initial, user_rows, weighting=0., buy=None, first=None, last_input=None):
    """Mix edge weights before pooling. Each forward/reverse pair counts once."""
    half = edges.size(1) // 2
    if not torch.equal(edges[:, :half].flip(0), edges[:, half:]):
        raise ValueError("Expected paired forward and reverse edges")
    u, i = edges[:, :half]
    if ((u <= 0) | (u >= user_rows) | (i <= user_rows) | (i >= len(initial))).any():
        raise ValueError("Expected non-padding user and offset item IDs")
    weights = None
    if weighting:
        weights = _view_weights(edges, buy, first, last_input)
        if weighting != 1.:
            weights = (1. - weighting) + weighting * weights
    messages = initial.new_zeros((user_rows, initial.size(1)))
    for offset in range(0, half, _BLOCK):
        part = slice(offset, offset + _BLOCK)
        values = initial[i[part]]
        if weights is not None:
            values = values * weights[part, None]
        messages.index_add_(0, u[part], values)
    return normalize(messages, dim=1)


def _rega_direction(last_message, branch):
    return normalize(normalize(last_message, dim=1) - normalize(branch, dim=1), dim=1)


def integrate_view(final, branch, initial, edges, buy, first, last_input=None,
                   last_message=None, user_rows=None, *, use_aegd, use_rega,
                   cart_edges=None, coeffs=LEGACY):
    """Use the uncorrected row norm for every residual, including item rows."""
    if user_rows is None:
        raise ValueError("user_rows is required")
    has_view = edges is not None and edges.numel() > 0
    add_view = use_aegd and has_view and coeffs.view
    add_cart = use_aegd and coeffs.cart and cart_edges is not None and cart_edges.numel() > 0
    subtract_direction = use_rega and has_view and coeffs.direction
    subtract_initial = use_rega and coeffs.initial
    if not (add_view or add_cart or subtract_direction or subtract_initial):
        return final
    if subtract_initial:
        norms = final.norm(dim=1, keepdim=True)
        corrected = final - coeffs.initial * normalize(initial, dim=1) * norms
        length = norms[:user_rows]
    else:
        corrected = final
        length = final[:user_rows].norm(dim=1, keepdim=True)
    users = corrected[:user_rows]
    if subtract_direction:
        direction = _rega_direction(last_message[:user_rows], branch[:user_rows])
        users = users - coeffs.direction * direction * length
    if add_view:
        neighbors = _neighbors(edges, initial, user_rows, coeffs.weighting, buy, first, last_input)
        # Keep the original multiplication order for each endpoint.
        delta = (coeffs.view * length * neighbors if coeffs.weighting
                 else coeffs.view * (neighbors * length))
        users = users + delta
    if add_cart:
        users = users + coeffs.cart * (_neighbors(cart_edges, initial, user_rows) * length)
    return torch.cat((users, corrected[user_rows:]), dim=0)

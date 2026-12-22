"""Piecewise-affine immediate-cost head for the building split critic."""

import torch
from torch import nn


class TariffCost(nn.Module):
    """Learn an affine capacity charge plus a two-tariff hinge from observed costs.

    The hinge location depends on load, PV availability and saturating action
    features. Its coefficients, including the saturation thresholds, are fitted;
    no simulator parameters, future states or derivative labels are inputs.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("coefficients", torch.tensor([
            0., 0., 0.,   # intercept and two capacity prices
            1., 1.,       # load and available PV
            1., 1., 1.,  # battery action, discharge SOC, charge headroom
            .25, 1., .25, 1.,  # EV action, discharge SOC, offset, charge headroom
        ]))

    @staticmethod
    def predict(inputs, coefficients):
        soc, sun, load, buy, sell, present, ev = inputs[..., 2:9].unbind(-1)
        battery_action, ev_action, pv, capacity = inputs[..., 10:].unbind(-1)
        base, pv_price, storage_price, demand, solar, bp, bs, bh, ep, es, offset, eh = coefficients
        # Each device shares its action scale across charge and discharge.
        battery = (torch.minimum(bp * battery_action.relu(), bs * soc)
                   - torch.minimum(bp * (-battery_action).relu(), bh * (1 - soc)))
        vehicle = (torch.minimum(ep * ev_action.relu(), (es * ev - offset).relu())
                   - torch.minimum(ep * (-ev_action).relu(), eh * (1 - ev)))
        # Common feature scaling for the regression, in normalized coordinates.
        hinge = 10 * (demand * load - solar * sun * pv - battery * capacity - present * vehicle)
        energy = buy * hinge.relu() - sell * (-hinge).relu()
        return base + pv_price * pv + storage_price * capacity + energy

    def forward(self, inputs):
        return self.predict(inputs, self.coefficients).unsqueeze(-1)

    def fit(self, inputs, costs):
        # Refine the previous fit on this iteration's perturbed sample only.
        # Double precision helps separate small capacity charges from grid costs.
        x, y = inputs.detach().double(), costs.detach().double()
        weights = self.coefficients.double().clone()
        weights, error = self._solve(x, y, weights)
        # A saturated, zero-price export branch can hide the EV action slope.
        # Reopen the hinge and retain the better fit, without collecting data.
        if error > 1e-10:
            trial = weights.clone()
            trial[8] *= .25
            alternative, other_error = self._solve(x, y, trial)
            if other_error < error:
                weights, error = alternative, other_error
        if not torch.isfinite(error):
            raise FloatingPointError("Non-finite tariff critic fit")
        self.coefficients.copy_(weights)
        return error.sqrt().item()

    def _solve(self, x, y, weights):
        weights.requires_grad_()
        optimizer = torch.optim.LBFGS([weights], max_iter=100, line_search_fn="strong_wolfe",
                                      tolerance_change=1e-13, tolerance_grad=1e-9)

        def closure():
            optimizer.zero_grad()
            loss = (self.predict(x, weights) - y).square().mean()
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            error = (self.predict(x, weights) - y).square().mean()
            return weights.detach(), error

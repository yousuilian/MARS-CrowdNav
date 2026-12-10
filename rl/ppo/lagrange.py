# Copyright 2023 OmniSafe Team. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""OmniSafe Lagrange update, modified by the MARS contributors to project the
multiplier after the optimizer step and record optional projection diagnostics.
"""

from __future__ import annotations

import math

import torch
import numpy as np

class Lagrange:
    """Base class for Lagrangian-base Algorithms.

    This class implements the Lagrange multiplier update and the Lagrange loss.

    ..  note::
        Any traditional policy gradient algorithm can be converted to a Lagrangian-based algorithm
        by inheriting from this class and implementing the :meth:`_loss_pi` method.

    Examples:
        >>> from omnisafe.common.lagrange import Lagrange
        >>> def loss_pi(self, data):
        ...     # implement your own loss function here
        ...     return loss

    You can also inherit this class to implement your own Lagrangian-based algorithm, with any
    policy gradient method you like in OmniSafe.

    Examples:
        >>> from omnisafe.common.lagrange import Lagrange
        >>> class CustomAlgo:
        ...     def __init(self) -> None:
        ...         # initialize your own algorithm here
        ...         super().__init__()
        ...         # initialize the Lagrange multiplier
        ...         self.lagrange = Lagrange(**self._cfgs.lagrange_cfgs)

    Args:
        cost_limit (float): The cost limit.
        lagrangian_multiplier_init (float): The initial value of the Lagrange multiplier.
        lambda_lr (float): The learning rate of the Lagrange multiplier.
        lambda_optimizer (str): The optimizer for the Lagrange multiplier.
        lagrangian_upper_bound (float or None, optional): The upper bound of the Lagrange multiplier.
            Defaults to None.

    Attributes:
        cost_limit (float): The cost limit.
        lambda_lr (float): The learning rate of the Lagrange multiplier.
        lagrangian_upper_bound (float, optional): The upper bound of the Lagrange multiplier.
            Defaults to None.
        lagrangian_multiplier (torch.nn.Parameter): The Lagrange multiplier.
        lambda_range_projection (torch.nn.ReLU): The projection function for the Lagrange multiplier.
    """

    # pylint: disable-next=too-many-arguments
    def __init__(
        self,
        cost_limit: float,
        lagrangian_multiplier_init: float,
        lambda_lr: float,
        lambda_optimizer: str,
        lagrangian_upper_bound: float | None = None,
        audit_projection: bool = False,
    ) -> None:
        """Initialize an instance of :class:`Lagrange`."""
        self.cost_limit: float = cost_limit
        self.lambda_lr: float = lambda_lr
        self.lagrangian_upper_bound: float | None = lagrangian_upper_bound

        if not math.isfinite(float(lagrangian_multiplier_init)):
            raise ValueError('Initial Lagrange multiplier must be finite.')
        init_value = max(lagrangian_multiplier_init, 0.0)
        self.lagrangian_multiplier: torch.nn.Parameter = torch.nn.Parameter(
            torch.as_tensor(init_value),
            requires_grad=True,
        )
        self.lambda_range_projection: torch.nn.ReLU = torch.nn.ReLU()
        # Kept for compatibility; the actual projection is clamp_ at the end of each update.
        # fetch optimizer from PyTorch optimizer package
        assert hasattr(
            torch.optim,
            lambda_optimizer,
        ), f'Optimizer={lambda_optimizer} not found in torch.'
        torch_opt = getattr(torch.optim, lambda_optimizer)
        self.lambda_optimizer: torch.optim.Optimizer = torch_opt(
            [
                self.lagrangian_multiplier,
            ],
            lr=lambda_lr,
        )
        self.update_count = 0
        self.enable_stablizer = False
        self.obey_cost_limit_count = 0
        self.last_error = None
        self.past_errors = []
        self.projection_count = 0
        self.projection_diagnostics = {}
        self.audit_projection = audit_projection
        if audit_projection:
            if lambda_optimizer != 'Adam':
                raise ValueError('Projection audit currently supports Adam only.')
            # This reference never enters the policy objective or consumes random numbers.
            self._reference_multiplier = torch.nn.Parameter(
                self.lagrangian_multiplier.detach().clone(), requires_grad=True,
            )
            self._reference_optimizer = torch_opt(
                [self._reference_multiplier], lr=lambda_lr,
            )

    def compute_lambda_loss(self, mean_ep_cost: float) -> torch.Tensor:
        """Penalty loss for Lagrange multiplier.

        .. note::
            ``mean_ep_cost`` is obtained from ``self.logger.get_stats('EpCosts')[0]``, which is
            already averaged across MPI processes.

        Args:
            mean_ep_cost (float): mean episode cost.

        Returns:
            Penalty loss for Lagrange multiplier.
        """
        return -self.lagrangian_multiplier * (mean_ep_cost - self.cost_limit)

    def update_lagrange_multiplier(self, Jc: float) -> None:
        r"""Update Lagrange multiplier (lambda).

        Minimize the penalty loss with the configured optimizer, then project its
        candidate update onto the non-negative domain:

        .. math::

            \lambda_{t+1} = \max(0, \widetilde{\lambda}_{t+1})

        Here the candidate is produced by the optimizer (Adam in PPOLag).
        Projection preserves the Parameter object and the optimizer's moments.

        Args:
            Jc (float): mean episode cost.
        """
        if not np.isfinite(Jc) or not np.isfinite(self.cost_limit):
            raise ValueError('Multiplier update requires a finite cost and cost limit.')
        if self.audit_projection and self.enable_stablizer:
            raise RuntimeError('The Adam reference audit does not support the optional stabilizer.')
        multiplier_before = self.lagrangian_multiplier.item()
        self.lambda_optimizer.zero_grad()
        lambda_loss = self.compute_lambda_loss(Jc) 
        lambda_loss.backward()
        self.lambda_optimizer.step()
        
        self.update_count += 0

        # P-controller: 
        # if cost is larger than cost_limit, self.lagrandian_multiplier will increase (penalty will be larger)
        # we want the amount that increased to be larger;
        # Otherwise, if the cost is less than cost_limit, self.lagrandian_multiplier will increase (penalty will be smaller)
        # we want the amount that decreased to be smaller
        
        K_p = 0.05
        K_d = 0.005
        K_i = 1e-6
        
        current_error = Jc - self.cost_limit
        if Jc < self.cost_limit:
            self.obey_cost_limit_count += 1
        if self.update_count >= 5000: #self.obey_cost_limit_count >= 100: # 25: #tag
            self.enable_stablizer = True
        if self.enable_stablizer:
            if not self.last_error:
                self.lagrangian_multiplier = self.lagrangian_multiplier +  \
                                            K_p * current_error + \
                                            K_i * np.sum(self.past_errors)
            else:
                self.lagrangian_multiplier = self.lagrangian_multiplier +  \
                                            K_p * current_error + \
                                            K_i * np.sum(self.past_errors) + \
                                            K_d * (current_error - self.last_error)
        
            self.last_error = current_error
            self.past_errors.append(current_error)

        # Enforce feasibility after every update, before PPO can read the multiplier.
        candidate = self.lagrangian_multiplier.item()
        if not np.isfinite(candidate):
            raise FloatingPointError('Non-finite Lagrange multiplier candidate.')
        with torch.no_grad():
            self.lagrangian_multiplier.clamp_(min=0.0)
        projected = self.lagrangian_multiplier.item()
        projection_active = int(candidate < 0.0)
        self.projection_count += projection_active
        self.projection_diagnostics = {
            'lambda_before': multiplier_before,
            'lambda_candidate': candidate,
            'lambda_projected': projected,
            'projection_active': projection_active,
            'projection_count': self.projection_count,
            'projection_delta': projected - candidate,
        }

        if self.audit_projection:
            # Independent original Adam updates on the same observed cost/budget sequence.
            self._reference_optimizer.zero_grad()
            reference_loss = -self._reference_multiplier * (Jc - self.cost_limit)
            reference_loss.backward()
            self._reference_optimizer.step()
            reference = self._reference_multiplier.item()
            if not np.isfinite(reference):
                raise FloatingPointError('Non-finite unprojected reference multiplier.')
            self.projection_diagnostics.update({
                'lambda_reference': reference,
                'reference_abs_diff': abs(projected - reference),
            })
            actual_state = self.lambda_optimizer.state[self.lagrangian_multiplier]
            reference_state = self._reference_optimizer.state[self._reference_multiplier]
            for key in ('step', 'exp_avg', 'exp_avg_sq'):
                actual = actual_state[key]
                expected = reference_state[key]
                actual = actual.item() if torch.is_tensor(actual) else actual
                expected = expected.item() if torch.is_tensor(expected) else expected
                self.projection_diagnostics['adam_' + key + '_abs_diff'] = abs(actual - expected)

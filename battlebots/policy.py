"""Actor-critic network.

The actor is deliberately small.  It has to run inside ``Bot.getMove()`` in
the Java arena, where the entire budget for a 90 second round is
``PROCESSOR_LIMIT`` = 2 seconds of wall time across 2700 frames -- about 740
microseconds per frame for everything, including drawing.  A 101-96-96-9 MLP
is roughly 20k multiply-adds, which lands comfortably inside that.  (For
contrast, the previous incarnation of this project made an HTTP request per
frame, which on its own would overheat the bot before the round was half
over.)

Only the actor is exported to Java; the critic exists purely to train it.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .features import OBS_DIM
from . import constants as C

ACTOR_HIDDEN = (96, 96)
CRITIC_HIDDEN = (128, 128)


def _init(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, num_actions: int = C.NUM_ACTIONS):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_actions = num_actions

        a1, a2 = ACTOR_HIDDEN
        self.actor = nn.Sequential(
            _init(nn.Linear(obs_dim, a1), np.sqrt(2)), nn.ReLU(),
            _init(nn.Linear(a1, a2), np.sqrt(2)), nn.ReLU(),
            _init(nn.Linear(a2, num_actions), 0.01),
        )
        c1, c2 = CRITIC_HIDDEN
        self.critic = nn.Sequential(
            _init(nn.Linear(obs_dim, c1), np.sqrt(2)), nn.Tanh(),
            _init(nn.Linear(c1, c2), np.sqrt(2)), nn.Tanh(),
            _init(nn.Linear(c2, 1), 1.0),
        )

    def forward(self, obs: torch.Tensor):
        return self.actor(obs), self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False):
        logits = self.actor(obs)
        if deterministic:
            action = logits.argmax(-1)
        else:
            action = torch.distributions.Categorical(logits=logits).sample()
        logp = torch.log_softmax(logits, -1).gather(-1, action[..., None]).squeeze(-1)
        return action, logp, self.critic(obs).squeeze(-1)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        logits, value = self(obs)
        logp_all = torch.log_softmax(logits, -1)
        logp = logp_all.gather(-1, action[..., None]).squeeze(-1)
        entropy = -(logp_all.exp() * logp_all).sum(-1)
        return logp, entropy, value

    # -- export -----------------------------------------------------------
    def actor_weights(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """[(W, b), ...] per Linear layer, W already transposed to in x out."""
        out = []
        for layer in self.actor:
            if isinstance(layer, nn.Linear):
                out.append((layer.weight.detach().cpu().numpy().T.astype(np.float32),
                            layer.bias.detach().cpu().numpy().astype(np.float32)))
        return out


class NumpyActor:
    """Pure-numpy copy of the actor, used to cross-check the Java export."""

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]]):
        self.layers = layers

    def logits(self, obs: np.ndarray) -> np.ndarray:
        h = obs.astype(np.float32)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h

"""Deep Q-Network over the four mitigation actions (Section 6.2.5)."""

from __future__ import annotations

from collections import deque

import numpy as np


class DQNPolicy:
    """Two-layer network on (r-hat, exp-hat, rho-hat, crit, zone), trained on the same reward.

    A transition is completed when the next cycle reveals its state.
    """

    def __init__(self, params, rng: np.random.Generator) -> None:
        self.settings, self.rng = params.baselines.dqn, rng
        self.count = len(params.decision.actions)
        self.horizon = params.experiments.mab.cycles
        self.memory: deque = deque(maxlen=self.settings.replay_capacity)
        self.online = self.target = self.optimiser = None
        self.pending = None
        self.steps = 0

    def _build(self, inputs: int) -> None:
        import torch
        generator_state = torch.random.get_rng_state()
        torch.manual_seed(int(self.rng.integers(2 ** 31)))
        width = self.settings.hidden_units

        def network():
            return torch.nn.Sequential(torch.nn.Linear(inputs, width), torch.nn.ReLU(),
                                       torch.nn.Linear(width, self.count))
        self.online, self.target = network(), network()
        self.target.load_state_dict(self.online.state_dict())
        self.optimiser = torch.optim.Adam(self.online.parameters(), lr=self.settings.learning_rate)
        torch.random.set_rng_state(generator_state)

    def epsilon(self) -> float:
        first, last = self.settings.epsilon
        return first + (last - first) * min(self.steps / self.horizon, 1.0)

    def select(self, context) -> int:
        import torch
        state = np.asarray(context.state, dtype=np.float32)
        if self.online is None:
            self._build(len(state))
        if self.pending is not None:
            self.memory.append((*self.pending, state))
            self.pending = None
            self._learn()
        admissible = np.flatnonzero(context.admissible)
        if self.rng.random() < self.epsilon():
            return int(self.rng.choice(admissible))
        with torch.inference_mode():
            values = self.online(torch.from_numpy(state)).numpy()
        return int(admissible[np.argmax(values[admissible])])

    def update(self, context, action: int, reward: float) -> None:
        self.pending = (np.asarray(context.state, dtype=np.float32), action, reward)
        self.steps += 1

    def _learn(self) -> None:
        import torch
        size = self.settings.batch_size
        if len(self.memory) < size:
            return
        chosen = [self.memory[i] for i in self.rng.integers(0, len(self.memory), size)]
        states, actions, rewards, following = zip(*chosen)
        states, following = torch.from_numpy(np.stack(states)), torch.from_numpy(np.stack(following))
        rewards = torch.tensor(rewards, dtype=torch.float32)
        with torch.no_grad():
            goal = rewards + self.settings.discount * self.target(following).max(dim=1).values
        value = self.online(states).gather(1, torch.tensor(actions)[:, None]).squeeze(1)
        loss = torch.nn.functional.smooth_l1_loss(value, goal)
        self.optimiser.zero_grad(set_to_none=True)
        loss.backward()
        self.optimiser.step()
        if self.steps % self.settings.target_refresh == 0:
            self.target.load_state_dict(self.online.state_dict())

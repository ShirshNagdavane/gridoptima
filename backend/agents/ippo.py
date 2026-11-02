
# File: backend/agents/ippo.py
"""
Independent Proximal Policy Optimization (IPPO) Baseline in PyTorch.

VIVA NOTES ON IPPO:
1. Architecture: Each DER agent i has an independent Actor pi_i(a_i | o_i) and a local
   Critic V_i(o_i) that estimates state value solely from local observation o_i (7D).
2. Continuous Action Distribution: The Actor outputs the mean mu(o_i) in [-1, 1]^2 via
   tanh activation, paired with a learnable log_std parameter to form a Diagonal Gaussian.
3. Limitation (Why we need MAPPO in Phase 3): Because V_i(o_i) cannot observe the battery
   SoC or solar generation of the other N-1 agents, the credit assignment of the shared
   grid penalty is noisy (non-stationarity of independent learners).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from backend.agents.baselines import BasePolicy
from backend.env.grid_env import GridOptimaEnv


class IndependentActorCritic(nn.Module):
    """Per-agent Actor-Critic MLP taking 7D local observation -> 2D continuous action."""

    def __init__(self, obs_dim: int = 7, act_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        # Actor network: maps local observation -> action mean in [-1, 1]
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )
        # Learnable state-independent log standard deviation
        self.actor_log_std = nn.Parameter(torch.full((1, act_dim), -0.5))

        # Local Critic network: maps local observation -> scalar value V(o_i)
        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # Orthogonal initialization for stable PPO training
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic_net(obs).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_net(obs)
        std = torch.exp(torch.clamp(self.actor_log_std, -2.5, 0.5)).expand_as(mean)
        dist = Normal(mean, std)

        if action is None:
            raw_action = mean if deterministic else dist.rsample()
            action = torch.clamp(raw_action, -1.0, 1.0)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic_net(obs).squeeze(-1)
        return action, log_prob, entropy, value


@dataclass
class AgentRolloutBuffer:
    """Stores on-policy trajectory transitions for a single agent."""
    obs: List[np.ndarray] = field(default_factory=list)
    actions: List[np.ndarray] = field(default_factory=list)
    log_probs: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    values: List[float] = field(default_factory=list)

    def clear(self) -> None:
        self.obs.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()


class IPPOPolicy(BasePolicy):
    """
    Independent PPO Multi-Agent Learner & Inference Policy.
    Maintains one IndependentActorCritic per DER agent.
    """

    name = "independent_ppo"

    def __init__(
        self,
        agent_ids: List[str],
        obs_dim: int = 7,
        act_dim: int = 2,
        hidden_dim: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        self.models: Dict[str, IndependentActorCritic] = {
            agent: IndependentActorCritic(obs_dim, act_dim, hidden_dim).to(self.device)
            for agent in self.agent_ids
        }
        self.optimizers: Dict[str, torch.optim.Adam] = {
            agent: torch.optim.Adam(self.models[agent].parameters(), lr=lr, eps=1e-5)
            for agent in self.agent_ids
        }
        self.buffers: Dict[str, AgentRolloutBuffer] = {
            agent: AgentRolloutBuffer() for agent in self.agent_ids
        }

    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Dict[str, Any]]] = None,
        deterministic: bool = True,
    ) -> Dict[str, np.ndarray]:
        """Selects actions for all active agents during evaluation or live inference."""
        actions: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for agent, obs in observations.items():
                model = self.models[agent]
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                act_tensor, _, _, _ = model.get_action_and_value(
                    obs_tensor, deterministic=deterministic
                )
                actions[agent] = act_tensor.squeeze(0).cpu().numpy().astype(np.float32)
        return actions

    def step_and_collect(
        self, observations: Dict[str, np.ndarray]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, float]]:
        """Samples stochastic actions and value estimates during training rollouts."""
        actions: Dict[str, np.ndarray] = {}
        log_probs: Dict[str, float] = {}
        values: Dict[str, float] = {}

        with torch.no_grad():
            for agent, obs in observations.items():
                model = self.models[agent]
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                act_t, logp_t, _, val_t = model.get_action_and_value(obs_t, deterministic=False)
                actions[agent] = act_t.squeeze(0).cpu().numpy().astype(np.float32)
                log_probs[agent] = float(logp_t.item())
                values[agent] = float(val_t.item())

        return actions, log_probs, values

    def record_transition(
        self,
        obs: Dict[str, np.ndarray],
        actions: Dict[str, np.ndarray],
        log_probs: Dict[str, float],
        rewards: Dict[str, float],
        dones: Dict[str, bool],
        values: Dict[str, float],
    ) -> None:
        for agent in self.agent_ids:
            buf = self.buffers[agent]
            buf.obs.append(obs[agent])
            buf.actions.append(actions[agent])
            buf.log_probs.append(log_probs[agent])
            buf.rewards.append(rewards[agent])
            buf.dones.append(dones[agent])
            buf.values.append(values[agent])

    def _compute_gae(
        self, buf: AgentRolloutBuffer, last_value: float = 0.0
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes Generalized Advantage Estimation (GAE-lambda) and returns."""
        rewards = np.asarray(buf.rewards, dtype=np.float32)
        values = np.asarray(buf.values + [last_value], dtype=np.float32)
        dones = np.asarray(buf.dones, dtype=np.float32)

        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae_lam = 0.0
        for t in reversed(range(len(rewards))):
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * values[t + 1] * non_terminal - values[t]
            last_gae_lam = delta + self.gamma * self.gae_lambda * non_terminal * last_gae_lam
            advantages[t] = last_gae_lam

        returns = advantages + values[:-1]
        return (
            torch.as_tensor(advantages, dtype=torch.float32, device=self.device),
            torch.as_tensor(returns, dtype=torch.float32, device=self.device),
        )

    def update(self, update_epochs: int = 4, minibatch_size: int = 24) -> Dict[str, float]:
        """Runs PPO clipped surrogate updates independently for each agent."""
        total_pg_loss = 0.0
        total_vf_loss = 0.0

        for agent in self.agent_ids:
            buf = self.buffers[agent]
            if not buf.obs:
                continue

            model = self.models[agent]
            optimizer = self.optimizers[agent]

            b_obs = torch.as_tensor(np.array(buf.obs), dtype=torch.float32, device=self.device)
            b_actions = torch.as_tensor(np.array(buf.actions), dtype=torch.float32, device=self.device)
            b_logprobs = torch.as_tensor(np.array(buf.log_probs), dtype=torch.float32, device=self.device)
            b_advantages, b_returns = self._compute_gae(buf, last_value=0.0)

            # Normalize advantages for stable policy gradient updates
            b_advantages = (b_advantages - b_advantages.mean()) / (b_advantages.std() + 1e-8)

            batch_size = b_obs.size(0)
            indices = np.arange(batch_size)

            for _ in range(update_epochs):
                np.random.shuffle(indices)
                for start in range(0, batch_size, minibatch_size):
                    mb_idx = indices[start : start + minibatch_size]
                    _, new_logprob, entropy, new_value = model.get_action_and_value(
                        b_obs[mb_idx], b_actions[mb_idx]
                    )

                    logratio = new_logprob - b_logprobs[mb_idx]
                    ratio = logratio.exp()

                    mb_adv = b_advantages[mb_idx]
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(
                        ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef
                    )
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    vf_loss = 0.5 * ((new_value - b_returns[mb_idx]) ** 2).mean()
                    entropy_loss = entropy.mean()

                    loss = pg_loss - self.ent_coef * entropy_loss + self.vf_coef * vf_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
                    optimizer.step()

                    total_pg_loss += float(pg_loss.item())
                    total_vf_loss += float(vf_loss.item())

            buf.clear()

        return {
            "policy_loss": total_pg_loss / max(1, len(self.agent_ids)),
            "value_loss": total_vf_loss / max(1, len(self.agent_ids)),
        }

    def train_ippo(
        self,
        env: GridOptimaEnv,
        num_episodes: int = 80,
        episodes_per_update: int = 4,
        seed: int = 42,
    ) -> List[float]:
        """Trains IPPO on GridOptimaEnv and returns the list of mean episode rewards."""
        reward_curve: List[float] = []

        for ep in range(1, num_episodes + 1):
            obs, _ = env.reset(seed=seed + ep)
            ep_rewards: List[float] = []

            while env.agents:
                actions, log_probs, values = self.step_and_collect(obs)
                next_obs, rewards, terminations, truncations, _ = env.step(actions)
                dones = {
                    a: bool(terminations[a] or truncations[a]) for a in self.agent_ids
                }
                self.record_transition(obs, actions, log_probs, rewards, dones, values)
                obs = next_obs
                ep_rewards.append(float(np.mean(list(rewards.values()))))

            reward_curve.append(float(np.sum(ep_rewards)))

            if ep % episodes_per_update == 0:
                self.update(update_epochs=4, minibatch_size=32)

        return reward_curve

    def save(self, checkpoint_path: str | Path) -> Path:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_ids": self.agent_ids,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "hidden_dim": self.hidden_dim,
            "state_dicts": {
                agent: model.state_dict() for agent, model in self.models.items()
            },
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, checkpoint_path: str | Path, device: str = "cpu") -> "IPPOPolicy":
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"IPPO checkpoint not found: {path}")
        payload = torch.load(path, map_location=device, weights_only=True)
        policy = cls(
            agent_ids=payload["agent_ids"],
            obs_dim=payload["obs_dim"],
            act_dim=payload["act_dim"],
            hidden_dim=payload["hidden_dim"],
            device=device,
        )
        for agent, state_dict in payload["state_dicts"].items():
            policy.models[agent].load_state_dict(state_dict)
            policy.models[agent].eval()
        return policy

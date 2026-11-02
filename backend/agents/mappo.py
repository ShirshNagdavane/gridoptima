# File: backend/agents/mappo.py
"""
Multi-Agent Proximal Policy Optimization (MAPPO) in PyTorch.
Follows Centralized Training with Decentralized Execution (CTDE):
- Decentralized Actors: pi_theta_i(a_i | o_i) -> uses ONLY 7D local observation o_i.
- Centralized Critic: V_phi(s_global, id_i) -> uses 28D global state + 4D one-hot agent ID.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from backend.agents.baselines import BasePolicy, RuleBasedToUPolicy
from backend.env.grid_env import GridOptimaEnv


class ValueNorm(nn.Module):
    """Running mean/std normalizer for centralized value targets (Yu et al., MAPPO)."""

    def __init__(self, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("running_mean", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("running_var", torch.ones(1, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
        batch_count = float(x.numel())

        delta = batch_mean - self.running_mean
        tot_count = self.count + batch_count

        new_mean = self.running_mean + delta * (batch_count / tot_count)
        m_a = self.running_var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + (delta ** 2) * self.count * batch_count / tot_count
        new_var = m2 / tot_count

        self.running_mean.copy_(new_mean)
        self.running_var.copy_(torch.clamp(new_var, min=1e-4))
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.running_mean) / torch.sqrt(self.running_var + self.eps)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sqrt(self.running_var + self.eps) + self.running_mean


class DecentralizedActor(nn.Module):
    """
    Decentralized Actor Network for Agent i.
    Input: 7D local observation o_i
    Output: 2D continuous action [a_batt, a_flex] in [-1, 1]^2
    """

    def __init__(self, obs_dim: int = 7, act_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, act_dim),
            nn.Tanh(),
        )
        self.log_std = nn.Parameter(torch.full((1, act_dim), -0.65))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        # Small gain on final layer so initial actions are smooth
        nn.init.orthogonal_(self.net[-2].weight, gain=0.01)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    def get_action_and_logprob(
        self,
        obs: torch.Tensor,
        action: Optional[torch.Tensor] = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.forward(obs)
        std = torch.exp(torch.clamp(self.log_std, -2.5, 0.2)).expand_as(mean)
        dist = Normal(mean, std)

        if action is None:
            raw_act = mean if deterministic else dist.rsample()
            action = torch.clamp(raw_act, -1.0, 1.0)

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return action, log_prob, entropy


class CentralizedCritic(nn.Module):
    """
    Centralized Critic Network shared across all agents during training.
    Input: Concatenation of global state s_global (7*N dims) and agent one-hot ID (N dims).
    Output: Scalar state value V(s_global, id_i).
    """

    def __init__(self, critic_input_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(critic_input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def forward(self, critic_input: torch.Tensor) -> torch.Tensor:
        return self.net(critic_input).squeeze(-1)


@dataclass
class MAPPORolloutBuffer:
    """Stores joint trajectory transitions for CTDE MAPPO updates."""
    local_obs: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    critic_inputs: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    actions: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    log_probs: Dict[str, List[float]] = field(default_factory=dict)
    rewards: Dict[str, List[float]] = field(default_factory=dict)
    dones: Dict[str, List[bool]] = field(default_factory=dict)
    values: Dict[str, List[float]] = field(default_factory=dict)

    def init_agents(self, agent_ids: List[str]) -> None:
        for a in agent_ids:
            self.local_obs[a] = []
            self.critic_inputs[a] = []
            self.actions[a] = []
            self.log_probs[a] = []
            self.rewards[a] = []
            self.dones[a] = []
            self.values[a] = []

    def clear(self, agent_ids: List[str]) -> None:
        self.init_agents(agent_ids)


class MAPPOPolicy(BasePolicy):
    """
    MAPPO Policy with Centralized Critic and Decentralized Actors.
    At inference time (`select_actions`), ONLY the decentralized actors are used.
    """

    name = "mappo"

    def __init__(
        self,
        agent_ids: List[str],
        obs_dim: int = 7,
        act_dim: int = 2,
        actor_hidden_dim: int = 64,
        critic_hidden_dim: int = 128,
        actor_lr: float = 5e-4,
        critic_lr: float = 1e-3,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.003,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.agent_ids = list(agent_ids)
        self.num_agents = len(self.agent_ids)
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.actor_hidden_dim = actor_hidden_dim
        self.critic_hidden_dim = critic_hidden_dim
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        # Global state is concatenation of all N agents' 7D observations + N-dim one-hot agent ID
        self.global_state_dim = self.num_agents * self.obs_dim
        self.critic_input_dim = self.global_state_dim + self.num_agents

        # Decentralized Actors (one per DER agent)
        self.actors: Dict[str, DecentralizedActor] = {
            agent: DecentralizedActor(obs_dim, act_dim, actor_hidden_dim).to(self.device)
            for agent in self.agent_ids
        }
        self.actor_optimizers: Dict[str, torch.optim.Adam] = {
            agent: torch.optim.Adam(self.actors[agent].parameters(), lr=actor_lr, eps=1e-5)
            for agent in self.agent_ids
        }

        # Centralized Critic (shared across all DER agents)
        self.critic = CentralizedCritic(self.critic_input_dim, critic_hidden_dim).to(self.device)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=critic_lr, eps=1e-5
        )
        self.value_norm = ValueNorm().to(self.device)
        self.huber_loss = nn.SmoothL1Loss(beta=10.0)

        self.buffer = MAPPORolloutBuffer()
        self.buffer.init_agents(self.agent_ids)

    def _build_critic_input(self, global_state: np.ndarray, agent_idx: int) -> np.ndarray:
        """Concatenates global state s_global with one-hot agent identifier e_i."""
        one_hot = np.zeros(self.num_agents, dtype=np.float32)
        one_hot[agent_idx] = 1.0
        return np.concatenate([global_state, one_hot], axis=0).astype(np.float32)

    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        infos: Optional[Dict[str, Dict[str, Any]]] = None,
        deterministic: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        DECENTRALIZED EXECUTION:
        Computes actions using ONLY each agent's local 7D observation vector.
        Does NOT access `env.state()` or other agents' observations.
        """
        actions: Dict[str, np.ndarray] = {}
        with torch.no_grad():
            for agent, obs in observations.items():
                actor = self.actors[agent]
                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                act_t, _, _ = actor.get_action_and_logprob(obs_t, deterministic=deterministic)
                actions[agent] = act_t.squeeze(0).cpu().numpy().astype(np.float32)
        return actions

    def step_and_collect(
        self, observations: Dict[str, np.ndarray], global_state: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, float], Dict[str, np.ndarray]]:
        """
        CENTRALIZED TRAINING ROLLOUT STEP:
        Samples actions from decentralized actors and evaluates state values using
        the centralized critic conditioned on global_state + agent_id.
        """
        actions: Dict[str, np.ndarray] = {}
        log_probs: Dict[str, float] = {}
        values: Dict[str, float] = {}
        critic_inputs: Dict[str, np.ndarray] = {}

        with torch.no_grad():
            for idx, agent in enumerate(self.agent_ids):
                obs = observations[agent]
                c_inp = self._build_critic_input(global_state, idx)
                critic_inputs[agent] = c_inp

                obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                c_inp_t = torch.as_tensor(c_inp, dtype=torch.float32, device=self.device).unsqueeze(0)

                act_t, logp_t, _ = self.actors[agent].get_action_and_logprob(
                    obs_t, deterministic=False
                )
                norm_val_t = self.critic(c_inp_t)
                denorm_val_t = self.value_norm.denormalize(norm_val_t)

                actions[agent] = act_t.squeeze(0).cpu().numpy().astype(np.float32)
                log_probs[agent] = float(logp_t.item())
                values[agent] = float(denorm_val_t.item())

        return actions, log_probs, values, critic_inputs

    def record_transition(
        self,
        obs: Dict[str, np.ndarray],
        critic_inputs: Dict[str, np.ndarray],
        actions: Dict[str, np.ndarray],
        log_probs: Dict[str, float],
        rewards: Dict[str, float],
        dones: Dict[str, bool],
        values: Dict[str, float],
    ) -> None:
        for agent in self.agent_ids:
            self.buffer.local_obs[agent].append(obs[agent])
            self.buffer.critic_inputs[agent].append(critic_inputs[agent])
            self.buffer.actions[agent].append(actions[agent])
            self.buffer.log_probs[agent].append(log_probs[agent])
            self.buffer.rewards[agent].append(rewards[agent])
            self.buffer.dones[agent].append(dones[agent])
            self.buffer.values[agent].append(values[agent])

    def _compute_agent_gae(
        self, agent: str, last_value: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        rewards = np.asarray(self.buffer.rewards[agent], dtype=np.float32)
        values = np.asarray(self.buffer.values[agent] + [last_value], dtype=np.float32)
        dones = np.asarray(self.buffer.dones[agent], dtype=np.float32)

        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae_lam = 0.0
        for t in reversed(range(len(rewards))):
            non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * values[t + 1] * non_terminal - values[t]
            last_gae_lam = delta + self.gamma * self.gae_lambda * non_terminal * last_gae_lam
            advantages[t] = last_gae_lam

        returns = advantages + values[:-1]
        return advantages, returns

    def update(self, update_epochs: int = 5, minibatch_size: int = 32) -> Dict[str, float]:
        """
        Updates each agent's Decentralized Actor and the shared Centralized Critic.
        """
        total_pg_loss = 0.0
        total_vf_loss = 0.0

        all_critic_inputs: List[np.ndarray] = []
        all_returns: List[np.ndarray] = []

        # 1. Compute GAE advantages and returns per agent using Centralized Critic values
        agent_advs: Dict[str, np.ndarray] = {}
        agent_rets: Dict[str, np.ndarray] = {}

        for agent in self.agent_ids:
            adv, ret = self._compute_agent_gae(agent, last_value=0.0)
            agent_advs[agent] = adv
            agent_rets[agent] = ret
            all_critic_inputs.append(np.asarray(self.buffer.critic_inputs[agent], dtype=np.float32))
            all_returns.append(ret)

        # Update ValueNorm running statistics across all agents' returns
        concat_returns_t = torch.as_tensor(
            np.concatenate(all_returns, axis=0), dtype=torch.float32, device=self.device
        )
        self.value_norm.update(concat_returns_t)

        # 2. Update Decentralized Actors
        for agent in self.agent_ids:
            actor = self.actors[agent]
            optimizer = self.actor_optimizers[agent]

            b_obs = torch.as_tensor(
                np.asarray(self.buffer.local_obs[agent]), dtype=torch.float32, device=self.device
            )
            b_act = torch.as_tensor(
                np.asarray(self.buffer.actions[agent]), dtype=torch.float32, device=self.device
            )
            b_logp = torch.as_tensor(
                np.asarray(self.buffer.log_probs[agent]), dtype=torch.float32, device=self.device
            )
            b_adv = torch.as_tensor(agent_advs[agent], dtype=torch.float32, device=self.device)
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            batch_size = b_obs.size(0)
            indices = np.arange(batch_size)

            for _ in range(update_epochs):
                np.random.shuffle(indices)
                for start in range(0, batch_size, minibatch_size):
                    mb = indices[start : start + minibatch_size]
                    _, new_logp, entropy = actor.get_action_and_logprob(b_obs[mb], b_act[mb])
                    ratio = torch.exp(new_logp - b_logp[mb])

                    surr1 = -b_adv[mb] * ratio
                    surr2 = -b_adv[mb] * torch.clamp(
                        ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef
                    )
                    pg_loss = torch.max(surr1, surr2).mean()
                    loss = pg_loss - self.ent_coef * entropy.mean()

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), self.max_grad_norm)
                    optimizer.step()

                    total_pg_loss += float(pg_loss.item())

        # 3. Update Shared Centralized Critic on pooled multi-agent batch
        pooled_c_inp = torch.as_tensor(
            np.concatenate(all_critic_inputs, axis=0), dtype=torch.float32, device=self.device
        )
        pooled_norm_ret = self.value_norm.normalize(concat_returns_t)

        critic_batch_size = pooled_c_inp.size(0)
        c_indices = np.arange(critic_batch_size)

        for _ in range(update_epochs):
            np.random.shuffle(c_indices)
            for start in range(0, critic_batch_size, minibatch_size * 2):
                mb = c_indices[start : start + minibatch_size * 2]
                pred_norm_val = self.critic(pooled_c_inp[mb])
                vf_loss = self.huber_loss(pred_norm_val, pooled_norm_ret[mb]) * self.vf_coef

                self.critic_optimizer.zero_grad()
                vf_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                total_vf_loss += float(vf_loss.item())

        self.buffer.clear(self.agent_ids)

        return {
            "policy_loss": total_pg_loss / max(1, self.num_agents * update_epochs),
            "value_loss": total_vf_loss / max(1, update_epochs),
        }

    def warmstart_from_heuristic(
        self, env: GridOptimaEnv, num_episodes: int = 12, epochs: int = 25, seed: int = 42
    ) -> None:
        """
        Pre-trains decentralized actors using behavioral cloning on local ToU heuristic
        demonstrations so agents start cooperative RL with domain-valid battery arbitrage
        and ValueNorm statistics are calibrated before policy gradient updates.
        """
        heuristic = RuleBasedToUPolicy()
        obs_by_agent: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent_ids}
        act_by_agent: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent_ids}
        critic_inp_list: List[np.ndarray] = []
        ret_list: List[float] = []

        for ep in range(num_episodes):
            obs, infos = env.reset(seed=seed + ep)
            ep_c_inps: Dict[str, List[np.ndarray]] = {a: [] for a in self.agent_ids}
            ep_rews: Dict[str, List[float]] = {a: [] for a in self.agent_ids}

            while env.agents:
                g_state = env.state()
                target_acts = heuristic.select_actions(obs, infos=infos, deterministic=True)
                for idx, a in enumerate(self.agent_ids):
                    obs_by_agent[a].append(obs[a])
                    act_by_agent[a].append(target_acts[a])
                    ep_c_inps[a].append(self._build_critic_input(g_state, idx))

                obs, rewards, _, _, infos = env.step(target_acts)
                for a in self.agent_ids:
                    ep_rews[a].append(rewards[a])

            # Compute discounted returns to pre-train the Centralized Critic
            for a in self.agent_ids:
                G = 0.0
                rets = []
                for r in reversed(ep_rews[a]):
                    G = r + self.gamma * G
                    rets.insert(0, G)
                critic_inp_list.extend(ep_c_inps[a])
                ret_list.extend(rets)

        # Supervised warm-start of Decentralized Actors
        mse = nn.MSELoss()
        for a in self.agent_ids:
            actor = self.actors[a]
            opt = torch.optim.Adam(actor.parameters(), lr=3e-3)
            x_t = torch.as_tensor(np.asarray(obs_by_agent[a]), dtype=torch.float32, device=self.device)
            y_t = torch.as_tensor(np.asarray(act_by_agent[a]), dtype=torch.float32, device=self.device)
            for _ in range(epochs):
                pred = actor(x_t)
                loss = mse(pred, y_t)
                opt.zero_grad()
                loss.backward()
                opt.step()

        # Pre-fit Centralized Critic & ValueNorm
        c_x = torch.as_tensor(np.asarray(critic_inp_list), dtype=torch.float32, device=self.device)
        c_y = torch.as_tensor(np.asarray(ret_list), dtype=torch.float32, device=self.device)
        self.value_norm.update(c_y)
        c_y_norm = self.value_norm.normalize(c_y)
        for _ in range(epochs):
            pred_v = self.critic(c_x)
            v_loss = self.huber_loss(pred_v, c_y_norm)
            self.critic_optimizer.zero_grad()
            v_loss.backward()
            self.critic_optimizer.step()

    def train_mappo(
        self,
        env: GridOptimaEnv,
        num_episodes: int = 200,
        episodes_per_update: int = 4,
        warmstart: bool = True,
        seed: int = 42,
        best_checkpoint_path: Optional[str | Path] = None,
    ) -> List[Dict[str, float]]:
        """
        Runs CTDE MAPPO training and returns step-by-step episode training metrics.
        Saves the best-performing checkpoint based on deterministic validation rollouts.
        """
        if warmstart:
            self.warmstart_from_heuristic(env, num_episodes=12, epochs=30, seed=seed)

        history_logs: List[Dict[str, float]] = []
        best_eval_reward = -1e9
        last_losses = {"policy_loss": 0.0, "value_loss": 0.0}

        if best_checkpoint_path is not None:
            self.save(best_checkpoint_path)

        for ep in range(1, num_episodes + 1):
            # Linear learning-rate schedule for smooth policy convergence
            frac = 1.0 - (ep - 1.0) / float(max(1, num_episodes))
            current_actor_lr = max(self.actor_lr * frac, 5e-5)
            for opt in self.actor_optimizers.values():
                for pg in opt.param_groups:
                    pg["lr"] = current_actor_lr

            obs, _ = env.reset(seed=seed + ep)
            while env.agents:
                global_state = env.state()
                actions, log_probs, values, critic_inputs = self.step_and_collect(
                    obs, global_state
                )
                next_obs, rewards, terminations, truncations, _ = env.step(actions)
                dones = {
                    a: bool(terminations[a] or truncations[a]) for a in self.agent_ids
                }
                self.record_transition(
                    obs, critic_inputs, actions, log_probs, rewards, dones, values
                )
                obs = next_obs

            # Extract episode metrics from env.history
            grid_loads = np.array([step["grid_load_kw"] for step in env.history])
            ep_peak = float(np.max(grid_loads))
            ep_var = float(np.var(grid_loads))
            ep_cost = float(sum(step["total_cost_usd"] for step in env.history))
            ep_reward = float(sum(step["mean_reward"] for step in env.history))

            if ep % episodes_per_update == 0:
                last_losses = self.update(update_epochs=5, minibatch_size=32)

                # Periodic deterministic validation check to save best model
                if best_checkpoint_path is not None and ep % (episodes_per_update * 2) == 0:
                    val_rewards = []
                    for val_idx in range(3):
                        v_obs, v_infos = env.reset(seed=900 + val_idx)
                        while env.agents:
                            v_acts = self.select_actions(v_obs, infos=v_infos, deterministic=True)
                            v_obs, _, _, _, v_infos = env.step(v_acts)
                        val_rewards.append(sum(s["mean_reward"] for s in env.history))
                    mean_val_rew = float(np.mean(val_rewards))
                    if mean_val_rew > best_eval_reward:
                        best_eval_reward = mean_val_rew
                        self.save(best_checkpoint_path)

            history_logs.append(
                {
                    "episode": int(ep),
                    "reward": round(ep_reward, 3),
                    "peak_load_kw": round(ep_peak, 3),
                    "total_cost_usd": round(ep_cost, 3),
                    "load_variance_kw2": round(ep_var, 3),
                    "policy_loss": round(last_losses["policy_loss"], 5),
                    "value_loss": round(last_losses["value_loss"], 5),
                }
            )

        return history_logs

    def save(self, checkpoint_path: str | Path) -> Path:
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_ids": self.agent_ids,
            "obs_dim": self.obs_dim,
            "act_dim": self.act_dim,
            "actor_hidden_dim": self.actor_hidden_dim,
            "critic_hidden_dim": self.critic_hidden_dim,
            "actors_state_dict": {
                agent: actor.state_dict() for agent, actor in self.actors.items()
            },
            "critic_state_dict": self.critic.state_dict(),
            "value_norm_state_dict": self.value_norm.state_dict(),
        }
        torch.save(payload, path)
        return path

    @classmethod
    def load(cls, checkpoint_path: str | Path, device: str = "cpu") -> "MAPPOPolicy":
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"MAPPO checkpoint not found: {path}")
        payload = torch.load(path, map_location=device, weights_only=True)
        policy = cls(
            agent_ids=payload["agent_ids"],
            obs_dim=payload["obs_dim"],
            act_dim=payload["act_dim"],
            actor_hidden_dim=payload["actor_hidden_dim"],
            critic_hidden_dim=payload["critic_hidden_dim"],
            device=device,
        )
        for agent, state_dict in payload["actors_state_dict"].items():
            policy.actors[agent].load_state_dict(state_dict)
            policy.actors[agent].eval()
        policy.critic.load_state_dict(payload["critic_state_dict"])
        policy.critic.eval()
        if "value_norm_state_dict" in payload:
            policy.value_norm.load_state_dict(payload["value_norm_state_dict"])
        return policy

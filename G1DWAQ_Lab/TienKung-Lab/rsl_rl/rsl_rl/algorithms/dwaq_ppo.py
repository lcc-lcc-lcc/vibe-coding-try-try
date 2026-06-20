# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, Legged Lab,
# and DreamWaQ Projects, with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.modules import ActorCritic_DWAQ
from rsl_rl.storage import RolloutStorageDWAQ


class DWAQPPO:
    """Proximal Policy Optimization with Deep Variational Autoencoder for Walking (DWAQ).
    
    This algorithm extends PPO with a β-VAE based context encoder for blind locomotion.
    The encoder infers latent states and velocity from observation history.
    
    Reference: DreamWaQ (https://github.com/Gepetto/DreamWaQ)
    """

    policy: ActorCritic_DWAQ
    """The actor critic module with DWAQ context encoder."""

    def __init__(
        self,
        policy: ActorCritic_DWAQ,
        num_learning_epochs: int = 1,
        num_mini_batches: int = 1,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.0,
        learning_rate: float = 1e-3,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "fixed",
        desired_kl: float = 0.01,
        device: str = "cpu",
        obs_dim: int = 45,
    ):
        """Initialize the DWAQ PPO algorithm.
        
        Args:
            policy: The actor-critic network with DWAQ context encoder.
            num_learning_epochs: Number of learning epochs per update.
            num_mini_batches: Number of mini-batches per epoch.
            clip_param: PPO clipping parameter.
            gamma: Discount factor.
            lam: GAE lambda parameter.
            value_loss_coef: Value loss coefficient.
            entropy_coef: Entropy bonus coefficient.
            learning_rate: Learning rate for optimizer.
            max_grad_norm: Maximum gradient norm for clipping.
            use_clipped_value_loss: Whether to use clipped value loss.
            schedule: Learning rate schedule ("fixed" or "adaptive").
            desired_kl: Desired KL divergence for adaptive schedule.
            device: Device to run on.
            obs_dim: Observation dimension (without latent code).
        """
        # Device configuration
        self.device = device
        self.obs_dim = obs_dim

        # Learning rate schedule parameters
        self.desired_kl = desired_kl  # 目标 KL，用于 adaptive learning rate
        self.schedule = schedule
        self.learning_rate = learning_rate

        # PPO components
        self.policy = policy
        self.policy.to(self.device)
        self.storage: RolloutStorageDWAQ | None = None  # initialized later
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        self.transition = RolloutStorageDWAQ.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss

    def init_storage(
        self,
        num_envs: int,
        num_transitions_per_env: int,
        actor_obs_shape: list[int],
        critic_obs_shape: list[int],
        obs_hist_shape: list[int],
        action_shape: list[int],
    ) -> None:
        """Initialize the rollout storage.
        
        Args:
            num_envs: Number of parallel environments.
            num_transitions_per_env: Number of transitions per environment per update.
            actor_obs_shape: Shape of actor observations.
            critic_obs_shape: Shape of critic observations (privileged).
            obs_hist_shape: Shape of observation history for context encoder.
            action_shape: Shape of actions.
        """
        self.storage = RolloutStorageDWAQ(
            num_envs,
            num_transitions_per_env,
            actor_obs_shape,
            critic_obs_shape,
            obs_hist_shape,
            action_shape,
            self.device,
        )

    def test_mode(self) -> None:
        """Set the policy to evaluation mode."""
        self.policy.eval()

    def train_mode(self) -> None:
        """Set the policy to training mode."""
        self.policy.train()

    def broadcast_parameters(self) -> None:
        """Broadcast parameters to all processes for multi-GPU training.
        多 GPU 训练时，把主进程参数广播到其它进程。"""
        if torch.distributed.is_initialized():
            for param in self.policy.parameters():
                torch.distributed.broadcast(param.data, src=0)

    def act(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
        prev_critic_obs: torch.Tensor,
        obs_history: torch.Tensor,
    ) -> torch.Tensor:
        """Compute actions for the given observations.
        根据当前观测计算动作，并把这一步需要训练的数据暂存在 transition 里。
        
        Args:
            obs: Current actor observations.
                当前 actor 观测。
            critic_obs: Current critic observations (privileged).
                当前 critic 特权观测。
            prev_critic_obs: Previous critic observations for velocity target.
                上一时刻 critic 特权观测；当前代码会存储它，但 VAE velocity target 使用 critic_obs。
            obs_history: Observation history for context encoder.
                VAE/context encoder 使用的历史 actor 观测。
            
        Returns:
            Actions to execute in the environment.
                要下发给环境执行的动作。
        """
        # Compute the actions and values  前向计算动作和值函数
        # Clone tensors to avoid "Inference tensors cannot be saved for backward" error
        # detach 后存入 rollout，后续 update 会重新前向构建可反传图
        self.transition.actions = self.policy.act(obs, obs_history).detach()
        self.transition.values = self.policy.evaluate(critic_obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(
            self.transition.actions
        ).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        
        # Record observations before env.step()  记录 env.step 前的观测，构成 s_t -> a_t -> s_{t+1}
        self.transition.observations = obs
        self.transition.observation_history = obs_history
        self.transition.critic_observations = critic_obs
        self.transition.prev_critic_obs = prev_critic_obs
        
        return self.transition.actions

    def process_env_step(
        self,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        infos: dict,
    ) -> None:
        """Process the environment step results.
        处理 env.step 返回的 reward/done，并把完整 transition 写入 storage。
        
        Args:
            rewards: Rewards from the environment.
                环境返回的奖励。
            dones: Done flags from the environment.
                环境返回的终止标记。
            infos: Additional info from the environment.
                环境返回的附加信息，例如 time_outs。
        """
        # Record rewards and dones  把 step 结果补进上面 act 暂存的 transition
        # Note: we clone here because later on we bootstrap the rewards based on timeouts
        # 这里 clone 是因为下面可能会对超时环境做 bootstrap 奖励修正
        self.transition.rewards = rewards.clone()
        self.transition.dones = dones
        
        # Bootstrapping on time outs  对超时而非摔倒结束的环境，用 value 做奖励补偿
        if "time_outs" in infos:
            self.transition.rewards += self.gamma * torch.squeeze(
                self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device), 1
            )

        # Record the transition  存入 rollout storage，然后清空临时 transition
        self.storage.add_transitions(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def compute_returns(self, last_critic_obs: torch.Tensor) -> None:
        """Compute returns and advantages using GAE.
        使用 GAE 计算 returns 和 advantages。
        
        Args:
            last_critic_obs: Last critic observations for bootstrapping.
                rollout 结束时的最后一帧 critic 观测，用于 value bootstrap。
        """
        # Clone to avoid "Inference tensors cannot be saved for backward" error
        # 只用 value 数值做 bootstrap，不需要对这里反传
        last_values = self.policy.evaluate(last_critic_obs).detach()
        self.storage.compute_returns(last_values, self.gamma, self.lam)

    def update(self, beta: float = 1.0) -> dict[str, float]:
        """Perform a PPO update step.
        执行一次网络更新：PPO 损失 + DWAQ VAE 损失。
        
        Args:
            beta: Weight for the VAE KL divergence loss (β-VAE).
                VAE KL 散度项的权重。
            
        Returns:
            Dictionary containing the mean losses.
                返回本轮平均 value / surrogate / autoencoder loss。
        """
        mean_value_loss = 0.0
        mean_surrogate_loss = 0.0
        mean_autoenc_loss = 0.0

        # Generator for mini batches  从 rollout storage 生成 mini-batch
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )

        for (
            obs_batch,
            critic_obs_batch,
            prev_critic_obs_batch,
            obs_hist_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hid_states_batch,
            masks_batch,
        ) in generator:

            # Recompute actions log prob and values for current batch
            # 重新用当前网络计算 log_prob/value，和 rollout 时的 old_* 做 PPO 比较
            self.policy.act(
                obs_batch, obs_hist_batch, masks=masks_batch, hidden_states=hid_states_batch[0]
            )
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )
            mu_batch = self.policy.action_mean
            sigma_batch = self.policy.action_std
            entropy_batch = self.policy.entropy

            # Adaptive learning rate based on KL divergence
            # 如果启用 adaptive schedule，就根据新旧策略 KL 自动调学习率
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # β-VAE loss for context encoder  DWAQ 的 encoder/decoder 自监督损失
            (
                code,
                code_vel,
                decode,
                mean_vel,
                logvar_vel,
                mean_latent,
                logvar_latent,
            ) = self.policy.cenet_forward(obs_hist_batch)

            # Velocity target from CURRENT privileged observations (not prev)
            # 速度监督目标来自当前 critic 特权观测，不用 prev_critic_obs。
            # This fixes 1-step time alignment issue:
            # 这样可以修正 1 步时序对齐问题：
            # - obs_hist is updated AFTER physics step, so its latest frame is obs_t
            #   obs_hist 在物理步之后更新，所以最新一帧就是 obs_t。
            # - Therefore VAE should predict v_t, which is in critic_obs_batch (not prev)
            #   因此 VAE 应预测 v_t，它在 critic_obs_batch 里，而不是 prev_critic_obs_batch。
            # In privileged obs, velocity is at [obs_dim:obs_dim+3] since
            # 在特权观测中，速度位于 [obs_dim:obs_dim+3]，因为：
            # privileged_obs = [actor_obs, root_lin_vel(3), ...]
            vel_target = critic_obs_batch[:, self.obs_dim : self.obs_dim + 3].detach()
            # Decoder reconstructs the full observation (matching original DreamWaQ)
            # decoder 重建当前 actor obs，用于约束 latent 包含有效状态信息
            decode_target = obs_batch[:, :self.obs_dim]
            vel_target.requires_grad = False
            decode_target.requires_grad = False

            # Autoencoder loss: velocity prediction + reconstruction + KL divergence
            # 自编码器损失 = 速度预测误差 + 观测重建误差 + KL 正则
            # 
            # CRITICAL: Match Reference implementation exactly!
            # 关键：这里和参考实现保持一致。
            # Reference: (MSE_vel + MSE_decode + beta * KL) / num_mini_batches
            # 参考公式：(MSE_vel + MSE_decode + beta * KL) / num_mini_batches
            # 
            # The division by num_mini_batches is intentional:
            # 除以 num_mini_batches 是刻意设计：
            # - We call optimizer.step() for EACH mini-batch (same as Reference)
            #   每个 mini-batch 都会调用一次 optimizer.step()。
            # - The KL uses torch.sum() over ALL elements (batch + latent dims)
            #   KL 用 torch.sum() 累加 batch 和 latent 维度上的所有元素。
            # - Dividing by num_mini_batches ensures that when summed across all
            #   mini-batches in an epoch, the total KL contribution equals one
            #   full batch's KL divergence
            #   这样一个 epoch 内所有 mini-batch 加起来的 KL 权重等价于整批数据的一次 KL。
            
            # Clamp logvar to prevent exp() overflow causing NaN
            # 限制 logvar，避免 exp() 溢出导致 NaN
            logvar_latent_clamped = torch.clamp(logvar_latent, min=-10.0, max=10.0)
            kl_divergence = -0.5 * torch.sum(
                1 + logvar_latent_clamped - mean_latent.pow(2) - logvar_latent_clamped.exp()
            )
            autoenc_loss = (
                nn.MSELoss()(code_vel, vel_target)
                + nn.MSELoss()(decode, decode_target)
                + beta * kl_divergence
            ) / self.num_mini_batches

            # Surrogate loss (PPO clipped objective)
            # PPO clipped policy loss，限制新旧策略变化幅度
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss  critic value 回归 returns 的损失
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            # Total loss  总损失：策略损失 + value 损失 - 熵奖励 + DWAQ 自编码器损失
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
                + autoenc_loss
            )

            # Gradient step
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            # Accumulate losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_autoenc_loss += autoenc_loss.item()

        # Average losses
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates


        # Clear storage
        self.storage.clear()

        # Construct loss dictionary (Isaac Lab style)
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "autoencoder": mean_autoenc_loss,
        }

        return loss_dict

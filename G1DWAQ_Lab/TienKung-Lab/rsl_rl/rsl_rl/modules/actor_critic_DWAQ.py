from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import Normal

class ActorCritic_DWAQ(nn.Module):
    """Actor-Critic with DWAQ (Deep Variational Autoencoder for Walking) context encoder.
    
    The context encoder (β-VAE) infers velocity and latent state from observation history.
    """
    is_recurrent = False

    def __init__(
        self,
        num_actor_obs: int,
        num_critic_obs: int,
        num_actions: int,
        cenet_in_dim: int,
        cenet_out_dim: int,
        obs_dim: int,
        activation: str = "elu",
        init_noise_std: float = 1.0,
    ):
        super().__init__()

        self.obs_dim = obs_dim # 100

        self.activation = get_activation(activation)
        actor_input_dim = num_actor_obs  # 100 + 19 = 119
        critic_input_dim = num_critic_obs # 100 + 24 + 187 = 311

        self.actor = nn.Sequential(
            nn.Linear(actor_input_dim,512),
            self.activation,
            nn.Linear(512,256),
            self.activation,
            nn.Linear(256,128),
            self.activation,
            nn.Linear(128,num_actions)
        )

        self.critic = nn.Sequential(
            nn.Linear(critic_input_dim,512),
            self.activation,
            nn.Linear(512,256),
            self.activation,
            nn.Linear(256,128),
            self.activation,
            nn.Linear(128,1)
        )

        self.encoder = nn.Sequential(
            nn.Linear(cenet_in_dim,128),
            self.activation,
            nn.Linear(128,64),
            self.activation,
        )
        self.encode_mean_latent = nn.Linear(64,cenet_out_dim-3)  # 19-3
        self.encode_logvar_latent = nn.Linear(64,cenet_out_dim-3) # 19-3
        self.encode_mean_vel = nn.Linear(64,3)
        self.encode_logvar_vel = nn.Linear(64,3)

        self.decoder = nn.Sequential(
            nn.Linear(cenet_out_dim,64),
            self.activation,
            nn.Linear(64,128),
            self.activation,
            nn.Linear(128,self.obs_dim)
        )

        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        # disable args validation for speedup
        Normal.set_default_validate_args = False

        # seems that we get better performance without init
        # self.init_memory_weights(self.memory_a, 0.001, 0.)
        # self.init_memory_weights(self.memory_c, 0.001, 0.)

    @staticmethod
    # not used at the moment
    def init_weights(sequential, scales):
        [
            torch.nn.init.orthogonal_(module.weight, gain=scales[idx])
            for idx, module in enumerate(mod for mod in sequential if isinstance(mod, nn.Linear))
        ]

    def reset(self, dones=None):
        pass

    def forward(self):
        raise NotImplementedError
    
    def reparameterise(self, mean, logvar):
        """Reparameterization trick for VAE with numerical stability.
        VAE 重参数化技巧：用 mean/logvar 采样，同时保持梯度可传。
        
        Clamps logvar to prevent exp() overflow which can cause NaN.
        限制 logvar，避免 exp() 溢出导致 NaN。
        logvar in [-10, 10] corresponds to std in [~0.007, ~148].
        logvar 在 [-10, 10] 时，对应 std 大约在 [0.007, 148]。
        """
        # Clamp logvar to prevent numerical instability  限制 logvar，避免数值不稳定
        # exp(10) ≈ 22026, exp(-10) ≈ 4.5e-5, both are safe  这个范围内 exp 仍然安全
        logvar = torch.clamp(logvar, min=-10.0, max=10.0)
        var = torch.exp(logvar * 0.5)
        code_temp = torch.randn_like(var)
        code = mean + var * code_temp
        return code
    
    def cenet_forward(self, obs_history: torch.Tensor):
        """Forward pass through the context encoder (β-VAE).
        DWAQ context encoder 的前向传播：从历史观测提取速度和隐变量。
        
        Args:
            obs_history: Flattened observation history [batch, history_len * obs_dim]
                展平后的历史观测，例如 [batch, 5 * 100]。
            
        Returns:
            code: Concatenated latent code [vel(3) + latent(16)] for actor
                拼接后的 encoder 输出，前 3 维是速度估计，后面是 latent。
            code_vel: Predicted velocity (reparameterized)
                重参数化采样后的速度估计。
            decode: Reconstructed observation
                decoder 重建出的 actor 观测。
            mean_vel: Velocity encoder mean
                速度分布的均值。
            logvar_vel: Velocity encoder log variance
                速度分布的 log 方差。
            mean_latent: Latent encoder mean  
                latent 分布的均值。
            logvar_latent: Latent encoder log variance
                latent 分布的 log 方差。
        """
        # encoder 把 obs_history 压到共享特征，再分别预测 velocity 和 latent 的分布参数
        distribution = self.encoder(obs_history)  # 500 -> 64
        mean_latent = self.encode_mean_latent(distribution)  # 64 - > 16
        logvar_latent = self.encode_logvar_latent(distribution) # 64 - > 16
        mean_vel = self.encode_mean_vel(distribution) # 64 -> 3
        logvar_vel = self.encode_logvar_vel(distribution) # 64 -> 3
        
        # 训练时通过重参数化采样，既能引入 VAE 随机性，又能反传到 encoder
        code_latent = self.reparameterise(mean_latent,logvar_latent)
        code_vel = self.reparameterise(mean_vel,logvar_vel)
        # actor 使用完整 code；decoder 也用完整 code 重建当前 obs
        code = torch.cat((code_vel,code_latent),dim=-1)
        decode = self.decoder(code)
        return code,code_vel,decode,mean_vel,logvar_vel,mean_latent,logvar_latent

    @property
    def action_mean(self):
        return self.distribution.mean

    @property
    def action_std(self):
        return self.distribution.stddev

    @property
    def entropy(self):
        return self.distribution.entropy().sum(dim=-1)

    def update_distribution(self, observations):
        # observations 已经是 [encoder code, actor obs] 的拼接结果
        mean = self.actor(observations)
        # sanitize mean: replace NaN/Inf with numeric values
        # 清理 actor 输出，避免 NaN/Inf 传入 Normal 分布
        mean = torch.nan_to_num(mean, nan=0.0, posinf=1e6, neginf=-1e6)

        # prepare std: ensure positive and same shape as mean
        # std 是可学习参数，需要扩展到和 mean 同 shape
        std_param = self.std
        # clamp learned std to reasonable range to avoid numerical issues
        # 限制 std 范围，避免分布过窄或过宽造成训练不稳定
        std_param = torch.clamp(std_param, min=1e-6, max=1e3)
        std = std_param.unsqueeze(0).expand_as(mean)

        # final safety: if any non-finite remain, replace and log
        # 最后一层保险：如果还有非有限值，就替换并打印诊断信息
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            # print diagnostics for debugging  打印诊断信息，方便定位数值问题
            print('Warning: non-finite values in distribution params',
                  'mean_any_nan', torch.isnan(mean).any().item(),
                  'mean_any_inf', torch.isinf(mean).any().item(),
                  'std_any_nan', torch.isnan(std).any().item(),
                  'std_any_inf', torch.isinf(std).any().item())
            mean = torch.where(torch.isfinite(mean), mean, torch.zeros_like(mean))
            std = torch.where(torch.isfinite(std), std, torch.full_like(std, 1e-3))

        self.distribution = Normal(mean, std)

    def act(self, observations, obs_history, **kwargs):
        """Compute actions from observations and history.
        根据当前 actor 观测和历史观测采样动作。
        
        Args:
            observations: Current actor observations
                当前 actor 观测。
            obs_history: Observation history for context encoder
                VAE encoder 使用的历史观测。
            
        Returns:
            Sampled actions from policy distribution
                从策略分布中采样得到的动作。
        """
        # obs_history -> encoder code，再和当前 actor obs 拼接给 actor
        code, _, _, _, _, _, _ = self.cenet_forward(obs_history)
        observations = torch.cat((code, observations), dim=-1)
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        """Get log probability of actions under current distribution.
        计算动作在当前策略分布下的 log probability，用于 PPO ratio。"""
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations, obs_history):
        """Compute deterministic actions for inference.
        推理/部署时计算确定性动作。
        
        Args:
            observations: Current actor observations
                当前 actor 观测。
            obs_history: Observation history for context encoder
                VAE encoder 使用的历史观测。
            
        Returns:
            Mean actions (deterministic)
                actor 输出的均值动作，不再从分布采样。
        """
        # 推理时仍然使用 encoder code，但返回 actor 均值而不是 sample
        code, _, _, _, _, _, _ = self.cenet_forward(obs_history)
        observations = torch.cat((code, observations), dim=-1)
        actions_mean = self.actor(observations)
        return actions_mean

    def evaluate(self, critic_observations, **kwargs):
        """Evaluate critic value for given observations.
        用 critic 特权观测估计状态价值 V(s)。"""
        value = self.critic(critic_observations)
        return value


def get_activation(act_name: str) -> nn.Module | None:
    if act_name == "elu":
        return nn.ELU()
    elif act_name == "selu":
        return nn.SELU()
    elif act_name == "relu":
        return nn.ReLU()
    elif act_name == "crelu":
        return nn.CReLU()
    elif act_name == "lrelu":
        return nn.LeakyReLU()
    elif act_name == "tanh":
        return nn.Tanh()
    elif act_name == "sigmoid":
        return nn.Sigmoid()
    else:
        print("invalid activation function!")
        return None

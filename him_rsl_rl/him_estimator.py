from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class HIMEstimator(nn.Module):
    """HIMLoco Hybrid Internal Model Estimator:
    输入: 历史本体感知 o_t^H (B, H * D_obs)
    输出: 估计线速度 v_hat (B, 3) + 隐式环境特征 z_t (B, latent_dim)
    训练: 线速度 MSE Loss + 与下一帧 o_{t+1} 的 SwAV 原型对比损失
    """

    def __init__(
        self,
        obs_history_dim: int,
        one_step_obs_dim: int,
        latent_dim: int = 16,
        num_prototypes: int = 32,
        hidden_dims: tuple[int, ...] = (128, 64),
        learning_rate: float = 1e-3,
        max_grad_norm: float = 10.0,
        temperature: float = 1.0,
    ):
        super().__init__()
        self.obs_history_dim = obs_history_dim
        self.one_step_obs_dim = one_step_obs_dim
        self.latent_dim = latent_dim
        self.temperature = temperature
        self.max_grad_norm = max_grad_norm

        # 历史编码器: o_t^H -> [v_hat (3), z_t (latent_dim)]
        enc_layers = []
        in_dim = obs_history_dim
        for h in hidden_dims:
            enc_layers.append(nn.Linear(in_dim, h))
            enc_layers.append(nn.ELU())
            in_dim = h
        enc_layers.append(nn.Linear(in_dim, 3 + latent_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # 目标编码器: o_{t+1} -> z_target (latent_dim)
        tgt_layers = []
        in_dim = one_step_obs_dim
        for h in hidden_dims:
            tgt_layers.append(nn.Linear(in_dim, h))
            tgt_layers.append(nn.ELU())
            in_dim = h
        tgt_layers.append(nn.Linear(in_dim, latent_dim))
        self.target_encoder = nn.Sequential(*tgt_layers)

        # SwAV 原型矩阵 (prototypes)
        self.prototypes = nn.Linear(latent_dim, num_prototypes, bias=False)

        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, obs_history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.encoder(obs_history)
        vel_hat = out[..., :3]
        latent = F.normalize(out[..., 3:], dim=-1, p=2)
        return vel_hat, latent

    @torch.no_grad()
    def _sinkhorn(self, scores: torch.Tensor, eps: float = 0.05, n_iters: int = 3) -> torch.Tensor:
        """Sinkhorn-Knopp 算法，将原型相似度矩阵归一化为双随机分配矩阵 Q"""
        Q = torch.exp(scores / eps).T  # (K, B)
        Q /= torch.sum(Q)
        K, B = Q.shape
        for _ in range(n_iters):
            Q /= torch.sum(Q, dim=1, keepdim=True) + 1e-8
            Q /= K
            Q /= torch.sum(Q, dim=0, keepdim=True) + 1e-8
            Q /= B
        Q *= B
        return Q.T  # (B, K)

    def update(
        self,
        obs_history: torch.Tensor,
        next_one_step_obs: torch.Tensor,
        vel_gt: torch.Tensor,
        vel_loss_weight: float = 1.0,
        swap_loss_weight: float = 1.0,
    ) -> tuple[float, float]:
        # 归一化原型权重
        with torch.no_grad():
            w = self.prototypes.weight.data.clone()
            w = F.normalize(w, dim=1, p=2)
            self.prototypes.weight.copy_(w)

        vel_hat, z_s = self.forward(obs_history)
        z_t = F.normalize(self.target_encoder(next_one_step_obs), dim=-1, p=2)

        # 1. 显式线速度回归损失
        vel_loss = F.mse_loss(vel_hat, vel_gt)

        # 2. 隐式 SwAV 对比损失（对称交叉熵）
        score_s = self.prototypes(z_s)
        score_t = self.prototypes(z_t)

        q_s = self._sinkhorn(score_s.detach())
        q_t = self._sinkhorn(score_t.detach())

        log_p_s = F.log_softmax(score_s / self.temperature, dim=-1)
        log_p_t = F.log_softmax(score_t / self.temperature, dim=-1)

        swap_loss = -0.5 * (
            torch.mean(torch.sum(q_t * log_p_s, dim=-1))
            + torch.mean(torch.sum(q_s * log_p_t, dim=-1))
        )

        loss = vel_loss_weight * vel_loss + swap_loss_weight * swap_loss

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.parameters(), self.max_grad_norm)
        self.optimizer.step()

        return vel_loss.item(), swap_loss.item()
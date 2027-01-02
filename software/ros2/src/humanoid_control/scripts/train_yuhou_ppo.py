#!/usr/bin/env python3
"""PPO Locomotion Trainer for YuHou Humanoid.

Trains high-capacity Actor-Critic policies utilizing Apple Silicon Metal (MPS) GPU acceleration.
Supports both deep residual networks (2.1M+ parameters) and lightweight MLPs, with automatic
domain randomization (push disturbances & friction shock) and semantic ONNX version registration.

Usage:
    # Train 500 iterations of Deep ResNet on M4 GPU with domain randomization
    python3 src/humanoid_control/scripts/train_yuhou_ppo.py \
        --arch deep_res \
        --iterations 500 \
        --num-envs 16 \
        --domain-rand \
        --version-tag v2.0_deep_500iter
"""
import argparse
import concurrent.futures
import copy
import csv
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

# Workaround for duplicate OpenMP initialization on macOS conda
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO and not (REPO / ".git").exists() and not (REPO / "AGENTS.md").exists():
    REPO = REPO.parent
sys.path.insert(0, str(HERE))
import yuhou_rl_env as env_mod  # noqa: E402
import model_registry as reg_mod  # noqa: E402

# --estimator-coef: what the auxiliary head regresses from the actor's history, the body velocity and the push
EST_NAMES = ["base_vx", "base_vy", "base_vz", "push_x", "push_y", "push_z"]
EST_IDX = [env_mod.PRIV_NAMES.index(n) for n in EST_NAMES]


class ResBlock(nn.Module):
    """Residual Pre-Activation Block with Layer Normalization and GELU."""

    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(x + self.net(x))


class DeepResidualActorCritic(nn.Module):
    """High-capacity Deep Residual MLP Actor-Critic policy (~4.3M total parameters).

    Actor: 2.14M parameters across 4 residual blocks with LayerNorm & GELU.
    Critic: 2.14M parameters across 4 residual blocks with LayerNorm & GELU.
    """

    def __init__(self, obs_dim=45, act_dim=12, hidden_dim=512, num_blocks=4):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.arch_name = "deep_res"

        # Actor Network (~2.14M parameters)
        actor_blocks = [
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        ]
        for _ in range(num_blocks):
            actor_blocks.append(ResBlock(hidden_dim))
        actor_last = nn.Linear(hidden_dim, act_dim)
        nn.init.orthogonal_(actor_last.weight, gain=0.01)
        nn.init.constant_(actor_last.bias, 0.0)
        actor_blocks.append(actor_last)
        actor_blocks.append(nn.Tanh())
        self.actor_mean = nn.Sequential(*actor_blocks)

        self.log_std = nn.Parameter(torch.ones(act_dim) * -1.2)

        # Critic Network (~2.14M parameters)
        critic_blocks = [
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        ]
        for _ in range(num_blocks):
            critic_blocks.append(ResBlock(hidden_dim))
        critic_last = nn.Linear(hidden_dim, 1)
        nn.init.orthogonal_(critic_last.weight, gain=1.0)
        nn.init.constant_(critic_last.bias, 0.0)
        critic_blocks.append(critic_last)
        self.critic = nn.Sequential(*critic_blocks)

    def forward(self, obs):
        return self.actor_mean(obs)

    def get_action_and_value(self, obs, action=None):
        mu = self.actor_mean(obs)
        std = self.log_std.exp()
        dist = torch.distributions.Normal(mu, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value

    def get_value(self, obs):
        return self.critic(obs).squeeze(-1)


class MLPActorCritic(nn.Module):
    """Baseline Lightweight MLP Actor-Critic policy (~90k total parameters)."""

    def __init__(self, obs_dim=45, act_dim=12, hidden_dims=(256, 128), priv_dim=0, est_dim=0):
        """priv_dim > 0: the observation carries priv_dim privileged values at its end; only the critic reads them.
        est_dim > 0: a head on the actor's last hidden layer regressing privileged values (DreamWaQ), not exported."""
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.arch_name = "mlp_light"

        actor_layers = []
        in_dim = obs_dim
        for h in hidden_dims:
            actor_layers.append(nn.Linear(in_dim, h))
            actor_layers.append(nn.ELU())
            in_dim = h
        actor_last = nn.Linear(in_dim, act_dim)
        nn.init.orthogonal_(actor_last.weight, gain=0.01)
        nn.init.constant_(actor_last.bias, 0.0)
        actor_layers.append(actor_last)
        actor_layers.append(nn.Tanh())
        self.actor_mean = nn.Sequential(*actor_layers)

        self.log_std = nn.Parameter(torch.ones(act_dim) * -1.2)
        if est_dim:
            self.estimator = nn.Linear(hidden_dims[-1], est_dim)

        critic_layers = []
        in_dim = obs_dim + priv_dim
        for h in hidden_dims:
            critic_layers.append(nn.Linear(in_dim, h))
            critic_layers.append(nn.ELU())
            in_dim = h
        critic_layers.append(nn.Linear(in_dim, 1))
        self.critic = nn.Sequential(*critic_layers)

    def forward(self, obs):
        return self.actor_mean(obs[..., :self.obs_dim])

    def estimate(self, obs):
        return self.estimator(self.actor_mean[:-2](obs[..., :self.obs_dim]))

    def get_action_and_value(self, obs, action=None):
        mu = self.actor_mean(obs[..., :self.obs_dim])
        std = self.log_std.exp()
        dist = torch.distributions.Normal(mu, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value

    def get_value(self, obs):
        return self.critic(obs).squeeze(-1)


class HumanoidTransformerActorCritic(nn.Module):
    """SOTA Hybrid Humanoid Transformer Actor-Critic Policy (20M to 50M+ parameters).

    Combines Deep Residual Pre-Activation Blocks with Multi-Head Self-Attention (MHSA)
    and Pre-LayerNorm residual connections for rock-solid bipedal dynamic balance,
    exploiting Apple Silicon Metal (MPS) GPU compute.
    """

    def __init__(self, obs_dim=47, act_dim=12, hidden_dim=640, num_blocks=4, num_layers=2, num_heads=8):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.arch_name = "transformer"

        # Actor Network
        self.actor_stem = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.actor_res = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        actor_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.actor_attn = nn.TransformerEncoder(actor_layer, num_layers=num_layers)
        self.actor_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, act_dim),
            nn.Tanh(),
        )
        nn.init.orthogonal_(self.actor_head[3].weight, gain=0.01)
        nn.init.constant_(self.actor_head[3].bias, 0.0)

        class ActorMean(nn.Module):
            def __init__(self, stem, res_blocks, attn, head):
                super().__init__()
                self.stem = stem
                self.res = res_blocks
                self.attn = attn
                self.head = head

            def forward(self, obs):
                h = self.stem(obs)
                for blk in self.res:
                    h = blk(h)
                h_attn = self.attn(h.unsqueeze(1)).squeeze(1)
                return self.head(h + h_attn)

        self.actor_mean = ActorMean(self.actor_stem, self.actor_res, self.actor_attn, self.actor_head)
        self.log_std = nn.Parameter(torch.ones(act_dim) * -1.2)

        # Critic Network
        self.critic_stem = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.critic_res = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        critic_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.critic_attn = nn.TransformerEncoder(critic_layer, num_layers=num_layers)
        self.critic_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        nn.init.orthogonal_(self.critic_head[3].weight, gain=1.0)
        nn.init.constant_(self.critic_head[3].bias, 0.0)

    def forward(self, obs):
        return self.actor_mean(obs)

    def get_action_and_value(self, obs, action=None):
        mu = self.actor_mean(obs)
        std = self.log_std.exp()
        dist = torch.distributions.Normal(mu, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        h_c = self.critic_stem(obs)
        for blk in self.critic_res:
            h_c = blk(h_c)
        h_c_attn = self.critic_attn(h_c.unsqueeze(1)).squeeze(1)
        value = self.critic_head(h_c + h_c_attn).squeeze(-1)
        return action, log_prob, entropy, value

    def get_value(self, obs):
        h_c = self.critic_stem(obs)
        for blk in self.critic_res:
            h_c = blk(h_c)
        h_c_attn = self.critic_attn(h_c.unsqueeze(1)).squeeze(1)
        return self.critic_head(h_c + h_c_attn).squeeze(-1)


class TitanTransformerActorCritic(nn.Module):
    """SOTA Multi-Stream Residual Transformer Policy (15.2M parameters).

    Combines 4 Pre-Activation Residual blocks with 2-layer Multi-Head Self-Attention
    Transformer Encoder and Decoupled Multi-Stream Specialty Heads:
    - Sagittal IK Head (6 joints: pitch joints for forward drive & obstacle clearance)
    - Lateral Balance Head (4 joints: roll joints for lateral stance & kick rejection)
    - Pelvis Steering Head (2 joints: yaw joints for yaw heading & ice slip recovery)
    """

    def __init__(self, obs_dim=47, act_dim=12, hidden_dim=512, num_blocks=4, num_layers=2, num_heads=4):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.arch_name = "titan_transformer"

        # Shared Actor Backbone
        self.actor_stem = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.actor_res = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.actor_attn = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Decoupled Multi-Stream Specialty Heads
        self.head_sagittal = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, 6),
            nn.Tanh(),
        )
        self.head_lateral = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, 4),
            nn.Tanh(),
        )
        self.head_yaw = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 2),
            nn.Tanh(),
        )
        self.head_arms = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 6),
            nn.Tanh(),
        )
        self.head_neck = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.head_adaptive = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 12),
            nn.Tanh(),
        )

        for head in (
            self.head_sagittal,
            self.head_lateral,
            self.head_yaw,
            self.head_arms,
            self.head_neck,
            self.head_adaptive,
        ):
            nn.init.orthogonal_(head[3].weight, gain=0.01)
            nn.init.constant_(head[3].bias, 0.0)

        class MultiStreamActor(nn.Module):
            def __init__(self, stem, res, attn, h_sag, h_lat, h_yaw, h_arms, h_neck, h_adapt, act_dim, hidden_dim):
                super().__init__()
                self.stem = stem
                self.res = res
                self.attn = attn
                self.h_sag = h_sag
                self.h_lat = h_lat
                self.h_yaw = h_yaw
                self.h_arms = h_arms
                self.h_neck = h_neck
                self.h_adapt = h_adapt
                self.act_dim = act_dim
                if act_dim not in (12, 32):
                    self.fallback_head = nn.Sequential(
                        nn.LayerNorm(hidden_dim),
                        nn.Linear(hidden_dim, act_dim),
                        nn.Tanh(),
                    )
                    nn.init.orthogonal_(self.fallback_head[1].weight, gain=0.01)
                    nn.init.constant_(self.fallback_head[1].bias, 0.0)

            def forward(self, obs):
                h = self.stem(obs)
                for blk in self.res:
                    h = blk(h)
                h_attn = self.attn(h.unsqueeze(1)).squeeze(1)
                h_fused = h + h_attn

                if self.act_dim == 12:
                    sag = self.h_sag(h_fused)
                    lat = self.h_lat(h_fused)
                    yaw = self.h_yaw(h_fused)
                    return torch.stack([
                        yaw[:, 0], lat[:, 0], sag[:, 0], sag[:, 1], sag[:, 2], lat[:, 1],
                        yaw[:, 1], lat[:, 2], sag[:, 3], sag[:, 4], sag[:, 5], lat[:, 3],
                    ], dim=-1)
                elif self.act_dim == 32:
                    sag = self.h_sag(h_fused)
                    lat = self.h_lat(h_fused)
                    yaw = self.h_yaw(h_fused)
                    legs = torch.stack([
                        yaw[:, 0], lat[:, 0], sag[:, 0], sag[:, 1], sag[:, 2], lat[:, 1],
                        yaw[:, 1], lat[:, 2], sag[:, 3], sag[:, 4], sag[:, 5], lat[:, 3],
                    ], dim=-1)
                    arms = self.h_arms(h_fused)
                    neck = self.h_neck(h_fused)
                    adapt = self.h_adapt(h_fused)
                    return torch.cat([legs, arms, neck, adapt], dim=-1)
                else:
                    return self.fallback_head(h_fused)

        self.actor_mean = MultiStreamActor(
            self.actor_stem, self.actor_res, self.actor_attn,
            self.head_sagittal, self.head_lateral, self.head_yaw,
            self.head_arms, self.head_neck, self.head_adaptive,
            self.act_dim, hidden_dim
        )
        self.log_std = nn.Parameter(torch.ones(act_dim) * -1.2)

        # Critic Backbone
        self.critic_stem = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.critic_res = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        critic_encoder = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.critic_attn = nn.TransformerEncoder(critic_encoder, num_layers=num_layers)
        self.critic_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 256),
            nn.GELU(),
            nn.Linear(256, 1),
        )
        nn.init.orthogonal_(self.critic_head[3].weight, gain=1.0)
        nn.init.constant_(self.critic_head[3].bias, 0.0)

    def forward(self, obs):
        return self.actor_mean(obs)

    def get_action_and_value(self, obs, action=None):
        mu = self.actor_mean(obs)
        std = self.log_std.exp()
        dist = torch.distributions.Normal(mu, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)

        h_c = self.critic_stem(obs)
        for blk in self.critic_res:
            h_c = blk(h_c)
        h_c_attn = self.critic_attn(h_c.unsqueeze(1)).squeeze(1)
        value = self.critic_head(h_c + h_c_attn).squeeze(-1)
        return action, log_prob, entropy, value

    def get_value(self, obs):
        h_c = self.critic_stem(obs)
        for blk in self.critic_res:
            h_c = blk(h_c)
        h_c_attn = self.critic_attn(h_c.unsqueeze(1)).squeeze(1)
        return self.critic_head(h_c + h_c_attn).squeeze(-1)


class PerceptiveTitanTransformerActorCritic(nn.Module):
    """Two-stream transformer actor-critic.

    The first prop_dim observation entries (proprioception: MPU6050 gravity and gyro, leg pots, FSR, previous
    action, command, gait clock) go through one stem, the rest (ToF, camera, INA226, NTC) through the other.
    The robot's observation layout is yuhou_policy_io.OBS_64_NAMES; the IMU is a 6-axis MPU6050, no magnetometer.
    """

    def __init__(
        self,
        obs_dim=60,
        act_dim=12,
        prop_dim=51,
        hidden_dim=256,
        num_blocks=3,
        num_layers=2,
        num_heads=4,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.prop_dim = prop_dim
        self.arch_name = "perceptive_transformer"
        perc_dim = obs_dim - prop_dim

        # Stream 1: Proprioceptive Stem (51 -> 128)
        self.prop_stem = nn.Sequential(
            nn.Linear(prop_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )

        # Stream 2: Physical Perception Stem (33 -> 128)
        self.perc_stem = nn.Sequential(
            nn.Linear(perc_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            ResBlock(128),
        )

        # Cross-Fusion (128 + 128 = 256 -> hidden_dim)
        self.actor_fusion = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.actor_res = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.actor_attn = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Decoupled Multi-Stream Specialty Heads
        self.head_sagittal = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 6),
            nn.Tanh(),
        )
        self.head_lateral = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 4),
            nn.Tanh(),
        )
        self.head_yaw = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.head_arms = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 6),
            nn.Tanh(),
        )
        self.head_neck = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 2),
            nn.Tanh(),
        )
        self.head_adaptive = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 12),
            nn.Tanh(),
        )

        for head in (
            self.head_sagittal,
            self.head_lateral,
            self.head_yaw,
            self.head_arms,
            self.head_neck,
            self.head_adaptive,
        ):
            nn.init.orthogonal_(head[3].weight, gain=0.01)
            nn.init.constant_(head[3].bias, 0.0)

        class PerceptiveActor(nn.Module):
            def __init__(
                self,
                prop_stem,
                perc_stem,
                fusion,
                res,
                attn,
                h_sag,
                h_lat,
                h_yaw,
                h_arms,
                h_neck,
                h_adapt,
                prop_dim,
                act_dim,
                hidden_dim,
            ):
                super().__init__()
                self.prop_stem = prop_stem
                self.perc_stem = perc_stem
                self.fusion = fusion
                self.res = res
                self.attn = attn
                self.h_sag = h_sag
                self.h_lat = h_lat
                self.h_yaw = h_yaw
                self.h_arms = h_arms
                self.h_neck = h_neck
                self.h_adapt = h_adapt
                self.prop_dim = prop_dim
                self.act_dim = act_dim
                if act_dim not in (12, 32):
                    self.fallback_head = nn.Sequential(
                        nn.LayerNorm(hidden_dim),
                        nn.Linear(hidden_dim, act_dim),
                        nn.Tanh(),
                    )
                    nn.init.orthogonal_(self.fallback_head[1].weight, gain=0.01)
                    nn.init.constant_(self.fallback_head[1].bias, 0.0)

            def forward(self, obs):
                prop = obs[..., :self.prop_dim]
                perc = obs[..., self.prop_dim:]
                h_prop = self.prop_stem(prop)
                h_perc = self.perc_stem(perc)
                h = self.fusion(torch.cat([h_prop, h_perc], dim=-1))
                for blk in self.res:
                    h = blk(h)
                h_attn = self.attn(h.unsqueeze(1)).squeeze(1)
                h_fused = h + h_attn

                if self.act_dim == 12:
                    sag = self.h_sag(h_fused)
                    lat = self.h_lat(h_fused)
                    yaw = self.h_yaw(h_fused)
                    return torch.stack([
                        yaw[:, 0], lat[:, 0], sag[:, 0], sag[:, 1], sag[:, 2], lat[:, 1],
                        yaw[:, 1], lat[:, 2], sag[:, 3], sag[:, 4], sag[:, 5], lat[:, 3],
                    ], dim=-1)
                elif self.act_dim == 32:
                    sag = self.h_sag(h_fused)
                    lat = self.h_lat(h_fused)
                    yaw = self.h_yaw(h_fused)
                    legs = torch.stack([
                        yaw[:, 0], lat[:, 0], sag[:, 0], sag[:, 1], sag[:, 2], lat[:, 1],
                        yaw[:, 1], lat[:, 2], sag[:, 3], sag[:, 4], sag[:, 5], lat[:, 3],
                    ], dim=-1)
                    arms = self.h_arms(h_fused)
                    neck = self.h_neck(h_fused)
                    adapt = self.h_adapt(h_fused)
                    return torch.cat([legs, arms, neck, adapt], dim=-1)
                else:
                    return self.fallback_head(h_fused)

        self.actor_mean = PerceptiveActor(
            self.prop_stem, self.perc_stem, self.actor_fusion, self.actor_res, self.actor_attn,
            self.head_sagittal, self.head_lateral, self.head_yaw,
            self.head_arms, self.head_neck, self.head_adaptive,
            self.prop_dim, self.act_dim, hidden_dim
        )
        self.log_std = nn.Parameter(torch.ones(act_dim) * -1.2)

        # Critic Two-Stream Backbone (Grounded in YuHou A+ Hardware)
        self.critic_prop_stem = nn.Sequential(
            nn.Linear(prop_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        self.critic_perc_stem = nn.Sequential(
            nn.Linear(perc_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            ResBlock(128),
        )
        self.critic_fusion = nn.Sequential(
            nn.Linear(256, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.critic_res = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        critic_encoder = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.critic_attn = nn.TransformerEncoder(critic_encoder, num_layers=num_layers)
        self.critic_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        nn.init.orthogonal_(self.critic_head[3].weight, gain=1.0)
        nn.init.constant_(self.critic_head[3].bias, 0.0)

    def forward(self, obs):
        return self.actor_mean(obs)

    def _forward_critic(self, obs):
        prop = obs[..., :self.prop_dim]
        perc = obs[..., self.prop_dim:]
        h_prop = self.critic_prop_stem(prop)
        h_perc = self.critic_perc_stem(perc)
        h_c = self.critic_fusion(torch.cat([h_prop, h_perc], dim=-1))
        for blk in self.critic_res:
            h_c = blk(h_c)
        h_c_attn = self.critic_attn(h_c.unsqueeze(1)).squeeze(1)
        return self.critic_head(h_c + h_c_attn).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        mu = self.actor_mean(obs)
        std = self.log_std.exp()
        dist = torch.distributions.Normal(mu, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self._forward_critic(obs)
        return action, log_prob, entropy, value

    def get_value(self, obs):
        return self._forward_critic(obs)


def compute_gae(rewards, values, dones, next_value, gamma=0.99, lam=0.95):
    """Compute Generalized Advantage Estimation (GAE)."""
    steps, num_envs = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(num_envs, device=rewards.device)

    for t in reversed(range(steps)):
        if t == steps - 1:
            next_non_terminal = 1.0 - dones[t].float()
            next_v = next_value
        else:
            next_non_terminal = 1.0 - dones[t].float()
            next_v = values[t + 1]

        delta = rewards[t] + gamma * next_v * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


class ObsNorm(nn.Module):
    """Running mean / std of the raw observation; the exported ONNX applies it, so the node still feeds raw obs.
    frame > 0 (--history): a wider input's older frames (frame values each) share the newest frame's statistics."""

    def __init__(self, dim, clip=5.0, frame=0):
        super().__init__()
        self.frame = frame
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        b_mean, b_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        tot = self.count + n
        delta = b_mean - self.mean
        self.mean += delta * n / tot
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / tot) / tot
        self.count = tot

    def stats(self, n=1):      # of an input of n frames
        return [torch.cat([t[:self.frame].repeat(n - 1), t]) for t in (self.mean, self.var)] if n > 1 else \
            (self.mean, self.var)

    def forward(self, x):
        mean, var = self.stats(1 + (x.shape[-1] - self.mean.shape[0]) // self.frame if self.frame else 1)
        return torch.clamp((x - mean) / torch.sqrt(var + 1e-6), -self.clip, self.clip)


class Mirror:
    """--symmetry: left <-> right mirror of raw observations (with a privileged tail) and actions (io.mirror_maps).
    history > 1: of a stacked input (io.ObsHistory), every frame mirrored alike, the clock by the newest's command."""

    def __init__(self, obs_dim, priv_dim, act_dim, device, history=1):
        names = env_mod.io.obs_names(obs_dim) + env_mod.PRIV_NAMES[:priv_dim]
        self.o, self.a = ([torch.as_tensor(m, device=device) for m in env_mod.io.mirror_maps(n)]
                          for n in (names, env_mod.io.ACTION_32_NAMES[:act_dim]))
        self.phase = [i for i, n in enumerate(names) if n.startswith("gait_phase")]
        self.vx, self.wz = names.index("cmd_vel_vx"), names.index("cmd_vel_yaw_rate")
        k, d = history - 1, obs_dim   # the obs part maps onto itself: frame j's map is the newest's moved by j * d
        if k:
            (o, sign), p = self.o, self.phase
            self.o = [torch.cat([o[:d] + j * d for j in range(k)] + [o + k * d]), torch.cat([sign[:d]] * k + [sign])]
            self.phase = [i + j * d for j in range(k + 1) for i in p]
            self.vx, self.wz = self.vx + k * d, self.wz + k * d

    def turning(self, x):
        """The command selects a turn plan (io._gait_mode): its mirror is the other turn at the same time. The
        dynamic gait has none: every command's mirror is half a cycle later."""
        if env_mod.io.GAIT == "dynamic":
            return torch.zeros_like(x[..., self.wz], dtype=torch.bool)
        return (x[..., self.wz].abs() > 0.5 * env_mod.io.W_REF) & (x[..., self.vx].abs() < 0.25 * env_mod.io.V_REF)

    def obs(self, x):
        y = x[..., self.o[0]] * self.o[1]
        if self.phase:      # walking: the mirror is half a cycle later, the clock turns by pi
            y[..., self.phase] *= torch.where(self.turning(x), 1.0, -1.0).unsqueeze(-1)
        return y

    def act(self, a):
        return a[..., self.a[0]] * self.a[1]


def ppo_update(policy, optimizer, scheduler, batch, args, stale=False, sym=None, caps=None):
    """PPO epochs over one rollout batch (obs, act, logp, adv, ret), all on the policy's device; returns clip fractions.
    With --gpu-learner it runs in a thread on the GPU while the CPU collects the next rollout, so the batch comes from
    the weights one update old (stale=True): decoupled PPO (Hilton et al. 2021) then clips around the weights at the
    start of this update and weights each sample by their likelihood ratio to the behaviour policy, truncated at 1.
    A sixth batch entry, the teacher's actions, adds --distill-coef times the MSE of the actor mean to them.
    sym = (mirrored obs, mask of samples that have one, action mirror) adds --symmetry-coef times the mirror loss
    MSE(mean(mirror obs), mirror(mean(obs))) on each minibatch, the mirrored mean held fixed (Mittal et al. 2024).
    --desired-kl > 0: the adaptive lr of rsl_rl / legged_gym (Rudin et al. 2022): the KL to the update's start (k3
    estimator, mean((r - 1) - log r)) divides the lr by 1.5 above 2 x desired_kl and multiplies it by 1.5 under half
    of it, within [1e-5, 1e-2], once per update on the update's mean KL (as the PPO paper adapts its KL penalty), not
    per minibatch as rsl_rl: over 32 minibatches the KL to the start grows from 0, so the lr climbed x1.5 a step from
    the floor, overshot and fell back, and the mean KL ran 0.015-0.28 at a 1e-5 end lr against 0.006-0.025 at a
    constant 1e-4 (s15 iteration 1000, 2026-12-24); --max-lr lowers the 1e-2 ceiling. The mean KL and value loss are
    left on the policy for the log.
    --lcp > 0: Lipschitz-constrained policy (Chen et al. 2024, arXiv 2410.11825, eq. 7): adds --lcp times the gradient
    penalty E[||d log pi(a|o) / d o||^2] on the minibatch's (normalized) observations. The std does not depend on o, so
    this is ||J^T (a - mu) / std^2||^2, an unbiased estimate of sum_j ||d mu_j / d o||^2 / std_j^2: it penalizes the
    actor mean's slope. The paper uses 0.002. The update's mean penalty is left on the policy for the log.
    --max-std > 0: projects every action std onto (0, max_std] after each optimizer step (clamp_std).
    --estimator-coef > 0: adds it times the MSE of policy.estimate() to the normalized privileged labels EST_NAMES.
    --caps > 0 with caps = (mask of samples whose two previous steps are the same episode's, envs per step): CAPS
    temporal smoothness (Mysore et al. 2021, arXiv 2012.06644) in the second-difference form of Humanoid-Gym's
    action_smoothness: adds --caps times mean ||mu_t - 2 mu_t-1 + mu_t-2||^2 over the 12 leg actions, on the actor
    mean of each minibatch's sample and the same env's two steps before (flat index - envs). The reward's
    action_smooth sees the sampled actions, whose noise (6 std^2 x 12 ~ 1.2 at std 0.13) buries the mean's ~0.007;
    this acts on the mean itself. The update's mean loss is left on the policy for the log."""
    b_obs, b_act, b_logp, b_adv, b_ret = batch[:5]
    b_teach = batch[5] if len(batch) > 5 else None
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
    b_w = torch.ones_like(b_adv)
    if stale:
        with torch.no_grad():
            prox_logp = policy.get_action_and_value(b_obs, b_act)[1]
        b_w, b_logp = (prox_logp - b_logp).exp().clamp(max=1.0), prox_logp
    batch_size = b_obs.shape[0]
    policy.train()
    clip_fracs, sym_losses, kls, v_losses, gps, est_losses, caps_losses = [], [], [], [], [], [], []
    lcp, caps_coef = getattr(args, "lcp", 0.0), getattr(args, "caps", 0.0)
    for _ in range(args.ppo_epochs):
        indices = torch.randperm(batch_size, device=b_obs.device)
        for start_idx in range(0, batch_size, args.minibatch_size):
            mb_idx = indices[start_idx:start_idx + args.minibatch_size]
            mb_obs = b_obs[mb_idx].requires_grad_(True) if lcp > 0.0 else b_obs[mb_idx]
            _, new_logp, entropy, new_val = policy.get_action_and_value(mb_obs, b_act[mb_idx])
            ratio = (new_logp - b_logp[mb_idx]).exp()
            with torch.no_grad():
                clip_fracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean())
                kls.append(((ratio - 1.0) - ratio.log()).mean())
            mb_adv = b_adv[mb_idx] * b_w[mb_idx]
            pg_loss = torch.max(-mb_adv * ratio,
                                -mb_adv * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)).mean()
            v_loss = 0.5 * ((new_val - b_ret[mb_idx]) ** 2).mean()
            v_losses.append(v_loss.detach())
            loss = pg_loss - args.ent_coef * entropy.mean() + args.vf_coef * v_loss
            if lcp > 0.0:
                grad = torch.autograd.grad(new_logp.sum(), mb_obs, create_graph=True)[0]
                gp = grad.pow(2).sum(dim=-1).mean()
                gps.append(gp.detach())
                loss = loss + lcp * gp
            if getattr(args, "estimator_coef", 0.0) > 0.0:
                labels = mb_obs[..., policy.obs_dim:][..., EST_IDX].detach()
                est_loss = nn.functional.mse_loss(policy.estimate(mb_obs), labels)
                est_losses.append(est_loss.detach())
                loss = loss + args.estimator_coef * est_loss
            if b_teach is not None:
                loss = loss + args.distill_coef * nn.functional.mse_loss(policy(b_obs[mb_idx]),
                                                                         b_teach[mb_idx])
            # CAPS and mirror losses over the whole minibatch, weighted by their masks: a masked index (mb_idx[mask])
            # changes length every minibatch, so MPS compiled a new graph each time and synced on len()
            if caps is not None and caps_coef > 0.0:
                w = caps[0][mb_idx].float()
                prev = (mb_idx - caps[1]).clamp(min=0)          # masked out where t < 2: any valid row
                mu = policy(torch.cat((b_obs[mb_idx], b_obs[prev], b_obs[(prev - caps[1]).clamp(min=0)])))[:, :12]
                m0, m1, m2 = mu.chunk(3)
                caps_loss = ((m0 - 2.0 * m1 + m2).pow(2).sum(dim=-1) * w).sum() / w.sum().clamp(min=1.0)
                caps_losses.append(caps_loss.detach())
                loss = loss + caps_coef * caps_loss
            if sym is not None:
                w = sym[1][mb_idx].float()
                with torch.no_grad():
                    target = sym[2](policy(b_obs[mb_idx]))
                sq = (policy(sym[0][mb_idx]) - target).pow(2).mean(dim=-1)
                sym_loss = (sq * w).sum() / w.sum().clamp(min=1.0)
                sym_losses.append(sym_loss.detach())
                loss = loss + args.symmetry_coef * sym_loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), args.max_grad_norm)
            optimizer.step()
            clamp_std(policy, getattr(args, "max_std", 0.0))
    if scheduler is not None:
        scheduler.step()
    if sym_losses:
        policy.sym_loss = torch.stack(sym_losses).mean().item()     # the update's mean mirror loss, for the log
    if gps:
        policy.gp_loss = torch.stack(gps).mean().item()             # the update's mean LCP gradient penalty
    if est_losses:
        policy.est_loss = torch.stack(est_losses).mean().item()     # the update's mean estimator MSE
    if caps_losses:
        policy.caps_loss = torch.stack(caps_losses).mean().item()   # the update's mean CAPS second difference
    policy.approx_kl, policy.v_loss = torch.stack(kls).mean().item(), torch.stack(v_losses).mean().item()
    kl, lr, target = policy.approx_kl, optimizer.param_groups[0]["lr"], getattr(args, "desired_kl", 0.0)
    if target > 0.0:
        top = getattr(args, "max_lr", 1e-2)
        lr = max(1e-5, lr / 1.5) if kl > 2.0 * target else min(top, lr * 1.5) if kl < 0.5 * target else lr
        for g in optimizer.param_groups:
            g["lr"] = lr
    return torch.stack(clip_fracs).tolist()     # one sync at the end, not one per minibatch


def clamp_std(policy, max_std):
    """--max-std > 0: clamp the state-independent log_std at log(max_std), a projected-gradient ceiling (the bounded
    log_std of SAC / skrl, here at the exploration scale). In s21 the entropy bonus (a constant -ent_coef on each
    log_std) and the LCP penalty (~ |d mu / d o|^2 / std^2, lower for a wider std) push every log_std up; the leg
    dims' policy gradient holds them (0.10 -> 0.06-0.08), the arm, neck and adaptive dims it barely reaches drift
    to 0.13-0.39 (iteration 3420). Below the ceiling PPO still lowers the std; max_std 0 leaves it free."""
    if max_std > 0.0 and hasattr(policy, "log_std"):
        with torch.no_grad():
            policy.log_std.clamp_(max=math.log(max_std))


def export_policy_onnx(model, save_path, obs_norm=None):
    """Export the actor policy network (behind the observation normalizer, if any) to ONNX format (--history n: its
    input is n raw frames, oldest first, io.ObsHistory)."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    class ActorWrapper(nn.Module):
        def __init__(self, actor_mean, norm):
            super().__init__()
            self.actor = actor_mean
            self.norm = norm if norm is not None else nn.Identity()

        def forward(self, obs):
            return self.actor(self.norm(obs))

    norm = copy.deepcopy(obs_norm).cpu() if obs_norm is not None else None
    if norm is not None:        # a privileged tail is the critic's: the robot feeds the actor's observation only
        mean, var = norm.stats(model.obs_dim // norm.frame if norm.frame else 1)
        norm.mean, norm.var, norm.frame = mean[:model.obs_dim], var[:model.obs_dim], 0
    wrapper = ActorWrapper(copy.deepcopy(model.actor_mean).cpu(), norm).eval()
    dummy_input = torch.zeros(1, model.obs_dim, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        dummy_input,
        str(save_path),
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch_size"}, "action": {0: "batch_size"}},
        dynamo=False,
    )
    print(f"Policy successfully exported to ONNX: {save_path} ({save_path.stat().st_size / 1024:.1f} KB)")


@torch.no_grad()
def collect_async(vec_env, actor, obs_norm, norm_update, raw_obs, ep_t, bufs, gamma, dt):
    """--async-rollout: one rollout with every worker at its own pace, its robots' actions inferred the moment it
    answers, so no worker waits each step for the slowest one or for the trainer's inference (one barrier a rollout,
    not one a step: the decoupled sampling of Sample Factory, Petrenko et al. 2020, kept on-policy). One set of
    weights acts the whole rollout, as in the lockstep loop. Two things differ from it, so that the result does not
    depend on which worker answers first: the observation normalizer is held for the rollout and then updated with
    the same per-step batches, so its statistics end equal (the lockstep loop updates it every step: at s21's ~2e8
    samples a rollout's 3.2e5 move it ~0.2 % of their offset), and the action noise is drawn at the rollout's start.
    bufs: (obs, act, logp, rew, done, val, raw, t) buffers [L, N, ...]. Returns the episodes (worker by worker), the
    last raw observation and each robot's episode time."""
    obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, raw_buf, t_buf = bufs
    L = obs_buf.shape[0]
    rows = [slice(int(i[0]), int(i[-1]) + 1) for i in vec_env.split]
    noise, std = torch.randn(act_buf.shape), actor.log_std.exp()
    raw_buf[0], t_buf[0] = raw_obs, ep_t
    last, ep_t, episodes, pos = raw_obs.clone(), ep_t.clone(), [[] for _ in rows], [0] * len(rows)

    def act(w):
        t, s = pos[w], rows[w]
        x = obs_buf[t, s] = obs_norm(raw_buf[t, s])
        act_buf[t, s] = a = actor(x) + std * noise[t, s]
        _, logp_buf[t, s], _, val_buf[t, s] = actor.get_action_and_value(x, a)
        vec_env.step_async(w, a.numpy())
    for w in range(len(rows)):
        act(w)
    left = len(rows)
    while left:
        for w, (o, r, te, tr, info) in vec_env.ready():
            t, s = pos[w], rows[w]
            rew_buf[t, s] = torch.from_numpy(r)
            if info["final_obs"]:          # time limit, not a fall: bootstrap V, as the lockstep loop
                idx = list(info["final_obs"])
                fin = torch.from_numpy(np.stack([info["final_obs"][i] for i in idx]))
                rew_buf[t, idx] += gamma * actor.get_value(obs_norm(fin))
            done_buf[t, s] = torch.from_numpy(te | tr)
            nt = torch.where(done_buf[t, s], 0.0, t_buf[t, s] + dt)
            episodes[w] += info["episodes"]
            pos[w] += 1
            if pos[w] < L:
                raw_buf[pos[w], s], t_buf[pos[w], s] = torch.from_numpy(o), nt
                act(w)
            else:
                last[s], ep_t[s] = torch.from_numpy(o), nt
                left -= 1
    for t in range(1, L):
        norm_update(raw_buf[t])
    norm_update(last)
    return [e for ep in episodes for e in ep], last, ep_t


def train(args):
    device_str = "mps" if torch.backends.mps.is_available() and not args.cpu else "cpu"
    device = torch.device(device_str)
    # --gpu-learner: simulation and policy inference stay on the CPU, the PPO update runs on the GPU in a thread,
    # overlapped with the next rollout (the rollout uses the weights one update old; PPO's ratio clip covers it)
    args.gpu_learner = args.gpu_learner and device.type != "cpu"     # default on whenever a GPU is there
    rollout_dev = torch.device("cpu") if args.gpu_learner else device
    if args.async_rollout and (rollout_dev.type != "cpu" or args.workers <= 0 or getattr(args, "teacher_onnx", None)
                               or args.history > 1):
        raise SystemExit("[!] --async-rollout needs the rollout on the CPU (--gpu-learner or --cpu), --workers > 0, "
                         "no --teacher-onnx and --history 1")
    print(f"[*] Training YuHou PPO Locomotion Policy on: {device_str.upper()}"
          + (" (async learner, rollout on CPU)" if args.gpu_learner else ""))

    num_envs = args.num_envs
    rollout_len = args.rollout_length
    batch_size = num_envs * rollout_len

    if args.arch in ("perceptive_transformer", "perceptive_titan") or getattr(args, "perception", False):
        args.perception = True
        args.use_phase = True

    env_mod.io.set_gait(args.gait)      # this process's V_REF, clock and mirror timing (the workers set their own)
    vec_cls = env_mod.SubprocVectorYuHouEnv if args.workers > 0 else env_mod.VectorYuHouEnv
    vec_env = vec_cls(
        num_envs=num_envs,
        **({"num_workers": args.workers, "robots_per_env": args.robots_per_env} if args.workers > 0 else {}),
        domain_rand=args.domain_rand,
        perturb_prob=args.perturb_prob if args.domain_rand else 0.0,
        use_residual=args.residual,
        use_phase=args.use_phase,
        obstacle_rand=getattr(args, "obstacle_rand", False),
        straight_line=getattr(args, "straight_line", False),
        target_speed=getattr(args, "target_speed", None),
        use_perception=getattr(args, "perception", False),
        privileged=getattr(args, "privileged_critic", False),
        action_scale=args.action_scale,
        action_bound=args.action_bound,
        reward_set=getattr(args, "reward", "full"),
        realism2=getattr(args, "realism2", False),
        ref_gait=args.gait,
        **({"terrain": True} if getattr(args, "terrain", False) else {}),
        **({"sim_dt": args.sim_dt} if getattr(args, "sim_dt", 0.0) > 0 else {}),
        **({"push_kick": args.push_kick} if getattr(args, "push_kick", 0.0) > 0 else {}),
        **({"push_scale": args.push_scale} if getattr(args, "push_scale", 1.0) != 1.0 else {}),
        **({"servo_emf": True} if getattr(args, "servo_emf", False) else {}),
        **({"kp_scale": tuple(args.kp_scale)} if getattr(args, "kp_scale", None) else {}),
    )
    obs_dim = vec_env.obs_dim
    full_dim = obs_dim + vec_env.priv_dim       # what the env returns; the actor reads the first obs_dim
    act_dim = vec_env.act_dim
    in_dim = full_dim + (args.history - 1) * obs_dim     # the policy's input: older frames, then what the env returns

    # Choose Architecture
    if (vec_env.priv_dim or args.history > 1) and args.arch != "mlp":
        raise SystemExit("[!] --privileged-critic and --history need --arch mlp")
    if args.estimator_coef > 0.0 and vec_env.priv_dim <= max(EST_IDX):
        raise SystemExit("[!] --estimator-coef needs --privileged-critic (its labels)")
    if args.arch in ("perceptive_transformer", "perceptive_titan"):
        policy = PerceptiveTitanTransformerActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            prop_dim=51 if (getattr(args, "perception", False) or getattr(args, "use_fsr", False)) else (
                47 if args.use_phase else 45
            ),
            hidden_dim=args.hidden_dim,
            num_blocks=args.num_blocks,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
        ).to(device)
    elif args.arch == "titan_transformer":
        policy = TitanTransformerActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=args.hidden_dim,
            num_blocks=args.num_blocks,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
        ).to(device)
    elif args.arch == "transformer":
        policy = HumanoidTransformerActorCritic(
            obs_dim=obs_dim,
            act_dim=act_dim,
            hidden_dim=args.hidden_dim,
            num_blocks=args.num_blocks,
            num_layers=args.num_layers,
            num_heads=args.num_heads,
        ).to(device)
    elif args.arch == "deep_res":
        policy = DeepResidualActorCritic(
            obs_dim=obs_dim, act_dim=act_dim, hidden_dim=args.hidden_dim, num_blocks=args.num_blocks
        ).to(device)
    else:
        policy = MLPActorCritic(obs_dim=args.history * obs_dim, act_dim=act_dim, hidden_dims=args.mlp_hidden,
                                priv_dim=vec_env.priv_dim, est_dim=len(EST_IDX) * (args.estimator_coef > 0)).to(device)
    if args.init_std > 0:     # exploration in rad scales with the action bound: start an absolute policy quieter
        with torch.no_grad():
            policy.log_std.fill_(math.log(args.init_std))

    # Resume from existing checkpoint if specified (weights only, or a full ckpt_*.pt with optimizer and obs norm)
    full_ckpt, fresh = None, False
    if getattr(args, "resume_checkpoint", None) and Path(args.resume_checkpoint).exists():
        ckpt_path = Path(args.resume_checkpoint)
        print(f"[*] Resuming weights from checkpoint: {ckpt_path.name}")
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            full_ckpt = ckpt if "policy" in ckpt else None
            ckpt = full_ckpt["policy"] if full_ckpt else ckpt
            state_dict = policy.state_dict()
            pad = (args.history - 1) * obs_dim   # a single-frame run's first layers read the newest frame, older 0
            for k in [k for k in state_dict if pad and k in ckpt and ckpt[k].dim() == 2]:
                if state_dict[k].shape[1] == ckpt[k].shape[1] + pad:
                    ckpt[k], fresh = torch.cat([ckpt[k].new_zeros(len(ckpt[k]), pad), ckpt[k]], 1), True
            fresh |= any(k not in ckpt for k in state_dict if k.startswith("estimator."))   # a new estimator head
            bad = [k for k in state_dict if (k not in ckpt and not k.startswith("estimator."))
                   or (k in ckpt and ckpt[k].shape != state_dict[k].shape)]
            if bad:
                raise ValueError(f"{len(bad)} tensors do not fit this network (e.g. {bad[0]}): give the run's --arch "
                                 "and --mlp-hidden")
            policy.load_state_dict({k: ckpt[k] for k in state_dict if k in ckpt}, strict=False)
            print(f"[✓] Checkpoint loaded successfully! ({len(state_dict)} tensors)"
                  + (" as a warm start: new optimizer, iteration 1" if fresh else ""))
        except Exception as e:      # never train from random weights while believing it resumed
            raise SystemExit(f"[!] Could not load checkpoint weights: {e}")

    total_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    actor_params = sum(p.numel() for p in policy.actor_mean.parameters() if p.requires_grad)

    teacher_sess = None
    if getattr(args, "teacher_onnx", None):
        teacher_path = Path(args.teacher_onnx)
        if teacher_path.exists():
            import onnxruntime as ort
            teacher_sess = ort.InferenceSession(str(teacher_path))
            print(f"[*] Teacher policy loaded for knowledge distillation: {teacher_path.name}")
    distill = teacher_sess is not None and args.distill_coef > 0.0

    effective_lr = 8e-5 if args.arch == "transformer" and args.lr == 2e-4 else args.lr
    optimizer = Adam(policy.parameters(), lr=effective_lr, eps=1e-5)
    scheduler = None if args.constant_lr or args.desired_kl > 0.0 else torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.iterations, eta_min=1e-5)
    obs_norm = ObsNorm(full_dim, frame=obs_dim).to(rollout_dev)
    start_iter, total_steps = 1, 0
    if getattr(args, "resume_checkpoint", None) and Path(args.resume_checkpoint).exists() and full_ckpt:
        obs_norm.load_state_dict(full_ckpt["obs_norm"])
        if not fresh:
            optimizer.load_state_dict(full_ckpt["optimizer"])
            start_iter, total_steps = full_ckpt["iteration"] + 1, full_ckpt["total_steps"]
        for g in optimizer.param_groups:
            g["lr"] = effective_lr
        if args.dr_curriculum and "dr_level" in full_ckpt:
            args.dr_start = full_ckpt["dr_level"]
        print(f"[*] Resumed optimizer + obs normalizer at iteration {start_iter - 1}")
    clamp_std(policy, args.max_std)     # a resumed std over the ceiling is cut before the first rollout
    run_dir = REPO / "software" / "ai" / "runs" / args.version_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train_log.csv"
    new_log = not log_path.exists()
    log_file = open(log_path, "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["iter", "steps", "wall_s", "mean_rew", "ep_return", "ep_len", "fall_rate", "episodes",
                      "sps", "clip_frac", "action_std", "lr", "dr_level", "approx_kl", "value_loss", "fall_flat"])
    episodes = []
    # Domain-randomization curriculum: raise the level by dr_step whenever the robots fell in fewer than dr_fall of
    # the episodes of the last dr_window iterations
    dr_level = args.dr_start if args.dr_curriculum else 1.0
    dr_hist, dr_since = [], 0
    # Every robot starts its episode at once (start or resume): the fallers end first and the survivors all hit the
    # time limit together, so the first windows swing from ~1 to ~0. Count no episode for two episode lengths.
    dr_warmup = start_iter + 2 * -(-getattr(vec_env, "max_episode_steps", 500) // rollout_len)
    # --cmd-curriculum: the level goes on from 1 to 2, widening the command range (yuhou_rl_config COMMAND)
    top = 2.0 if args.cmd_curriculum else 1.0
    levels = lambda L: (min(L, 1.0), float(np.clip(L - 1.0, 0.0, 1.0)) if args.cmd_curriculum else 1.0)  # noqa: E731
    if args.dr_curriculum and hasattr(vec_env, "set_dr_level"):
        vec_env.set_dr_level(*levels(dr_level))
        print(f"[*] DR curriculum from level {dr_level:.2f}")

    # The rollout actor: the policy itself, or with --gpu-learner a CPU copy refreshed after every update
    actor = copy.deepcopy(policy).to(rollout_dev).eval() if args.gpu_learner else policy
    learner = concurrent.futures.ThreadPoolExecutor(max_workers=1) if args.gpu_learner else None
    pending = None
    # --symmetry: a mirror loss on the mirror of each sample the env could produce (Mittal et al. 2024; not batch
    # augmentation, whose mirrored actions sit in the tail of a policy not yet symmetric and blew up the PPO ratio).
    # The normalizer sees both so it stays symmetric. ep_t: each robot's episode time; the walk mirrors once periodic
    mirror = Mirror(obs_dim, vec_env.priv_dim, act_dim, rollout_dev, args.history) if args.symmetry else None
    mirror_act = Mirror(obs_dim, vec_env.priv_dim, act_dim, device).act if args.symmetry else None
    frame_mirror = Mirror(obs_dim, vec_env.priv_dim, act_dim, rollout_dev) if args.symmetry else None
    norm_update = lambda x: obs_norm.update(x if mirror is None else torch.cat([x, frame_mirror.obs(x)]))  # noqa
    ep_t = torch.zeros(num_envs, device=rollout_dev)

    hist = env_mod.io.ObsHistory(args.history, obs_dim)     # --history: the last frames, reset with each episode
    raw_obs = torch.tensor(hist(vec_env.reset()), dtype=torch.float32, device=rollout_dev)
    norm_update(raw_obs[:, -full_dim:])
    current_obs = obs_norm(raw_obs)
    start_time = time.time()

    print("=" * 80)
    print(f"  MODEL ARCHITECTURE:  {policy.arch_name.upper()} ({total_params:,} total params, {actor_params:,} actor)")
    print(f"  DOMAIN RANDOMIZATION:{args.domain_rand} (perturb_prob={args.perturb_prob})")
    print(f"  PPO CONFIG:          {num_envs} envs x {rollout_len} steps = {batch_size} batch per iter")
    print(f"  TOTAL ITERATIONS:    {args.iterations} (~ {args.iterations * batch_size:,} steps)")
    print(f"  VERSION TAG:         {args.version_tag}")
    print("=" * 80)

    for iteration in range(start_iter, args.iterations + 1):
        iter_start = time.time()

        # 1. Collect Rollout (fresh buffers: the learner thread may still read the last ones)
        obs_buf = torch.zeros((rollout_len, num_envs, in_dim), device=rollout_dev)
        act_buf = torch.zeros((rollout_len, num_envs, act_dim), device=rollout_dev)
        logp_buf = torch.zeros((rollout_len, num_envs), device=rollout_dev)
        rew_buf = torch.zeros((rollout_len, num_envs), device=rollout_dev)
        done_buf = torch.zeros((rollout_len, num_envs), dtype=torch.bool, device=rollout_dev)
        val_buf = torch.zeros((rollout_len, num_envs), device=rollout_dev)
        teach_buf = torch.zeros((rollout_len, num_envs, act_dim), device=rollout_dev) if distill else None
        raw_buf, t_buf = torch.zeros_like(obs_buf), torch.zeros((rollout_len, num_envs), device=rollout_dev)
        actor.eval()
        if args.async_rollout:
            ep_new, raw_obs, ep_t = collect_async(vec_env, actor, obs_norm, norm_update, raw_obs, ep_t, (
                obs_buf, act_buf, logp_buf, rew_buf, done_buf, val_buf, raw_buf, t_buf), args.gamma,
                env_mod.io.CONTROL_DT)
            episodes += ep_new
            total_steps += batch_size
            current_obs = obs_norm(raw_obs)
        for step in range(0 if args.async_rollout else rollout_len):
            total_steps += num_envs
            obs_buf[step], raw_buf[step], t_buf[step] = current_obs, raw_obs, ep_t
            if distill:     # the teacher's ONNX carries its own normalizer: it takes the raw observation
                teach_obs = raw_obs[:, -full_dim:][:, :obs_dim].cpu().numpy()
                teach_buf[step] = torch.from_numpy(teacher_sess.run(None, {"obs": teach_obs})[0])

            with torch.no_grad():
                action, log_prob, _, value = actor.get_action_and_value(current_obs)

            act_buf[step] = action
            logp_buf[step] = log_prob
            val_buf[step] = value

            # Step physical environments
            act_np = action.cpu().numpy()
            next_obs_np, rewards_np, term_np, trunc_np, infos = vec_env.step(act_np)
            dones_np = term_np | trunc_np
            rew_buf[step] = torch.tensor(rewards_np, dtype=torch.float32, device=rollout_dev)
            if args.workers > 0:
                episodes.extend(infos["episodes"])
                if infos["final_obs"]:          # time limit, not a fall: the episode would go on, bootstrap V
                    idx = list(infos["final_obs"])
                    fin = torch.tensor(hist.peek(idx, np.stack([infos["final_obs"][i] for i in idx])),
                                       dtype=torch.float32, device=rollout_dev)
                    with torch.no_grad():
                        rew_buf[step, idx] += args.gamma * actor.get_value(obs_norm(fin))
            done_buf[step] = torch.tensor(dones_np, dtype=torch.bool, device=rollout_dev)
            ep_t = torch.where(done_buf[step], 0.0, ep_t + env_mod.io.CONTROL_DT)
            raw_obs = torch.tensor(hist(next_obs_np, dones_np), dtype=torch.float32, device=rollout_dev)
            norm_update(raw_obs[:, -full_dim:])
            current_obs = obs_norm(raw_obs)

        # 2. Compute Advantages with GAE
        with torch.no_grad():
            next_val = actor.get_value(current_obs)
            advantages, returns = compute_gae(
                rew_buf, val_buf, done_buf, next_val, gamma=args.gamma, lam=args.gae_lambda
            )
        parts = [t.reshape(rollout_len * num_envs, *t.shape[2:])
                 for t in (obs_buf, act_buf, logp_buf, advantages, returns) + ((teach_buf,) if distill else ())]
        sym = None
        if mirror is not None:      # the mirror of each sample the env could produce, for the mirror loss
            ok = mirror.turning(raw_buf) | (t_buf >= env_mod.io.WALK_STEADY_S - 1e-6) if args.residual else \
                torch.ones_like(t_buf, dtype=torch.bool)
            sym = (obs_norm(mirror.obs(raw_buf)).flatten(0, 1).to(device), ok.flatten().to(device), mirror_act)
        batch = tuple(t.to(device) for t in parts)
        caps = None
        if getattr(args, "caps", 0.0) > 0.0:     # steps t >= 2 with no done at t-1, t-2: the same episode
            live = ~done_buf
            ok = (torch.arange(rollout_len, device=rollout_dev) >= 2)[:, None] & live.roll(1, 0) & live.roll(2, 0)
            caps = (ok.flatten().to(device), num_envs)

        # 3. PPO Epochs: inline, or wait for the last GPU update, refresh the CPU actor and queue this one at the end
        if learner is None:
            clip_fracs = ppo_update(policy, optimizer, scheduler, batch, args, sym=sym, caps=caps)
        else:
            clip_fracs = pending.result() if pending is not None else [0.0]
            actor.load_state_dict(policy.state_dict())

        iter_dt = time.time() - iter_start
        sps = batch_size / iter_dt
        avg_rew = rew_buf.mean().item()
        ep = np.array(episodes, dtype=float).reshape(-1, 4)     # return, length, terminated, on flat terrain
        flat = ep[ep[:, 3] > 0, 2]
        episodes = []
        log.writerow([iteration, total_steps, round(time.time() - start_time, 1), round(avg_rew, 4),
                      round(ep[:, 0].mean(), 3) if len(ep) else "", round(ep[:, 1].mean(), 1) if len(ep) else "",
                      round(ep[:, 2].mean(), 3) if len(ep) else "", len(ep), round(sps), round(np.mean(clip_fracs), 4),
                      round(policy.log_std.exp().mean().item(), 4) if hasattr(policy, "log_std") else "",
                      optimizer.param_groups[0]["lr"], round(dr_level, 2), f"{getattr(policy, 'approx_kl', 0.0):.2e}",
                      round(getattr(policy, "v_loss", 0.0), 4), round(flat.mean(), 3) if len(flat) else ""])
        log_file.flush()
        if args.dr_curriculum and dr_level < top and iteration >= dr_warmup:
            dr_hist += list(ep[:, 2])
            dr_since += 1
            if dr_since >= args.dr_window and len(dr_hist) >= 30 and np.mean(dr_hist) < args.dr_fall:
                dr_level = min(top, dr_level + args.dr_step)
                vec_env.set_dr_level(*levels(dr_level))
                print(f"[*] DR curriculum -> level {dr_level:.2f} (fall rate {np.mean(dr_hist):.2f})", flush=True)
            if dr_since >= args.dr_window:
                dr_hist, dr_since = [], 0
        if iteration % args.save_interval == 0 or iteration == args.iterations:
            ckpt = {"policy": policy.state_dict(), "optimizer": optimizer.state_dict(),
                    "obs_norm": obs_norm.state_dict(), "iteration": iteration, "total_steps": total_steps,
                    "dr_level": dr_level,
                    "args": vars(args)}
            torch.save(ckpt, run_dir / "ckpt_latest.pt")
            if iteration % (args.save_interval * 10) == 0:
                torch.save(ckpt, run_dir / f"ckpt_{iteration:06d}.pt")
            export_policy_onnx(actor, run_dir / "policy_latest.onnx", obs_norm)
            reg_mod.set_onnx_metadata(run_dir / "policy_latest.onnx", env_mod.io.policy_meta(   # node and eval read it
                args.residual, getattr(args, "straight_line", False), getattr(args, "perception", False),
                args.action_scale, args.action_bound, args.gait))

        if iteration % args.log_interval == 0 or iteration == args.iterations:
            print(f"Iter {iteration:3d}/{args.iterations} | "
                  f"Avg Reward: {avg_rew:6.2f} | "
                  f"SPS: {sps:6.0f} | "
                  f"Clip Frac: {np.mean(clip_fracs):.3f} | "
                  + (f"Mirror loss: {policy.sym_loss:.2e} | " if hasattr(policy, "sym_loss") else "")
                  + (f"LCP GP: {policy.gp_loss:.2e} | " if hasattr(policy, "gp_loss") else "")
                  + (f"Est MSE: {policy.est_loss:.3f} | " if hasattr(policy, "est_loss") else "")
                  + (f"CAPS: {policy.caps_loss:.2e} | " if hasattr(policy, "caps_loss") else "")
                  + f"lr: {optimizer.param_groups[0]['lr']:.1e} | " +
                  f"Ep len: {ep[:, 1].mean() if len(ep) else 0:5.1f} Fall: {ep[:, 2].mean() if len(ep) else 0:.2f} | "
                  f"Elapsed: {time.time() - start_time:5.1f}s")

        if learner is not None:
            pending = learner.submit(ppo_update, policy, optimizer, scheduler, batch, args, True, sym, caps)

    if pending is not None:
        pending.result()
        learner.shutdown()
    vec_env.close()
    log_file.close()

    # Determine Versioned File Paths
    version = args.version_tag
    versioned_onnx_name = f"yuhou_policy_{version}.onnx"
    versioned_onnx_path = REPO / "src" / "humanoid_control" / "models" / versioned_onnx_name
    torch_path = versioned_onnx_path.with_suffix(".pt")

    # Export Model
    policy = policy.cpu()
    export_policy_onnx(policy, versioned_onnx_path, obs_norm.cpu())
    torch.save(policy.state_dict(), torch_path)
    print(f"Torch model saved to: {torch_path}")

    # Register into Model Registry
    desc = f"{policy.arch_name.upper()} ({actor_params:,} actor params, {args.iterations} iters, Metal MPS)"
    reg_mod.register_model(
        versioned_onnx_path,
        version=version,
        description=desc,
        arch=policy.arch_name,
        iterations=args.iterations,
        extra_meta=env_mod.io.policy_meta(args.residual, getattr(args, "straight_line", False),
                                          getattr(args, "perception", False), args.action_scale,
                                          args.action_bound, args.gait),
        activate=args.activate,
    )

    print("=" * 80)
    print(f"[*] Training finished successfully in {time.time() - start_time:.1f} seconds!")
    print("=" * 80)


def parse_args():
    parser = argparse.ArgumentParser(description="Train YuHou PPO Locomotion")
    parser.add_argument("--arch", type=str, default="titan_transformer",
                        choices=["perceptive_transformer", "perceptive_titan",
                                 "titan_transformer", "transformer", "deep_res", "mlp"],
                        help="Network architecture")
    parser.add_argument("--perception", action="store_true", default=False,
                        help="Enable hardware-grounded 60-dim perception layer (FSR + ToF + Mag + Telemetry)")
    parser.add_argument("--hidden-dim", type=int, default=512, help="Hidden dimension for deep_res / transformer")
    parser.add_argument("--mlp-hidden", type=lambda s: tuple(int(v) for v in s.split(",")), default=(512, 256, 128),
                        help="Hidden layers of --arch mlp, actor and critic (256,128 to resume runs before 2026-12-19)")
    parser.add_argument("--num-blocks", type=int, default=4, help="Number of residual blocks for deep_res")
    parser.add_argument("--num-layers", type=int, default=2, help="Number of transformer layers")
    parser.add_argument("--num-heads", type=int, default=4, help="Number of transformer attention heads")
    parser.add_argument("--num-envs", type=int, default=16, help="Parallel environments")
    parser.add_argument("--rollout-length", type=int, default=64, help="Rollout length per env")
    parser.add_argument("--iterations", type=int, default=500, help="Training iterations")
    parser.add_argument("--minibatch-size", type=int, default=512, help="Minibatch size")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="PPO update epochs per iteration")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda")
    parser.add_argument("--clip-coef", type=float, default=0.2, help="PPO clip coefficient")
    parser.add_argument("--ent-coef", type=float, default=0.001, help="Entropy coefficient")
    parser.add_argument("--vf-coef", type=float, default=0.5, help="Value loss coefficient")
    parser.add_argument("--max-grad-norm", type=float, default=0.5, help="Gradient clipping")
    parser.add_argument("--domain-rand", action="store_true", help="Enable push disturbances and friction shock")
    parser.add_argument("--perturb-prob", type=float, default=0.06,
                        help="> 0: push the base every 5-6 s (yuhou_rl_config)")
    parser.add_argument("--push-kick", type=float, default=0.0,
                        help="> 0: the push is a base velocity kick, dvx and dvy each up to this (m/s), every "
                             "3-5 s (legged_gym push_robots); needs --workers > 0")
    parser.add_argument("--push-scale", type=float, default=1.0,
                        help="push force multiplier (RANDOMIZE push_n 1-7.5 N; eval pushes 4-10 N x 0.1 s); "
                             "!= 1 needs --workers > 0")
    parser.add_argument("--obstacle-rand", action="store_true", help="Enable obstacle hurdle domain randomization")
    parser.add_argument("--resume-checkpoint", type=str, default=None,
                        help="Path to existing PyTorch .pt checkpoint to resume fine-tuning from")
    parser.add_argument("--privileged-critic", action="store_true",
                        help="Critic also reads sim-only state (base velocity, friction, payload, push); --arch mlp")
    parser.add_argument("--teacher-onnx", type=str, default=None, help="Teacher ONNX model for distillation")
    parser.add_argument("--distill-coef", type=float, default=0.0, help="Distillation loss coefficient")
    parser.add_argument("--action-scale", type=float, default=env_mod.io.ACTION_SCALE,
                        help="rad per unit action (R6 A/B: 0.08, or 0.057 = stall / kp); written into the ONNX")
    parser.add_argument("--action-bound", type=float, default=0.0,
                        help="> 0: absolute mode, legs = reference + action x room to the joint limit, at most this "
                             "(rad); 0: residual +-action_scale. Written into the ONNX")
    parser.add_argument("--init-std", type=float, default=0.0,
                        help="> 0: initial action std (default: the network's exp(-1.2) = 0.30)")
    parser.add_argument("--reward", choices=("full", "minimal"), default="full",
                        help="Reward set: full (~20 terms) or minimal (8, REWARD_MINIMAL in yuhou_rl_config)")
    parser.add_argument("--realism2", action="store_true",
                        help="Servo path of the electrical review: 20 ms PWM frame hold, 5-15 ms old IMU and pot "
                             "readings, per-joint stall scale 0.75-1.05 every episode")
    parser.add_argument("--servo-emf", action="store_true",
                        help="Servo back-EMF damping (share 0.5-1 of stall / w0) and leg rotor inertia (3e-3 kg m^2 "
                             "x 0.5-2) every episode (sim_realism emf, Tan 2018, BAM 2025)")
    parser.add_argument("--kp-scale", type=float, nargs=2, metavar=("LO", "HI"),
                        help="One log-uniform servo stiffness factor per episode, shared by every joint")
    parser.add_argument("--gait", choices=("quasi", "dynamic"), default="quasi",
                        help="Reference gait of --residual: quasi (yuhou_gait, 0.02 m/s) or dynamic (LIPM / ZMP, "
                             "software/ai/sim/dyngait, up to 0.24 m/s); sets V_REF, the clock and the command ranges, "
                             "written into the ONNX")
    parser.add_argument("--sim-dt", type=float, default=0.0,
                        help="> 0: physics step in s (0.002 halves the mj_step calls; evaluation stays at 1 ms)")
    parser.add_argument("--terrain", action="store_true",
                        help="Heightfield floor redrawn every episode: ramps, side slopes, bumps (yuhou_rl_terrain)")
    parser.add_argument("--residual", action="store_true", help="Enable residual reinforcement learning on biped gait")
    parser.add_argument("--straight-line", action="store_true",
                        help="Lock straight track (y=0, yaw=0) and upright spine")
    parser.add_argument("--target-speed", type=float, default=None,
                        help="Target forward speed in m/s (e.g. 0.35, 0.50)")
    parser.add_argument("--use-phase", action="store_true", help="Enable cyclic phase clock in observations (47-dim)")
    parser.add_argument("--version-tag", type=str, default="v9.0_titan_transformer",
                        help="Version tag for registration")
    parser.add_argument("--activate", action="store_true", help="Immediately activate the exported model")
    parser.add_argument("--log-interval", type=int, default=25, help="Log interval in iterations")
    parser.add_argument("--cpu", action="store_true", help="Force CPU training instead of MPS")
    parser.add_argument("--gpu-learner", action=argparse.BooleanOptionalAction, default=True,
                        help="PPO update on the GPU (MPS) in a thread while the CPU simulates the next rollout "
                             "(default on; --no-gpu-learner: everything on MPS in lockstep; --cpu: all on the CPU)")
    parser.add_argument("--workers", type=int, default=8,
                        help="Environment worker processes (0: the old thread pool)")
    parser.add_argument("--async-rollout", action="store_true",
                        help="Each worker steps at its own pace, served as it answers, one barrier a rollout "
                             "(collect_async; --gpu-learner, --workers > 0, no teacher)")
    parser.add_argument("--robots-per-env", type=int, default=1,
                        help="Robots spawned in each MuJoCo scene (worker processes only); all feed one PPO batch")
    parser.add_argument("--dr-curriculum", action="store_true",
                        help="Ramp domain randomization from --dr-start to 1 as the fall rate drops (--domain-rand)")
    parser.add_argument("--dr-start", type=float, default=0.0, help="First curriculum level (0: nominal)")
    parser.add_argument("--dr-step", type=float, default=0.1, help="Curriculum level increment")
    parser.add_argument("--cmd-curriculum", action="store_true",
                        help="With --dr-curriculum: past level 1, widen the command speeds (level 1 -> 2)")
    parser.add_argument("--dr-fall", type=float, default=0.2, help="Fall rate under which the level rises")
    parser.add_argument("--dr-window", type=int, default=20, help="Iterations between curriculum checks")
    parser.add_argument("--save-interval", type=int, default=20,
                        help="Write runs/<version-tag>/ckpt_latest.pt and policy_latest.onnx every N iterations")
    parser.add_argument("--symmetry", action="store_true",
                        help="Mirror loss: the actor's mean on the left <-> right mirror of the rollout "
                             "(io.mirror_maps) is pulled to the mirror of its mean")
    parser.add_argument("--symmetry-coef", type=float, default=100.0,
                        help="Weight of the --symmetry mirror loss (an MSE in action units: ~1/std^2 to match PPO)")
    parser.add_argument("--constant-lr", action="store_true", help="Keep the learning rate (no cosine decay)")
    parser.add_argument("--desired-kl", type=float, default=0.0,
                        help="> 0: adaptive lr toward this KL per update (rsl_rl; recommended 0.01), --lr the start")
    parser.add_argument("--max-lr", type=float, default=1e-2, help="Ceiling of the --desired-kl adaptive lr")
    parser.add_argument("--history", type=int, default=1,
                        help="Obs frames the actor stacks (--arch mlp); a 1-frame --resume-checkpoint warm-starts")
    parser.add_argument("--estimator-coef", type=float, default=0.0,
                        help="> 0 (--privileged-critic): auxiliary actor head regressing EST_NAMES (base vel, push)")
    parser.add_argument("--lcp", type=float, default=0.0,
                        help="> 0: Lipschitz-constrained policy gradient penalty weight (Chen et al. 2024 use 0.002)")
    parser.add_argument("--max-std", type=float, default=0.0,
                        help="> 0: ceiling of every action std, clamped after each optimizer step (0: no ceiling)")
    parser.add_argument("--caps", type=float, default=0.0,
                        help="> 0: CAPS temporal smoothness weight on the actor mean's second difference (Mysore et al."
                             " 2021), the 12 leg actions summed; try 10")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())

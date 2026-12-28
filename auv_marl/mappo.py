# -*- coding: utf-8 -*-
# =============================================================================
# auv_marl/mappo.py — Multi-Agent PPO (MAPPO) для команды AUV.
# Один файл — один метод. Формулы метода: docs/formulas_mappo.md (метки F1..F.., V1..V..).
# Нумерация строк в таблице соответствия docs/formulas_mappo.md — по этому файлу.
#
# Постановка MARL (DEC-POMDP с общей наградой команды):
#   * актор π_θ(a_i | o_i) — общая для однородных AUV политика по локальному наблюдению (CTDE);
#   * критик V_φ(s) — централизованная функция ценности по глобальному состоянию
#     s = конкатенация наблюдений всех AUV; используется только при обучении (GAE);
#   * GAE с централизованной V_φ, нормализация преимуществ, клиппированная value-loss.
# Источник: Yu C. et al. «The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games»
# (NeurIPS 2022, arXiv:2103.01955); официальная реализация marlbenchmark/on-policy.
# =============================================================================

from __future__ import annotations  # отложенные аннотации типов

import argparse  # разбор аргументов командной строки
from dataclasses import dataclass  # контейнер гиперпараметров
from typing import Dict, List, Optional, Tuple  # типы

import numpy as np  # массивы для среды и буфера
import torch  # нейросети и автодифференцирование
import torch.nn as nn  # модули сетей
from torch.distributions import Normal  # гауссова политика (диагональная)

from .core import (Box, EnvAdapter, add_common_args, add_method_args,  # общие компоненты ядра
                   load_config, make_env, mlp, orthogonal_init, resolve_device,  # сеть, инициализация, устройство
                   save_checkpoint, save_run_summary, set_seed)  # чекпоинты, сводки, сиды


# --------------------------------------------------------------------------- #
# Гиперпараметры MAPPO (значения по умолчанию — из статьи и официального кода)
# --------------------------------------------------------------------------- #

@dataclass  # контейнер настроек метода
class MAPPOConfig:  # гиперпараметры MAPPO
    """Параметры MAPPO: PPO-клип, GAE, число эпох, нормализация ценности, размеры сетей."""

    gamma: float = 0.99  # коэффициент дисконтирования γ
    gae_lambda: float = 0.95  # параметр GAE λ
    lr: float = 5e-4  # скорость обучения актора и критика (Adam, eps=1e-5)
    critic_lr: float = 5e-4  # скорость обучения критика
    clip_param: float = 0.2  # клиппирование PPO (и для политики, и для value-loss)
    ppo_epochs: int = 10  # число эпох обновления на один rollout (статья: 10–15)
    num_mini_batches: int = 1  # число мини-батчей (статья: не разбивать, 1)
    entropy_coef: float = 0.01  # коэффициент энтропийного бонуса σ
    value_loss_coef: float = 1.0  # коэффициент функции потерь критика (в официальном коде 1)
    max_grad_norm: float = 10.0  # максимальная норма градиента (clip_grad_norm)
    hidden: Tuple[int, ...] = (64, 64)  # ширины скрытых слоёв актора/критика
    actor_gain: float = 0.01  # gain ортогональной инициализации выходного слоя актора
    use_value_norm: bool = True  # нормализация целевых значений ценности (ValueNorm)
    use_feature_norm: bool = True  # LayerNorm на входе сетей (use_feature_normalization)
    use_clipped_value_loss: bool = True  # клиппированная функция потерь критика
    use_orthogonal: bool = True  # ортогональная инициализация весов
    activation: str = "relu"  # активация скрытых слоёв (use_ReLU=True в статье)


# --------------------------------------------------------------------------- #
# Нормализация цели ценности (ValueNorm из официального кода MAPPO)
# --------------------------------------------------------------------------- #

class ValueNorm:  # потоковая нормализация целевых значений ценности (running mean/std)
    """Debiased running mean/var цели ценности; нормализует return, денормализует V при GAE."""

    def __init__(self, beta: float = 0.99999, epsilon: float = 1e-5,  # скорость забывания и стабилизатор
                 device: torch.device = torch.device("cpu")) -> None:  # устройство тензоров
        self.beta = beta  # коэффициент экспоненциального сглаживания
        self.epsilon = epsilon  # нижняя граница дебайесинга
        self.device = device  # устройство
        self.running_mean = torch.zeros(1, device=device)  # сглаженное среднее цели
        self.running_mean_sq = torch.zeros(1, device=device)  # сглаженное среднее квадрата цели
        self.debiasing_term = torch.zeros(1, device=device)  # сумма весов сглаживания (дебайесинг)

    def reset(self) -> None:  # сброс накопленных статистик
        """Обнуляет статистики нормализатора."""
        self.running_mean.zero_()  # среднее в ноль
        self.running_mean_sq.zero_()  # среднее квадрата в ноль
        self.debiasing_term.zero_()  # дебайесинг в ноль

    def running_mean_var(self) -> Tuple[torch.Tensor, torch.Tensor]:  # дебайесированные mean и var
        """(mean, var) с поправкой на дебайесинг и нижней границей дисперсии 1e-2."""
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)  # среднее с дебайесингом
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)  # среднее квадрата
        debiased_var = (debiased_mean_sq - debiased_mean ** 2).clamp(min=1e-2)  # дисперсия с нижней границей
        return debiased_mean, debiased_var  # возвращаем пару

    @torch.no_grad()  # обновление статистик без градиента
    def update(self, target: torch.Tensor) -> None:  # подпитка целевыми значениями R_hat
        """Экспоненциальное обновление среднего и среднего квадрата цели ценности."""
        target = target.to(self.device).float()  # приводим к устройству и float32
        batch_mean = target.mean()  # среднее батча целей
        batch_sq_mean = (target ** 2).mean()  # среднее квадратов батча целей
        weight = self.beta  # вес старой статистики
        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))  # running_mean ← β·mean + (1−β)·batch_mean
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))  # то же для квадрата
        self.debiasing_term.mul_(weight).add_(1.0 - weight)  # накопление суммы весов

    def normalize(self, target: torch.Tensor) -> torch.Tensor:  # нормализация цели ценности
        """(target − mean) / sqrt(var): цель ценности регрессирует к нормализованному значению."""
        mean, var = self.running_mean_var()  # дебайесированные статистики
        return (target - mean) / torch.sqrt(var)  # нормированный таргет

    def denormalize(self, value: torch.Tensor) -> torch.Tensor:  # денормализация выхода критика
        """value · sqrt(var) + mean: возвращает V_φ в исходный масштаб для GAE."""
        mean, var = self.running_mean_var()  # дебайесированные статистики
        return value * torch.sqrt(var) + mean  # обратное преобразование


# --------------------------------------------------------------------------- #
# Актор (децентрализованная политика) и централизованный критик
# --------------------------------------------------------------------------- #

def _build_mlp(in_dim: int, hidden: Tuple[int, ...], out_dim: int,  # сборка MLP в стиле MAPPO
               activation: str, use_orthogonal: bool, use_feature_norm: bool,  # активация/инициализация/LayerNorm
               out_gain: float = 1.0) -> nn.Module:  # gain выходного слоя
    """MLP с опциональным LayerNorm на входе; скрытые слои — ортогональная init с gain активации."""
    layers: List[nn.Module] = []  # список слоёв
    if use_feature_norm:  # включена нормализация входных признаков
        layers.append(nn.LayerNorm(in_dim))  # слой LayerNorm на входе (use_feature_normalization)
    gain_hidden = 2.0 ** 0.5 if activation == "relu" else 1.0 / 3.0 ** 0.5  # gain скрытых слоёв (calculate_gain)
    last = in_dim  # размерность предыдущего слоя
    for width in hidden:  # по скрытым слоям
        linear = nn.Linear(last, width)  # линейный слой слоя скрытой ширины
        if use_orthogonal:  # ортогональная инициализация
            nn.init.orthogonal_(linear.weight, gain=gain_hidden)  # W ортогонально с gain активации
            nn.init.constant_(linear.bias, 0.0)  # b = 0
        layers.append(linear)  # добавляем линейный слой
        layers.append(nn.ReLU() if activation == "relu" else nn.Tanh())  # выбранная активация
        last = width  # обновляем входную размерность
    out_layer = nn.Linear(last, out_dim)  # выходной линейный слой
    if use_orthogonal:  # ортогональная инициализация выхода
        nn.init.orthogonal_(out_layer.weight, gain=out_gain)  # выход с заданным gain (0.01 у актора)
        nn.init.constant_(out_layer.bias, 0.0)  # b = 0
    layers.append(out_layer)  # добавляем выходной слой
    return nn.Sequential(*layers)  # собираем Sequential


class Actor(nn.Module):  # децентрализованная политика π_θ(a_i | o_i)
    """Диагональная гауссова политика: MLP выдаёт μ(o); log σ — отдельный обучаемый вектор (state-independent)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: Tuple[int, ...],  # размерности и ширина слоёв
                 cfg: MAPPOConfig, low: np.ndarray, high: np.ndarray) -> None:  # параметры и границы действия
        super().__init__()  # инициализация nn.Module
        self.body = _build_mlp(obs_dim, hidden, act_dim, cfg.activation,  # тело актора: o -> μ (без активации выхода)
                               cfg.use_orthogonal, cfg.use_feature_norm,  # инициализация и LayerNorm
                               out_gain=cfg.actor_gain)  # gain выхода актора 0.01
        self.log_std = nn.Parameter(torch.zeros(act_dim))  # обучаемый log σ (не зависит от состояния, DiagGaussian.logstd)
        self.register_buffer("act_low", torch.as_tensor(low, dtype=torch.float32))  # нижние границы действия
        self.register_buffer("act_high", torch.as_tensor(high, dtype=torch.float32))  # верхние границы действия

    def distribution(self, obs: torch.Tensor) -> Normal:  # гауссово распределение действий
        """DiagGaussian: μ = body(o), σ = exp(log_std) (одинаковая для всех состояний), без tanh-сжатия."""
        mu = self.body(obs)  # среднее распределения из MLP
        log_std = self.log_std.clamp(-20.0, 2.0)  # ограничение log σ ([-20, 2]) для стабильности
        std = log_std.exp().expand_as(mu)  # σ (размер как μ)
        return Normal(mu, std)  # диагональный гауссовский закон

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:  # выбор действия + log π
        """Режим (μ) при deterministic=True, иначе выборка; возвращает (a, log π(a|o)) без tanh-сжатия."""
        dist = self.distribution(obs)  # распределение для батча наблюдений
        action = dist.mean if deterministic else dist.sample()  # детерминированное действие — μ, стохастическое — выборка
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)  # log π(a|o) = Σ_j log N(a_j; μ_j, σ_j²)
        return action, log_prob  # сырые действия (ограничение границами — в адаптере среды)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # оценка сохранённых действий
        """log π_θ(a|o) и энтропия H(π_θ(·|o)) для батча сохранённых действий."""
        dist = self.distribution(obs)  # текущее распределение π_θ
        log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)  # log π_θ(a|o)
        entropy = dist.entropy().sum(dim=-1)  # энтропия диагонального гауссова закона по измерениям
        return log_prob, entropy  # возвращаем пару


class Critic(nn.Module):  # централизованный критик V_φ(s) по глобальному состоянию команды
    """MLP: глобальное состояние s -> скалярная оценка ценности V_φ(s) (используется только при обучении)."""

    def __init__(self, state_dim: int, hidden: Tuple[int, ...], cfg: MAPPOConfig) -> None:  # размерность состояния
        super().__init__()  # инициализация nn.Module
        self.body = _build_mlp(state_dim, hidden, 1, cfg.activation,  # тело критика: s -> V (выход линейный)
                               cfg.use_orthogonal, cfg.use_feature_norm,  # инициализация и LayerNorm
                               out_gain=1.0)  # gain выхода критика 1.0

    def forward(self, state: torch.Tensor) -> torch.Tensor:  # оценка ценности состояния
        """V_φ(s) для батча глобальных состояний (форма (B, 1))."""
        return self.body(state)  # выход MLP (B, 1)


# --------------------------------------------------------------------------- #
# Буфер rollout команды (on-policy, время × агент)
# --------------------------------------------------------------------------- #

class RolloutBuffer:  # хранилище одного rollout: obs (T,N,obs_dim), share_obs (T,state_dim), etc.
    """Хранит траекторию команды для одной эпохи сбора опыта; после обучения очищается."""

    def __init__(self, steps: int, n_agents: int, obs_dim: int,  # длина rollout, число AUV, размерность наблюдения
                 act_dim: int, device: torch.device) -> None:  # размерность действия и устройство
        self.steps = steps  # число шагов rollout
        self.n_agents = n_agents  # число агентов
        self.obs_dim = obs_dim  # размерность локального наблюдения
        self.act_dim = act_dim  # размерность действия
        self.device = device  # устройство тензоров батча
        self.obs = np.zeros((steps, n_agents, obs_dim), dtype=np.float32)  # локальные наблюдения o_i^t
        self.share_obs = np.zeros((steps, n_agents, n_agents * obs_dim), dtype=np.float32)  # глобальное состояние s_t (одинаково для всех строк)
        self.actions = np.zeros((steps, n_agents, act_dim), dtype=np.float32)  # действия a_i^t
        self.log_probs = np.zeros((steps, n_agents, 1), dtype=np.float32)  # log π_old(a_i^t | o_i^t)
        self.rewards = np.zeros((steps, n_agents, 1), dtype=np.float32)  # награды r_i^t (общая награда команды)
        self.values = np.zeros((steps, n_agents, 1), dtype=np.float32)  # оценки V_φ(s_t)
        self.masks = np.ones((steps, n_agents, 1), dtype=np.float32)  # маски продолжения эпизода (0 после done)
        self.advantages = np.zeros((steps, n_agents, 1), dtype=np.float32)  # GAE-преимущества A_i^t
        self.returns = np.zeros((steps, n_agents, 1), dtype=np.float32)  # цель ценности R_hat_i^t = A_i^t + V(s_t)
        self.step = 0  # текущий указатель записи

    def insert(self, obs: np.ndarray, share_obs: np.ndarray, actions: np.ndarray,  # запись шага команды
               log_probs: np.ndarray, rewards: np.ndarray, values: np.ndarray, masks: np.ndarray) -> None:  # маски done
        """Кладёт шаг rollout (N агентов) в буфер; share_obs дублируется для всех строк агентов."""
        t = self.step  # текущий временной индекс
        self.obs[t] = obs  # локальные наблюдения (N, obs_dim)
        self.share_obs[t] = np.broadcast_to(share_obs[None, :], (self.n_agents, self.n_agents * self.obs_dim))  # глобальное состояние всем строкам
        self.actions[t] = np.asarray(actions).reshape(self.n_agents, self.act_dim)  # действия (N, act_dim)
        self.log_probs[t] = np.asarray(log_probs).reshape(self.n_agents, 1)  # старые log π (N, 1)
        self.rewards[t] = np.asarray(rewards).reshape(self.n_agents, 1)  # награды (N, 1)
        self.values[t] = np.asarray(values).reshape(self.n_agents, 1)  # оценки V_φ(s_t) (N, 1)
        self.masks[t] = np.asarray(masks).reshape(self.n_agents, 1)  # маски продолжения (N, 1)
        self.step = min(self.step + 1, self.steps)  # сдвигаем указатель

    def compute_gae(self, next_values: np.ndarray, value_norm: Optional[ValueNorm],  # расчёт GAE + returns
                    gamma: float, gae_lambda: float) -> None:  # параметры дисконта
        """GAE с централизованной V_φ: δ_t = r_t + γ(1−d_t)V(s_{t+1}) − V(s_t); A_t = Σ (γλ)^l δ_{t+l}; R = A + V."""
        next_values = np.asarray(next_values, dtype=np.float32).reshape(-1)  # V(s_T) на последнем шаге (N,)
        for i in range(self.n_agents):  # для каждого агента отдельно (строки буфера)
            gae = 0.0  # накопленное преимущество GAE
            for t in reversed(range(self.step)):  # обратный проход по времени
                v_next = float(next_values[i]) if t == self.step - 1 else float(self.values[t + 1, i, 0])  # V(s_{t+1})
                v_cur = float(self.values[t, i, 0])  # V(s_t)
                if value_norm is not None:  # нормализованная ценность — денормализуем для GAE
                    v_next = float(value_norm.denormalize(torch.tensor([[v_next]]))[0, 0])  # денормализованное V(s_{t+1})
                    v_cur = float(value_norm.denormalize(torch.tensor([[v_cur]]))[0, 0])  # денормализованное V(s_t)
                mask_next = float(self.masks[t, i, 0])  # маска продолжения эпизода после шага t (1 − d_t)
                delta = float(self.rewards[t, i, 0]) + gamma * v_next * mask_next - v_cur  # TD-ошибка δ_t
                gae = delta + gamma * gae_lambda * mask_next * gae  # рекурсия GAE до горизонта
                self.advantages[t, i, 0] = gae  # сохраняем преимущество A_i^t
                self.returns[t, i, 0] = gae + v_cur  # цель ценности R_hat_i^t = A_i^t + V(s_t)
        if value_norm is not None:  # обновляем статистики нормализатора на новых целях
            value_norm.update(torch.as_tensor(self.returns[: self.step]).reshape(-1))  # подпитка ValueNorm целевыми значениями

    def normalize_advantages(self) -> None:  # нормализация преимуществ по всему батчу
        """(A − mean A) / (std A + 1e-5) по всем агентам и шагам (как в MAPPO)."""
        adv = self.advantages[: self.step].reshape(-1)  # все преимущества одним вектором
        mean = adv.mean()  # среднее преимуществ
        std = adv.std()  # стандартное отклонение
        self.advantages[: self.step] = ((self.advantages[: self.step] - mean) / (std + 1e-5)).astype(np.float32)  # нормализуем

    def reset(self) -> None:  # очистка буфера перед новым rollout
        """Обнуляет указатель записи; значения перезаписываются при insert."""
        self.step = 0  # сбрасываем указатель

    def flatten(self) -> Dict[str, torch.Tensor]:  # приведение буфера к тензорному батчу (T·N строк)
        """Возвращает все поля как тензоры на device, форма (T·N, ...)."""
        n = self.step * self.n_agents  # число строк батча
        def to_t(x: np.ndarray) -> torch.Tensor:  # локальная функция перевода в тензор
            return torch.as_tensor(x.reshape(n, -1), device=self.device)  # разворачиваем и переносим
        return {"obs": to_t(self.obs[: self.step]),  # локальные наблюдения (T·N, obs_dim)
                "share_obs": to_t(self.share_obs[: self.step]),  # глобальное состояние (T·N, state_dim)
                "actions": to_t(self.actions[: self.step]),  # действия (T·N, act_dim)
                "log_probs": to_t(self.log_probs[: self.step]),  # старые log π (T·N, 1)
                "rewards": to_t(self.rewards[: self.step]),  # награды (T·N, 1)
                "values": to_t(self.values[: self.step]),  # старые V (T·N, 1)
                "advantages": to_t(self.advantages[: self.step]),  # нормализованные A (T·N, 1)
                "returns": to_t(self.returns[: self.step])}  # цели ценности R_hat (T·N, 1)


# --------------------------------------------------------------------------- #
# Агент MAPPO: сети, оптимизаторы и PPO-обновление
# --------------------------------------------------------------------------- #

class MAPPOAgent:  # обёртка актора, критика и оптимизаторов MAPPO
    """Общая политика π_θ для однородных AUV и централизованный критик V_φ(s)."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: MAPPOConfig,  # размерности задачи и параметры
                 action_space: Box, device: torch.device) -> None:  # границы действия и устройство
        self.device = device  # устройство обучения
        self.cfg = cfg  # гиперпараметры
        state_dim = obs_dim  # глобальное состояние = конкатенация наблюдений (размер задаётся в train_mappo)
        self.state_dim = state_dim  # сохраняем размерность состояния (уточняется в train_mappo)
        self.actor = Actor(obs_dim, act_dim, cfg.hidden, cfg,  # децентрализованный актор π_θ
                           action_space.low, action_space.high).to(device)  # переносим на устройство
        self.critic: Optional[Critic] = None  # критик создаётся в train_mappo после определения state_dim
        self.value_norm = ValueNorm(device=device) if cfg.use_value_norm else None  # ValueNorm для цели ценности
        self.opt_actor = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr, eps=1e-5)  # оптимизатор актора (Adam, eps=1e-5)
        self.opt_critic: Optional[torch.optim.Adam] = None  # оптимизатор критика создаётся вместе с критиком

    def init_critic(self, state_dim: int) -> None:  # создание централизованного критика
        """Создаёт критик V_φ(s) и его оптимизатор для заданной размерности глобального состояния."""
        self.state_dim = state_dim  # сохраняем размерность состояния
        self.critic = Critic(state_dim, self.cfg.hidden, self.cfg).to(self.device)  # критик V_φ(s)
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.critic_lr, eps=1e-5)  # Adam для критика

    def global_state(self, obs: np.ndarray) -> np.ndarray:  # сборка глобального состояния команды
        """s_t = flatten(o_1^t, ..., o_N^t): конкатенация локальных наблюдений всех AUV (как в MAPPO для MPE)."""
        return obs.reshape(-1).astype(np.float32)  # плоский вектор состояния (N·obs_dim)

    @torch.no_grad()  # сбор действий без градиентов
    def collect(self, obs: np.ndarray, deterministic: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:  # шаг сбора опыта
        """Возвращает (actions[N,act_dim], log_probs[N,1], values[N,1]) для текущего наблюдения команды."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)  # (N, obs_dim)
        actions, log_probs = self.actor.act(obs_t, deterministic=deterministic)  # действия и log π_θ(a_i|o_i)
        state = torch.as_tensor(self.global_state(obs), dtype=torch.float32, device=self.device)[None, :]  # глобальное состояние s_t
        value = self.critic(state)  # V_φ(s_t) (1, 1)
        return actions.cpu().numpy(), log_probs.cpu().numpy(), value.expand(obs.shape[0], 1).cpu().numpy()  # numpy-результаты команды

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:  # PPO-обновление актора и критика (формулы F4..F9)
        """Вычисляет L_clip(θ), L_vf(φ) с клиппированной ценностью, энтропийный бонус и делает шаги Adam."""
        obs, state, actions = batch["obs"], batch["share_obs"], batch["actions"]  # o_i, s, a_i
        old_logp = batch["log_probs"]  # log π_old(a_i|o_i)
        adv = batch["advantages"]  # нормализованные A_i
        returns = batch["returns"]  # цели ценности R_hat_i
        old_values = batch["values"]  # старые V_φ_old(s)
        logp, entropy = self.actor.evaluate(obs, actions)  # текущие log π_θ(a_i|o_i) и H(π_θ)
        ratio = torch.exp(logp - old_logp)  # отношение правдоподобия r_i(θ) = π_θ/π_old (F1)
        surr1 = ratio * adv  # r_i(θ)·A_i
        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_param, 1.0 + self.cfg.clip_param) * adv  # clip(r_i,1−ε,1+ε)·A_i
        policy_loss = -torch.min(surr1, surr2).mean()  # −L_clip(θ) (F2)
        actor_loss = policy_loss - self.cfg.entropy_coef * entropy.mean()  # −L_clip − σ·H (максимизация энтропии)
        self.opt_actor.zero_grad()  # обнуляем градиенты актора
        actor_loss.backward()  # градиент по θ
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.max_grad_norm)  # клиппирование нормы градиента актора
        self.opt_actor.step()  # шаг Adam по θ
        values = self.critic(state)  # текущие V_φ(s) (F3)
        if self.cfg.use_value_norm:  # нормализация цели ценности
            self.value_norm.update(returns)  # обновляем статистику ValueNorm (до вычисления ошибок)
            target = self.value_norm.normalize(returns)  # нормированная цель r_hat
            err_orig = target - values  # ошибка без клиппирования
            clipped = old_values + (values - old_values).clamp(-self.cfg.clip_param, self.cfg.clip_param)  # V_φ_clip
            err_clip = target - clipped  # ошибка клиппированной ценности
        else:  # без нормализации
            err_orig = returns - values  # ошибка без клиппирования
            clipped = old_values + (values - old_values).clamp(-self.cfg.clip_param, self.cfg.clip_param)  # V_φ_clip
            err_clip = returns - clipped  # ошибка клиппированной ценности
        loss_orig = err_orig.pow(2).mean()  # (V_φ − R_hat)² (F5)
        loss_clip = err_clip.pow(2).mean()  # (V_φ_clip − R_hat)² (F5)
        value_loss = torch.max(loss_orig, loss_clip) if self.cfg.use_clipped_value_loss else loss_orig  # max из двух (F5)
        critic_loss = self.cfg.value_loss_coef * value_loss  # масштабирование коэффициентом
        self.opt_critic.zero_grad()  # обнуляем градиенты критика
        critic_loss.backward()  # градиент по φ
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.max_grad_norm)  # клиппирование нормы градиента критика
        self.opt_critic.step()  # шаг Adam по φ
        return {"policy_loss": float(policy_loss.item()), "value_loss": float(value_loss.item()),  # метрики шага
                "entropy": float(entropy.mean().item()),  # средняя энтропия политики
                "ratio_mean": float(ratio.mean().item())}  # среднее отношение правдоподобия


# --------------------------------------------------------------------------- #
# Цикл обучения MAPPO на команде AUV (rollout -> GAE -> PPO-эпохи)
# --------------------------------------------------------------------------- #

def train_mappo(env: EnvAdapter, cfg: MAPPOConfig, device: torch.device,  # среда, параметры, устройство
                seed: int = 0, episodes: int = 100, out_dir: str = "runs",  # сид, число эпизодов, каталог логов
                steps_per_update: Optional[int] = None) -> Dict[str, object]:  # длина rollout (по умолчанию весь эпизод)
    """Собирает rollout команды, считает GAE централизованной V_φ и выполняет ppo_epochs обновлений (CTDE)."""
    set_seed(seed)  # фиксируем сиды
    n_agents = env.n_agents  # число AUV
    obs0 = env.reset()  # начальные наблюдения команды
    obs_dim, act_dim = obs0.shape[1], env.action_space.shape[0]  # размерности задачи
    actor = MAPPOAgent(obs_dim, act_dim, cfg, env.action_space, device)  # актор и (позже) критик
    actor.init_critic(n_agents * obs_dim)  # централизованный критик по глобальному состоянию N·obs_dim
    max_len = env.max_steps if hasattr(env, "max_steps") else episodes  # горизонт эпизода среды
    roll_len = min(steps_per_update or max_len, max_len)  # длина rollout для одного обновления
    all_next_values = np.zeros((roll_len, n_agents, 1), dtype=np.float32)  # значения V(s_{t+1}) для GAE
    returns_history: List[float] = []  # история средней награды команды
    log_rows: List[Dict[str, float]] = []  # история метрик обновлений
    for episode in range(episodes):  # внешний цикл по эпизодам
        buffer = RolloutBuffer(roll_len, n_agents, obs_dim, act_dim, device)  # новый буфер rollout
        obs = env.reset()  # сброс эпизода (наблюдения команды)
        episode_return = np.zeros(n_agents, dtype=np.float32)  # накопленная награда агентов
        for t in range(roll_len):  # сбор rollout длины roll_len
            actions, log_probs, values = actor.collect(obs)  # действия, log π_old, V_φ(s_t)
            next_obs, rewards, dones, _ = env.step(actions)  # шаг среды Webots/MATLAB/Mock
            buffer.insert(obs, actor.global_state(obs), actions, log_probs, rewards, values,  # записываем шаг
                          np.repeat((1.0 - dones.astype(np.float32))[:, None], 1, axis=1))  # маска продолжения после шага (T,N,1)
            episode_return += rewards  # накапливаем награду команды
            obs = next_obs  # наблюдаем следующее состояние
            if bool(np.all(dones)):  # эпизод завершился у всей команды
                obs = env.reset()  # начинаем новый эпизод внутри rollout (как в MAPPO)
            _, _, next_values = actor.collect(obs)  # V_φ(s_{t+1}) для финального шага
            all_next_values[t] = next_values  # сохраняем для tail GAE
        buffer.compute_gae(all_next_values[roll_len - 1], actor.value_norm,  # GAE с централизованной V_φ (по последнему шагу)
                           cfg.gamma, cfg.gae_lambda)  # γ и λ
        buffer.normalize_advantages()  # нормализуем преимущества по батчу
        batch = buffer.flatten()  # тензорный батч (T·roll_len·N строк)
        for _ in range(cfg.ppo_epochs):  # эпохи обновления PPO (10–15 в статье)
            shuffled = torch.randperm(batch["obs"].shape[0], device=device)  # случайный порядок строк
            chunks = torch.chunk(shuffled, cfg.num_mini_batches)  # разбиение на мини-батчи (1 в статье)
            for idx in chunks:  # по мини-батчам
                mini = {k: v[idx] for k, v in batch.items()}  # выборка мини-батча
                stats = actor.update(mini)  # PPO-шаг актора и критика
                log_rows.append(stats)  # сохраняем метрики шага
        returns_history.append(float(np.mean(episode_return)))  # средняя награда агента за rollout
    last = log_rows[-1] if log_rows else {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "ratio_mean": 1.0}  # последние метрики
    metrics = {"episode_return_mean": float(np.mean(returns_history)) if returns_history else 0.0,  # средняя награда
               "episode_return_last10": float(np.mean(returns_history[-10:])) if returns_history else 0.0,  # последние 10
               "policy_loss_last": last["policy_loss"], "value_loss_last": last["value_loss"],  # последние потери
               "entropy_last": last["entropy"], "ratio_mean_last": last["ratio_mean"],  # энтропия и среднее r_i
               "episodes": episodes, "steps_per_update": roll_len}  # метаданные обучения
    metrics["summary_path"] = save_run_summary(out_dir, "MAPPO", seed, metrics, cfg.__dict__)  # сохраняем сводку
    return {"metrics": metrics, "agent": actor}  # возвращаем метрики и обученного агента


def build_argparser() -> argparse.ArgumentParser:  # парсер аргументов MAPPO
    """Общие аргументы среды + гиперпараметры MAPPO."""
    argparser = argparse.ArgumentParser(description="MAPPO для команды AUV (один файл — один метод)")  # парсер
    add_common_args(argparser)  # аргументы среды/сида/выходов
    add_method_args(argparser)  # аргументы lr, gamma, batch-size, buffer-size, hidden, tau, checkpoint
    argparser.add_argument("--ppo-epochs", type=int, default=10, help="Эпохи обновления PPO на один rollout")  # эпохи
    argparser.add_argument("--num-mini-batches", type=int, default=1, help="Число мини-батчей на эпоху")  # мини-батчи
    argparser.add_argument("--clip-param", type=float, default=0.2, help="Клиппирование PPO ε")  # clip ε
    argparser.add_argument("--gae-lambda", type=float, default=0.95, help="Параметр GAE λ")  # GAE λ
    argparser.add_argument("--entropy-coef", type=float, default=0.01, help="Коэффициент энтропии σ")  # σ
    argparser.add_argument("--value-loss-coef", type=float, default=1.0, help="Коэффициент value-loss")  # vf coef
    argparser.add_argument("--critic-lr", type=float, default=5e-4, help="Скорость обучения критика")  # lr критика
    argparser.add_argument("--max-grad-norm", type=float, default=10.0, help="Максимальная норма градиента")  # clip grad norm
    argparser.add_argument("--steps-per-update", type=int, default=None, help="Длина rollout на одно обновление")  # rollout len
    return argparser  # парсер с аргументами MAPPO


def parse_mappo_config(args: argparse.Namespace) -> MAPPOConfig:  # argparse -> MAPPOConfig
    """Собирает MAPPOConfig из аргументов командной строки."""
    return MAPPOConfig(gamma=args.gamma, gae_lambda=args.gae_lambda, lr=args.lr, critic_lr=args.critic_lr,  # дисконт/GAE/lr
                       clip_param=args.clip_param, ppo_epochs=args.ppo_epochs,  # клип и эпохи
                       num_mini_batches=args.num_mini_batches, entropy_coef=args.entropy_coef,  # батчи и энтропия
                       value_loss_coef=args.value_loss_coef, max_grad_norm=args.max_grad_norm,  # value-loss и норма градиента
                       hidden=tuple(args.hidden))  # ширины скрытых слоёв


def main(argv: Optional[List[str]] = None) -> None:  # точка входа CLI MAPPO
    """Запуск обучения MAPPO из командной строки: python -m auv_marl.mappo --env mock."""
    args = build_argparser().parse_args(argv)  # разбор аргументов
    config = load_config(args.config)  # JSON-конфиг среды (пустой для Mock)
    device = resolve_device(args.device)  # устройство обучения
    env = make_env(args, config)  # адаптер среды (Mock/Webots/MATLAB)
    try:  # обучение с обязательным закрытием среды
        cfg = parse_mappo_config(args)  # гиперпараметры MAPPO
        result = train_mappo(env, cfg, device, seed=args.seed, episodes=args.episodes,  # запуск обучения
                             out_dir=args.out_dir, steps_per_update=args.steps_per_update)  # длина rollout
        print(result["metrics"])  # печатаем метрики
        if args.checkpoint:  # если запрошен чекпоинт
            save_checkpoint(args.checkpoint, {"actor": result["agent"].actor.state_dict(),  # веса актора
                                              "critic": result["agent"].critic.state_dict()})  # веса критика
    finally:  # всегда закрываем среду
        env.close()  # освобождаем Webots/MATLAB


if __name__ == "__main__":  # запуск модуля как скрипта
    main()  # вызываем точку входа

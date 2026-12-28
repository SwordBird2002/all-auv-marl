# -*- coding: utf-8 -*-
# =============================================================================
# auv_marl/td3.py — MATD3 (Multi-Agent Twin Delayed DDPG) для команды AUV.
# Один файл — один метод. Формулы: docs/formulas_td3.md (метки V1..V6, F1..F11).
# Нумерация строк в таблице соответствия docs/formulas_td3.md — по этому файлу.
#
# Постановка MARL (CTDE, Ackermann et al., 2019 — «Reducing Overestimation Bias
# in Multi-Agent Domains Using Double Centralized Critics»):
#   * детерминированные политики μ_i(o_i | θ_i) по локальному наблюдению (исполнение
#     децентрализованное);
#   * ДВА централизованных критика Q_{i,1}(x, A), Q_{i,2}(x, A) на агента —
#     цель обучения берёт минимум из двух (clipped double-Q, снижает переоценку);
#   * сглаживание target-политики: к действию target-политики добавляется шум
#     ε ~ clip(N(0, σ), −c, c), действия всех агентов + шум в цели критика;
#   * задержанные обновления политики и target-сетей: политика и target обновляются
#     раз в d=2 шага обновления критика;
#   * мягкое обновление target-сетей τ=0.01 (значение MADDPG/таблицы MATD3; в TD3 τ=0.005).
# Источник: Ackermann J., Gabler V., Osa T., Sugiyama M. arXiv:1910.01465v2 (2019);
# базовый TD3: Fujimoto S., van Hoof H., Meger D. arXiv:1802.09477 (ICML 2018).
# =============================================================================

from __future__ import annotations  # отложенные аннотации типов

import argparse  # разбор аргументов командной строки
from dataclasses import dataclass  # контейнер гиперпараметров
from typing import Dict, List, Optional, Tuple  # типы

import numpy as np  # массивы для среды и буфера
import torch  # нейросети и автодифференцирование
import torch.nn as nn  # модули сетей

from .core import (Box, EnvAdapter, add_common_args, add_method_args,  # общие компоненты ядра
                   hard_update, load_config, make_env, mlp, resolve_device,  # сеть, устройство, фабрика среды
                   save_checkpoint, save_run_summary, set_seed, soft_update)  # чекпоинты, сводки, сиды


# --------------------------------------------------------------------------- #
# Гиперпараметры MATD3 (значения по умолчанию — из статьи Ackermann et al., 2019
# и базового TD3 Fujimoto et al., 2018)
# --------------------------------------------------------------------------- #

@dataclass  # контейнер настроек метода
class TD3Config:  # гиперпараметры MATD3
    """Параметры MATD3: двойной критик, задержка политики d=2, сглаживание target-политики."""

    gamma: float = 0.95  # коэффициент дисконтирования γ (MATD3, таблица статьи Ackermann et al.: γ=0.95; TD3: 0.99)
    tau: float = 0.01  # коэффициент мягкого обновления target-сетей τ (MATD3: τ=0.01; TD3: 0.005)
    lr_actor: float = 1e-2  # скорость обучения политик (MATD3: Adam lr=0.01; TD3: 1e-3)
    lr_critic: float = 1e-2  # скорость обучения критиков (MATD3: Adam lr=0.01; TD3: 1e-3)
    batch_size: int = 1000  # размер мини-батча (MATD3, статья: лучшее значение b=1000 из сетки 256/1000)
    buffer_size: int = 1_000_000  # ёмкость буфера воспроизведения (MATD3: 10^6)
    hidden: Tuple[int, ...] = (64, 64)  # ширины скрытых слоёв (MATD3: 64×64, ReLU)
    activation: str = "relu"  # активация скрытых слоёв (ReLU)
    exploration_noise: float = 0.1  # σ гауссова шума исследования N(0, 0.1) (TD3, статья)
    target_noise: float = 0.2  # σ шума сглаживания target-политики ε ~ N(0, 0.2) (TD3/MATD3)
    noise_clip: float = 0.5  # граница клиппирования шума ε (TD3/MATD3: c=0.5)
    policy_delay: int = 2  # задержка обновлений политики d=2 (MATD3: d=2; TD3: policy_freq=2)
    update_every: int = 100  # период обновления в шагах среды (MADDPG/MATD3: 100 шагов)
    warmup_steps: Optional[int] = None  # порог заполненности буфера (None → batch_size · горизонт)
    grad_clip: float = 0.5  # ограничение нормы градиента (grad_norm_clipping=0.5 как в MADDPG)
    actor_reg: float = 1e-3  # L2-регуляризация выхода политики (p_reg * 1e-3, как в MADDPG)
    share_networks: bool = True  # общие сети для однородных AUV (или отдельные сети на агента)


# --------------------------------------------------------------------------- #
# Детерминированная политика и двойной централизованный критик
# --------------------------------------------------------------------------- #

class DeterministicActor(nn.Module):  # детерминированная политика μ_i(o_i | θ_i)
    """MLP: локальное наблюдение o_i -> действие a_i в границах среды; выход масштабируется линейно из tanh."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: Tuple[int, ...],  # размерности и ширина слоёв
                 activation: str, low: np.ndarray, high: np.ndarray) -> None:  # активация и границы действия
        super().__init__()  # инициализация nn.Module
        self.body = mlp(obs_dim, hidden, act_dim, activation)  # тело политики: o_i -> сырое действие (без активации выхода)
        self.register_buffer("act_low", torch.as_tensor(low, dtype=torch.float32))  # нижние границы действия среды
        self.register_buffer("act_high", torch.as_tensor(high, dtype=torch.float32))  # верхние границы действия среды

    def raw(self, obs: torch.Tensor) -> torch.Tensor:  # сырой выход политики до tanh
        """body(o_i) — выход без активации (используется для L2-регуляризации политики, как в MADDPG)."""
        return self.body(obs)  # линейный выход MLP

    def forward(self, obs: torch.Tensor) -> torch.Tensor:  # прямой проход политики
        """a_i = low + (high − low) ⊙ (tanh(body(o_i)) + 1)/2 — детерминированное действие в границах среды."""
        raw = torch.tanh(self.body(obs))  # tanh(body) ∈ (−1, 1)
        return self.act_low + (raw + 1.0) * 0.5 * (self.act_high - self.act_low)  # линейное масштабирование в [low, high]


class TwinCentralizedCritic(nn.Module):  # пара централизованных критиков Q_{i,1}, Q_{i,2}
    """Две независимые MLP-сети: (глобальное состояние x, совместные действия a_1..a_N) -> (Q_{i,1}, Q_{i,2})."""

    def __init__(self, state_dim: int, n_agents: int, act_dim: int,  # размерности входа
                 hidden: Tuple[int, ...], activation: str) -> None:  # ширины слоёв и активация
        super().__init__()  # инициализация nn.Module
        in_dim = state_dim + n_agents * act_dim  # вход = глобальное состояние + действия всех агентов (a_1, …, a_N)
        self.q1 = mlp(in_dim, hidden, 1, activation)  # первый критик Q_{i,1}(x, A) -> скаляр
        self.q2 = mlp(in_dim, hidden, 1, activation)  # второй критик Q_{i,2}(x, A) -> скаляр

    def forward(self, state: torch.Tensor, joint_action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # пара Q-оценок
        """(Q_{i,1}, Q_{i,2}) для батча глобальных состояний и совместных действий команды."""
        x = torch.cat([state, joint_action], dim=-1)  # конкатенация (x, a_1, …, a_N) по последнему измерению
        return self.q1(x), self.q2(x)  # обе оценки критика (батч, 1) каждая


# --------------------------------------------------------------------------- #
# Буфер воспроизведения команды: переходы (x, o, a, r, x', o', d)
# --------------------------------------------------------------------------- #

class JointReplayBuffer:  # кольцевой буфер переходов команды для централизованных критиков
    """Хранит глобальное состояние x, локальные наблюдения o, совместные действия a,
    награды команды r, следующие x', o' и флаг завершения эпизода d."""

    def __init__(self, capacity: int, n_agents: int, obs_dim: int, act_dim: int,  # ёмкость и размерности
                 device: torch.device) -> None:  # устройство тензоров батча
        self.capacity = capacity  # максимальное число переходов
        self.device = device  # устройство
        self.n_agents = n_agents  # число AUV
        self.obs_dim = obs_dim  # размерность локального наблюдения
        self.act_dim = act_dim  # размерность действия одного агента
        self.obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)  # локальные наблюдения o_i
        self.next_obs = np.zeros((capacity, n_agents, obs_dim), dtype=np.float32)  # следующие o'_i
        self.state = np.zeros((capacity, n_agents * obs_dim), dtype=np.float32)  # глобальное состояние x = concat(o_1..o_N)
        self.next_state = np.zeros((capacity, n_agents * obs_dim), dtype=np.float32)  # следующее x'
        self.actions = np.zeros((capacity, n_agents, act_dim), dtype=np.float32)  # совместные действия a_1..a_N
        self.rewards = np.zeros((capacity, n_agents, 1), dtype=np.float32)  # награды агентов r_i
        self.dones = np.zeros((capacity, 1), dtype=np.float32)  # флаг завершения эпизода команды d
        self.ptr = 0  # указатель записи (кольцевой)
        self.size = 0  # текущее число переходов

    def add(self, obs: np.ndarray, state: np.ndarray, actions: np.ndarray,  # запись шага команды
            rewards: np.ndarray, next_obs: np.ndarray, next_state: np.ndarray,  # следующий шаг
            done: bool) -> None:  # флаг завершения эпизода команды
        """Кладёт один шаг команды (N агентов) в кольцевой буфер."""
        i = self.ptr  # текущая позиция записи
        self.obs[i] = obs  # o_i (N, obs_dim)
        self.state[i] = state  # x (N·obs_dim,)
        self.actions[i] = actions  # a_1..a_N (N, act_dim)
        self.rewards[i, :, 0] = rewards  # r_i (N,)
        self.next_obs[i] = next_obs  # o'_i
        self.next_state[i] = next_state  # x'
        self.dones[i, 0] = float(done)  # d ∈ {0, 1}
        self.ptr = (self.ptr + 1) % self.capacity  # сдвигаем указатель кольца
        self.size = min(self.size + 1, self.capacity)  # учитываем заполненность

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:  # выборка мини-батча
        """Случайный мини-батч переходов команды на устройстве обучения."""
        idx = np.random.randint(0, self.size, size=batch_size)  # случайные индексы переходов
        return {"obs": torch.as_tensor(self.obs[idx], device=self.device),  # (B, N, obs_dim)
                "state": torch.as_tensor(self.state[idx], device=self.device),  # (B, N·obs_dim)
                "actions": torch.as_tensor(self.actions[idx], device=self.device),  # (B, N, act_dim)
                "rewards": torch.as_tensor(self.rewards[idx], device=self.device),  # (B, N, 1)
                "next_obs": torch.as_tensor(self.next_obs[idx], device=self.device),  # (B, N, obs_dim)
                "next_state": torch.as_tensor(self.next_state[idx], device=self.device),  # (B, N·obs_dim)
                "dones": torch.as_tensor(self.dones[idx], device=self.device)}  # (B, 1)

    def __len__(self) -> int:  # заполненность буфера
        """Возвращает число сохранённых переходов команды."""
        return self.size  # текущая заполненность


# --------------------------------------------------------------------------- #
# Агент MATD3: политики, двойные критики, target-копии, задержанные обновления
# --------------------------------------------------------------------------- #

class MATD3:  # обёртка сетей MATD3 для команды из N AUV
    """Детерминированные политики μ_i, двойные критики Q_{i,1}, Q_{i,2} и их target-копии."""

    def __init__(self, obs_dim: int, act_dim: int, n_agents: int, cfg: TD3Config,  # размерности задачи и параметры
                 action_space: Box, device: torch.device) -> None:  # границы действия и устройство
        self.device = device  # устройство обучения
        self.cfg = cfg  # гиперпараметры
        self.n_agents = n_agents  # число агентов
        self.state_dim = n_agents * obs_dim  # размерность глобального состояния x
        self.critic_updates = 0  # счётчик обновлений критика (для задержки политики, t mod d)
        n_nets = 1 if cfg.share_networks else n_agents  # число независимых сетей (1 при parameter sharing)
        self.actors = nn.ModuleList([DeterministicActor(obs_dim, act_dim, cfg.hidden, cfg.activation,  # текущие политики μ_i
                                                        action_space.low, action_space.high) for _ in range(n_nets)]).to(device)
        self.actors_target = nn.ModuleList([DeterministicActor(obs_dim, act_dim, cfg.hidden, cfg.activation,  # target-политики μ'_i
                                                               action_space.low, action_space.high) for _ in range(n_nets)]).to(device)
        self.critics = nn.ModuleList([TwinCentralizedCritic(self.state_dim, n_agents, act_dim,  # двойные критики Q_{i,1}, Q_{i,2}
                                                           cfg.hidden, cfg.activation) for _ in range(n_nets)]).to(device)
        self.critics_target = nn.ModuleList([TwinCentralizedCritic(self.state_dim, n_agents, act_dim,  # target-критики Q'_{i,1}, Q'_{i,2}
                                                                  cfg.hidden, cfg.activation) for _ in range(n_nets)]).to(device)
        for a_t, a in zip(self.actors_target, self.actors):  # инициализация target-политик
            hard_update(a_t, a)  # θ' ← θ
        for c_t, c in zip(self.critics_target, self.critics):  # инициализация target-критиков
            hard_update(c_t, c)  # φ' ← φ
        self.opt_actors = [torch.optim.Adam(a.parameters(), lr=cfg.lr_actor) for a in self.actors]  # оптимизаторы политик θ
        self.opt_critics = [torch.optim.Adam(c.parameters(), lr=cfg.lr_critic) for c in self.critics]  # оптимизаторы двойных критиков φ

    def _idx(self, agent: int) -> int:  # выбор сети для агента
        """Индекс сети: одна общая сеть (0) при share_networks=True или своя сеть на агента."""
        return 0 if self.cfg.share_networks else agent  # общая или индивидуальная сеть

    @torch.no_grad()  # исполнение без градиентов
    def act(self, obs: np.ndarray, noise_std: float = 0.0,  # действия команды с шумом исследования
            rng: Optional[np.random.Generator] = None) -> np.ndarray:  # генератор шума
        """Действия команды: a_i = μ_i(o_i) + ε_expl, ε_expl ~ N(0, σ²), обрезка к границам среды."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)  # (N, obs_dim)
        acts = torch.stack([self.actors[self._idx(i)](obs_t[i:i + 1]) for i in range(self.n_agents)], dim=0)  # по агенту: μ_i(o_i)
        actions = acts.squeeze(1).cpu().numpy()  # (N, act_dim) детерминированные действия в границах среды
        if noise_std > 0.0:  # шум исследования (Gaussian exploration N(0, 0.1))
            rng = rng or np.random  # генератор шума по умолчанию
            actions = actions + rng.normal(0.0, noise_std, size=actions.shape).astype(np.float32)  # a_i + N(0, σ²)
        low = self.actors[0].act_low.cpu().numpy()  # нижние границы действия
        high = self.actors[0].act_high.cpu().numpy()  # верхние границы действия
        return np.clip(actions, low, high).astype(np.float32)  # обрезаем к физическим границам среды

    def target_actions(self, next_obs: torch.Tensor, smoothed: bool = True) -> torch.Tensor:  # совместные действия target-политик
        """A' = (μ'_1(o'_1) + ε_1, …, μ'_N(o'_N) + ε_N): сглаживание target-политики шумом ε ~ clip(N(0, σ), −c, c)."""
        acts = [self.actors_target[self._idx(i)](next_obs[:, i]) for i in range(self.n_agents)]  # μ'_i(o'_i) для каждого агента
        out = torch.stack(acts, dim=1)  # (B, N, act_dim) искусственные joint-действия
        if smoothed:  # сглаживание target-политики (F4)
            noise = self.cfg.target_noise * torch.randn_like(out)  # ε ~ N(0, σ_target²), σ_target = 0.2
            noise = noise.clamp(-self.cfg.noise_clip, self.cfg.noise_clip)  # клиппирование ε к [−c, c], c = 0.5
            out = out + noise  # a'_i = μ'_i(o'_i) + ε
            low = self.actors_target[0].act_low.view(1, 1, -1)  # нижние границы действия (для обрезки после шума)
            high = self.actors_target[0].act_high.view(1, 1, -1)  # верхние границы действия
            out = torch.max(torch.min(out, high), low)  # обрезка действия к границам возможных действий [low, high]
        return out  # совместные сглаженные target-действия (B, N, act_dim)

    def joint_actions(self, obs: torch.Tensor, use_target: bool = False,  # действия всех агентов по наблюдениям
                      smoothed: bool = False) -> torch.Tensor:  # использовать ли сглаживание target-политики
        """(B, N, act_dim): действия всех агентов текущими или target-политиками (с шумом сглаживания)."""
        if use_target:  # нужны target-политики
            return self.target_actions(obs, smoothed=smoothed) if smoothed else self.target_actions(obs, smoothed=False)
        return torch.stack([self.actors[self._idx(i)](obs[:, i]) for i in range(self.n_agents)], dim=1)  # текущие μ_i(o_i)
    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:  # шаг обучения MATD3 (формулы F3..F9)
        """Шаг t обновления: обучаются все двойные критики; при t mod d == 0 — политики и target-сети."""
        obs, state, actions = batch["obs"], batch["state"], batch["actions"]  # o, x, A
        rewards, next_obs, next_state, dones = (batch["rewards"], batch["next_obs"],  # r_i, o'
                                                batch["next_state"], batch["dones"])  # x', d
        self.critic_updates += 1  # номер шага обновления t = число обновлений критика
        joint_now = actions.reshape(actions.shape[0], -1)  # A_t = (a_1, …, a_N) плоский вектор (B, N·act_dim)
        next_actions = self.target_actions(next_obs, smoothed=True)  # A' = μ'_i(o'_i) + ε со сглаживанием (F4)
        joint_next = next_actions.reshape(next_actions.shape[0], -1)  # A' плоский вектор (B, N·act_dim)
        critic_losses: List[float] = []  # потери критиков по агентам (логи)
        actor_losses: List[float] = []  # потери политик по агентам (логи)
        for i in range(self.n_agents):  # ФАЗА 1: обучение двойных критиков всех агентов (каждый шаг t)
            net = self._idx(i)  # индекс сети для агента i
            critic = self.critics[net]  # двойной критик Q_{i,1}, Q_{i,2}
            critic_tgt = self.critics_target[net]  # их target-копии Q'_{i,1}, Q'_{i,2}
            with torch.no_grad():  # цель обучения не дифференцируема
                q1_next, q2_next = critic_tgt(next_state, joint_next)  # Q'_{i,1}(x', A'), Q'_{i,2}(x', A')
                q_next_min = torch.min(q1_next, q2_next)  # min_{j=1,2} Q'_{i,j}(x', A') — clipped double-Q (F3)
                y = rewards[:, i] + self.cfg.gamma * (1.0 - dones) * q_next_min  # y_i = r_i + γ(1−d) min_j Q'_{i,j} (F3)
            q1_now, q2_now = critic(state, joint_now)  # текущие оценки Q_{i,1}(x, A), Q_{i,2}(x, A) (F5)
            critic_loss_1 = (q1_now - y).pow(2).mean()  # L(θ_1) = E[(Q_{i,1}(x,A) − y_i)²] (F6)
            critic_loss_2 = (q2_now - y).pow(2).mean()  # L(θ_2) = E[(Q_{i,2}(x,A) − y_i)²] (F6)
            critic_loss = critic_loss_1 + critic_loss_2  # сумма потерь двух критиков (обе сети обучаются вместе)
            self.opt_critics[net].zero_grad()  # обнуляем градиенты критиков
            critic_loss.backward()  # градиент по параметрам θ_1, θ_2 обоих критиков
            nn.utils.clip_grad_norm_(critic.parameters(), self.cfg.grad_clip)  # ограничение нормы градиента критиков
            self.opt_critics[net].step()  # шаг Adam по параметрам критиков
            critic_losses.append(float(critic_loss.item()))  # сохраняем потерю критика
        if self.critic_updates % self.cfg.policy_delay == 0:  # ФАЗА 2: при t mod d == 0 — задержанное обновление политик (F7)
            for i in range(self.n_agents):  # цикл по агентам (своя политика)
                net = self._idx(i)  # индекс сети для агента i
                actor = self.actors[net]  # текущая политика μ_i(·|θ_i)
                critic = self.critics[net]  # её первый критик Q_{i,1} (используется только он)
                own_action = actor(obs[:, i])  # a_i = μ_i(o_i) — своё действие по локальному наблюдению (F8)
                joint_mod = joint_now.clone()  # копия совместного действия батча
                start = i * own_action.shape[-1]  # смещение действий агента i в векторе A
                joint_mod[:, start:start + own_action.shape[-1]] = own_action  # подставляем a_i = μ_i(o_i) в слот агента i
                q1_policy, _ = critic(state, joint_mod)  # Q_{i,1}(x, a_1, …, μ_i(o_i), …, a_N) — только первый критик (F8)
                p_reg = actor.raw(obs[:, i]).pow(2).mean()  # L2-регуляризация выхода политики (как в MADDPG)
                actor_loss = -q1_policy.mean() + self.cfg.actor_reg * p_reg  # J(θ_i) = −E[Q_{i,1}] + c_reg·E[‖raw‖²]
                self.opt_actors[net].zero_grad()  # обнуляем градиенты политики
                actor_loss.backward()  # градиент по θ_i (через μ_i(o_i) в критике и регуляризацию)
                nn.utils.clip_grad_norm_(actor.parameters(), self.cfg.grad_clip)  # ограничение нормы градиента политики
                self.opt_actors[net].step()  # шаг Adam по θ_i
                actor_losses.append(float(actor_loss.item()))  # сохраняем потерю политики
            for a_t, a in zip(self.actors_target, self.actors):  # мягкое обновление target-политик (F9; только при t mod d == 0)
                soft_update(a_t, a, self.cfg.tau)  # θ' ← τθ + (1−τ)θ'
            for c_t, c in zip(self.critics_target, self.critics):  # мягкое обновление target-критиков (F9; только при t mod d == 0)
                soft_update(c_t, c, self.cfg.tau)  # φ' ← τφ + (1−τ)φ'
        actor_mean = float(np.mean(actor_losses)) if actor_losses else 0.0  # средняя потеря политик на шаге (0, если шаг задержан)
        return {"critic_loss": float(np.mean(critic_losses)), "actor_loss": actor_mean}  # метрики шага обновления


# --------------------------------------------------------------------------- #
# Цикл обучения MATD3 на команде AUV
# --------------------------------------------------------------------------- #

def train_td3(env: EnvAdapter, cfg: TD3Config, device: torch.device,  # среда, параметры, устройство
              seed: int = 0, episodes: int = 100, out_dir: str = "runs") -> Dict[str, object]:  # сид, бюджет, каталог логов
    """Собирает опыт команды в общий буфер; обучает двойные критики и (раз в d) политики (CTDE)."""
    set_seed(seed)  # фиксируем сиды
    rng = np.random.default_rng(seed)  # генератор шума исследования
    n_agents = env.n_agents  # число AUV
    obs0 = env.reset()  # пробный сброс для размерностей
    obs_dim = obs0.shape[1]  # размерность локального наблюдения
    act_dim = env.action_space.shape[0]  # размерность действия одного агента
    controller = MATD3(obs_dim, act_dim, n_agents, cfg, env.action_space, device)  # сети MATD3 (политики + двойные критики)
    buffer = JointReplayBuffer(cfg.buffer_size, n_agents, obs_dim, act_dim, device)  # общий буфер переходов команды
    returns_history: List[float] = []  # история средней награды агента по эпизодам
    loss_rows: List[Dict[str, float]] = []  # история потерь обучения
    total_steps = 0  # счётчик шагов среды (для периодичности обновлений)
    horizon = env.max_steps if hasattr(env, "max_steps") else 10_000  # горизонт эпизода среды (max-episode-len)
    warmup = cfg.warmup_steps if cfg.warmup_steps is not None else cfg.batch_size * horizon  # порог заполненности буфера
    for episode in range(episodes):  # цикл по эпизодам
        obs = env.reset()  # наблюдения команды в начале эпизода
        episode_return = np.zeros(n_agents, dtype=np.float32)  # накопленная награда каждого агента
        for step in range(horizon):  # шаги эпизода
            actions = controller.act(obs, noise_std=cfg.exploration_noise, rng=rng)  # действия команды: a_i = μ_i(o_i) + N(0, 0.1²)
            next_obs, rewards, dones, _ = env.step(actions)  # шаг среды Webots/MATLAB/Mock
            done_all = bool(np.all(dones))  # эпизод завершён для всей команды
            buffer.add(obs, obs.reshape(-1), actions, rewards, next_obs,  # сохраняем переход команды в общий буфер
                       next_obs.reshape(-1), done_all)  # следующее состояние и флаг завершения
            episode_return += rewards  # накапливаем награду
            obs = next_obs  # следующее наблюдение становится текущим
            total_steps += 1  # счётчик шагов среды
            if len(buffer) >= warmup and total_steps % cfg.update_every == 0:  # буфер заполнен и прошло 100 шагов среды (статья/код)
                loss_rows.append(controller.update(buffer.sample(cfg.batch_size)))  # шаг обучения (F3..F9); политика и target — при t mod d == 0
            if done_all:  # эпизод завершён
                break  # выходим из шагов эпизода
        returns_history.append(float(np.mean(episode_return)))  # средняя награда агента за эпизод
    last = loss_rows[-1] if loss_rows else {"critic_loss": 0.0, "actor_loss": 0.0}  # последние потери
    metrics = {"episode_return_mean": float(np.mean(returns_history)) if returns_history else 0.0,  # средняя награда
               "episode_return_last10": float(np.mean(returns_history[-10:])) if returns_history else 0.0,  # последние 10 эпизодов
               "critic_loss_last": last["critic_loss"], "actor_loss_last": last["actor_loss"],  # последние потери
               "episodes": episodes, "buffer_size": cfg.buffer_size, "n_updates": len(loss_rows)}  # метаданные обучения
    metrics["summary_path"] = save_run_summary(out_dir, "TD3", seed, metrics, cfg.__dict__)  # сохраняем сводку запуска
    return {"metrics": metrics, "controller": controller}  # возвращаем метрики и обученные сети


def build_argparser() -> argparse.ArgumentParser:  # парсер аргументов MATD3
    """Общие аргументы среды + гиперпараметры MATD3."""
    argparser = argparse.ArgumentParser(description="MATD3 для команды AUV (один файл — один метод)")  # парсер
    add_common_args(argparser)  # аргументы среды/сида/выходов
    add_method_args(argparser, gamma=0.95, tau=0.01, batch_size=1000, buffer_size=1_000_000, hidden=(64, 64))  # дефолты MATD3 (64×64 ReLU)
    argparser.add_argument("--lr-actor", type=float, default=1e-2, help="Скорость обучения политик")  # lr политик
    argparser.add_argument("--lr-critic", type=float, default=1e-2, help="Скорость обучения критиков")  # lr критиков
    argparser.add_argument("--exploration-noise", type=float, default=0.1, help="σ шума исследования N(0, σ²)")  # σ шума исследования
    argparser.add_argument("--target-noise", type=float, default=0.2, help="σ шума сглаживания target-политики")  # σ target-шума
    argparser.add_argument("--noise-clip", type=float, default=0.5, help="Граница клиппирования шума сглаживания")  # c клип
    argparser.add_argument("--policy-delay", type=int, default=2, help="Задержка обновлений политики d (t mod d == 0)")  # d
    argparser.add_argument("--update-every", type=int, default=100, help="Период обновления в шагах среды")  # период обновления
    argparser.add_argument("--warmup-steps", type=int, default=None, help="Порог заполненности буфера (по умолчанию batch_size×горизонт)")  # порог буфера
    argparser.add_argument("--grad-clip", type=float, default=0.5, help="Норма градиента (grad_norm_clipping)")  # клип градиента
    argparser.add_argument("--actor-reg", type=float, default=1e-3, help="L2-регуляризация выхода политики")  # регуляризация
    argparser.add_argument("--no-share-networks", action="store_true", help="Отдельные сети на агента (без parameter sharing)")  # флаг
    return argparser  # парсер с аргументами MATD3


def parse_td3_config(args: argparse.Namespace) -> TD3Config:  # argparse -> TD3Config
    """Собирает TD3Config из аргументов командной строки."""
    return TD3Config(gamma=args.gamma, tau=args.tau, lr_actor=args.lr_actor, lr_critic=args.lr_critic,  # дисконт, τ, lr
                     batch_size=args.batch_size, buffer_size=args.buffer_size,  # батч и буфер
                     hidden=tuple(args.hidden), exploration_noise=args.exploration_noise,  # архитектура и шум исследования
                     target_noise=args.target_noise, noise_clip=args.noise_clip,  # сглаживание target-политики
                     policy_delay=args.policy_delay, update_every=args.update_every,  # задержка политики и период обновления
                     warmup_steps=args.warmup_steps, grad_clip=args.grad_clip, actor_reg=args.actor_reg,  # порог буфера, клип градиента, регуляризация
                     share_networks=not args.no_share_networks)  # общие/отдельные сети


def main(argv: Optional[List[str]] = None) -> None:  # точка входа CLI MATD3
    """Запуск обучения MATD3 из командной строки: python -m auv_marl.td3 --env mock."""
    args = build_argparser().parse_args(argv)  # разбор аргументов
    config = load_config(args.config)  # JSON-конфиг среды (пустой для Mock)
    device = resolve_device(args.device)  # устройство обучения
    env = make_env(args, config)  # адаптер среды (Mock/Webots/MATLAB)
    try:  # обучение с обязательным закрытием среды
        cfg = parse_td3_config(args)  # гиперпараметры MATD3
        result = train_td3(env, cfg, device, seed=args.seed, episodes=args.episodes, out_dir=args.out_dir)  # запуск обучения
        print(result["metrics"])  # печатаем метрики
        if args.checkpoint:  # если запрошен чекпоинт
            save_checkpoint(args.checkpoint, {"actors": [a.state_dict() for a in result["controller"].actors],  # веса политик
                                              "critics": [c.state_dict() for c in result["controller"].critics]})  # веса двойных критиков
    finally:  # всегда закрываем среду
        env.close()  # освобождаем Webots/MATLAB


if __name__ == "__main__":  # запуск модуля как скрипта
    main()  # вызываем точку входа


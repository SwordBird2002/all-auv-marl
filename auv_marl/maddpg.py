# -*- coding: utf-8 -*-
# =============================================================================
# auv_marl/maddpg.py — MADDPG (Multi-Agent DDPG) для команды AUV.
# Один файл — один метод. Формулы: docs/formulas_maddpg.md (метки V1..V5, F1..F9).
# Нумерация строк в таблице соответствия docs/formulas_maddpg.md — по этому файлу.
#
# Постановка MARL (CTDE, Lowe et al., 2017):
#   * каждый агент i имеет детерминированную политику μ_i(o_i | θ_i) по локальному
#     наблюдению (децентрализованное исполнение);
#   * каждый агент имеет централизованный критик Q_i(x, a_1, ..., a_N | φ_i),
#     видящий глобальное состояние x и действия ВСЕХ агентов (только обучение);
#   * target-сети политик и критиков обновляются экспоненциально (мягко, τ);
#   * общий буфер воспроизведения хранит переходы команды (x, o, a, r, x', o', d).
# Источник: Lowe R., Wu Y., Tamar A., Harb J., Abbeel P., Mordatch I.
# «Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments» (NeurIPS 2017).
# Реализация для однородных AUV: сети общие для всех агентов (parameter sharing),
# отдельные по агентам сети — через флаг share_networks=False.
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
# Гиперпараметры MADDPG (значения по умолчанию — из статьи Lowe et al., 2017 и openai/maddpg)
# --------------------------------------------------------------------------- #

@dataclass  # контейнер настроек метода
class MADDPGConfig:  # гиперпараметры MADDPG
    """Параметры MADDPG: дисконт γ=0.95, lr=0.01 (Adam), τ=0.01, батч 1024, сети 64×64 (ReLU)."""

    gamma: float = 0.95  # коэффициент дисконтирования γ
    tau: float = 0.01  # коэффициент мягкого обновления target-сетей τ
    lr_actor: float = 1e-2  # скорость обучения политик (Adam)
    lr_critic: float = 1e-2  # скорость обучения критиков (Adam)
    batch_size: int = 1024  # размер мини-батча
    buffer_size: int = 1_000_000  # ёмкость буфера воспроизведения (10^6)
    hidden: Tuple[int, ...] = (64, 64)  # ширины скрытых слоёв (num_units = 64)
    activation: str = "relu"  # активация скрытых слоёв (ReLU в openai/maddpg)
    exploration_noise: float = 0.1  # σ гауссова шума исследования (в статье — процесс N_t; числовое значение не задано, 0.1 — конвенция репозитория)
    updates_per_step: int = 1  # число градиентных шагов на одно обновление (в статье/коде 1)
    update_every: int = 100  # период обновления в шагах среды (статья: «after every 100 samples»; openai/maddpg: t % 100 == 0)
    warmup_steps: Optional[int] = None  # порог заполненности буфера (None → batch_size · горизонт эпизода, как max_replay_buffer_len в openai/maddpg)
    random_steps: int = 0  # дополнительный чистый warmup (0 по умолчанию; в первоисточниках отдельного флага нет)
    grad_clip: float = 0.5  # ограничение нормы градиента (grad_norm_clipping=0.5 в openai/maddpg)
    actor_reg: float = 1e-3  # L2-регуляризация выхода политики (p_reg * 1e-3 в openai/maddpg)
    share_networks: bool = True  # общие сети для однородных AUV (или отдельные сети на агента)


# --------------------------------------------------------------------------- #
# Детерминированная политика и централизованный критик
# --------------------------------------------------------------------------- #

class DeterministicActor(nn.Module):  # детерминированная политика μ_i(o_i | θ_i)
    """MLP: локальное наблюдение o_i -> действие a_i = tanh(...) в границах среды [low, high]."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: Tuple[int, ...],  # размерности и ширина слоёв
                 activation: str, low: np.ndarray, high: np.ndarray) -> None:  # активация и границы действия
        super().__init__()  # инициализация nn.Module
        self.body = mlp(obs_dim, hidden, act_dim, activation)  # тело политики: o_i -> сырое действие (без активации выхода)
        self.register_buffer("act_low", torch.as_tensor(low, dtype=torch.float32))  # нижние границы действия среды
        self.register_buffer("act_high", torch.as_tensor(high, dtype=torch.float32))  # верхние границы действия среды

    def raw(self, obs: torch.Tensor) -> torch.Tensor:  # сырой выход политики до tanh
        """body(o_i) — используется для L2-регуляризации выхода политики (p_reg в openai/maddpg)."""
        return self.body(obs)  # линейный выход MLP

    def forward(self, obs: torch.Tensor) -> torch.Tensor:  # прямой проход политики
        """a_i = low + (high − low) ⊙ (tanh(body(o_i)) + 1)/2 — детерминированное действие в границах среды."""
        raw = torch.tanh(self.body(obs))  # tanh(body) ∈ (−1, 1)
        return self.act_low + (raw + 1.0) * 0.5 * (self.act_high - self.act_low)  # линейное масштабирование в [low, high]
        # (конец класса DeterministicActor)


class CentralizedCritic(nn.Module):  # централизованный критик Q_i(x, a_1, ..., a_N | φ_i)
    """MLP: (глобальное состояние x, действия всех AUV) -> скалярная Q-оценка для агента i."""

    def __init__(self, state_dim: int, n_agents: int, act_dim: int,  # размерности входа
                 hidden: Tuple[int, ...], activation: str) -> None:  # ширины слоёв и активация
        super().__init__()  # инициализация nn.Module
        in_dim = state_dim + n_agents * act_dim  # вход = глобальное состояние + действия всех агентов (a_1, …, a_N)
        self.q = mlp(in_dim, hidden, 1, activation)  # Q_i(x, a_1, …, a_N) -> скаляр

    def forward(self, state: torch.Tensor, joint_action: torch.Tensor) -> torch.Tensor:  # оценка Q_i
        """Q_i(x, A) для батча глобальных состояний и совместных действий команды."""
        x = torch.cat([state, joint_action], dim=-1)  # конкатенация (x, a_1, …, a_N) по последнему измерению
        return self.q(x)  # скалярная оценка Q_i (батч, 1)

# --------------------------------------------------------------------------- #
# Буфер воспроизведения команды: переходы (x, o, a, r, x', o', d)
# --------------------------------------------------------------------------- #

class JointReplayBuffer:  # кольцевой буфер переходов команды для централизованных критиков
    """Хранит глобальное состояние x, локальные наблюдения o, совместные действия a,
    общие награды команды r, следующие x', o' и флаги завершения d."""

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
# Агент MADDPG: сети, target-копии, оптимизаторы, шаги обучения
# --------------------------------------------------------------------------- #

class MADDPG:  # обёртка сетей MADDPG для команды из N AUV
    """Детерминированные политики μ_i и централизованные критики Q_i с target-копиями."""

    def __init__(self, obs_dim: int, act_dim: int, n_agents: int, cfg: MADDPGConfig,  # размерности задачи и параметры
                 action_space: Box, device: torch.device) -> None:  # границы действия и устройство
        self.device = device  # устройство обучения
        self.cfg = cfg  # гиперпараметры
        self.n_agents = n_agents  # число агентов
        self.state_dim = n_agents * obs_dim  # размерность глобального состояния x
        n_nets = 1 if cfg.share_networks else n_agents  # число независимых сетей (1 при parameter sharing)
        self.actors = nn.ModuleList([DeterministicActor(obs_dim, act_dim, cfg.hidden, cfg.activation,  # текущие политики θ_i
                                                        action_space.low, action_space.high) for _ in range(n_nets)]).to(device)  # копии для однородных агентов
        self.actors_target = nn.ModuleList([DeterministicActor(obs_dim, act_dim, cfg.hidden, cfg.activation,  # target-политики θ̄_i
                                                               action_space.low, action_space.high) for _ in range(n_nets)]).to(device)  # target-копии
        self.critics = nn.ModuleList([CentralizedCritic(self.state_dim, n_agents, act_dim,  # текущие критики Q_i(·|φ_i)
                                                        cfg.hidden, cfg.activation) for _ in range(n_nets)]).to(device)  # свои централизованные критики
        self.critics_target = nn.ModuleList([CentralizedCritic(self.state_dim, n_agents, act_dim,  # target-критики Q̄_i(·|φ̄_i)
                                                               cfg.hidden, cfg.activation) for _ in range(n_nets)]).to(device)  # target-копии критиков
        for a_t, a in zip(self.actors_target, self.actors):  # инициализация target-политик
            hard_update(a_t, a)  # θ̄_i ← θ_i
        for c_t, c in zip(self.critics_target, self.critics):  # инициализация target-критиков
            hard_update(c_t, c)  # φ̄_i ← φ_i
        self.opt_actors = [torch.optim.Adam(a.parameters(), lr=cfg.lr_actor) for a in self.actors]  # оптимизаторы политик θ_i
        self.opt_critics = [torch.optim.Adam(c.parameters(), lr=cfg.lr_critic) for c in self.critics]  # оптимизаторы критиков φ_i

    def _idx(self, agent: int) -> int:  # выбор сети для агента
        """Индекс сети: одна общая сеть (0) при share_networks=True или своя сеть на агента."""
        return 0 if self.cfg.share_networks else agent  # общая или индивидуальная сеть

    @torch.no_grad()  # исполнение без градиентов
    def act(self, obs: np.ndarray, noise_std: float = 0.0,  # действия команды с шумом исследования
            rng: Optional[np.random.Generator] = None) -> np.ndarray:  # генератор шума
        """Действия команды: a_i = μ_i(o_i) + N(0, noise_std²), обрезанные к границам среды."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)  # (N, obs_dim)
        acts = torch.stack([self.actors[self._idx(i)](obs_t[i:i + 1]) for i in range(self.n_agents)], dim=0)  # по агенту: μ_i(o_i)
        actions = acts.squeeze(1).cpu().numpy()  # (N, act_dim) детерминированные действия в границах среды
        if noise_std > 0.0:  # шум исследования (Gaussian exploration)
            rng = rng or np.random  # генератор по умолчанию — глобальный numpy
            actions = actions + rng.normal(0.0, noise_std, size=actions.shape).astype(np.float32)  # a_i + N(0, σ²)
        low = self.actors[0].act_low.cpu().numpy()  # нижние границы действия
        high = self.actors[0].act_high.cpu().numpy()  # верхние границы действия
        return np.clip(actions, low, high).astype(np.float32)  # обрезаем к границам среды

    def joint_actions(self, obs: torch.Tensor, use_target: bool = False,  # действия всех агентов для критика
                      noise_std: float = 0.0) -> torch.Tensor:  # шум (для target-политик, в MADDPG 0)
        """(B, N, act_dim): действия всех агентов по их наблюдениям (текущие или target-политики)."""
        actors = self.actors_target if use_target else self.actors  # текущие θ или target θ̄
        acts = [actors[self._idx(i)](obs[:, i]) for i in range(self.n_agents)]  # μ_i(o_i) для каждого агента (B, act_dim)
        out = torch.stack(acts, dim=1)  # (B, N, act_dim)
        if noise_std > 0.0:  # шум в действиях target-политики (в MADDPG нет)
            out = out + noise_std * torch.randn_like(out)  # Гауссов шум
        return out  # совместные действия команды

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:  # шаги обучения критиков и политик (формулы F1..F7)
        """Для каждого агента: TD-обучение критика Q_i(x, A) и градиент политики по Q_i(x, a_1..a_{i−1}, μ_i(o_i), ..)."""
        obs, state, actions = batch["obs"], batch["state"], batch["actions"]  # o, x, A
        rewards, next_obs, next_state, dones = (batch["rewards"], batch["next_obs"],  # r_i, o'
                                                batch["next_state"], batch["dones"])  # x', d
        joint_now = actions.reshape(actions.shape[0], -1)  # A_t = (a_1, …, a_N) плоский вектор (B, N·act_dim)
        next_actions = self.joint_actions(next_obs, use_target=True)  # Â' = μ̄(o'_i) для всех агентов
        joint_next = next_actions.reshape(next_actions.shape[0], -1)  # A' плоский вектор (B, N·act_dim)
        critic_losses: List[float] = []  # потери критиков по агентам (логи)
        actor_losses: List[float] = []  # потери политик по агентам (логи)
        for i in range(self.n_agents):  # цикл по агентам (своя политика и свой критик)
            net = self._idx(i)  # индекс сети для агента i
            critic = self.critics[net]  # текущий централизованный критик Q_i
            critic_tgt = self.critics_target[net]  # target-критик Q̄_i
            with torch.no_grad():  # цель обучения не дифференцируема
                q_next = critic_tgt(next_state, joint_next)  # Q̄_i(x', μ̄_1(o'_1), …, μ̄_N(o'_N))
                y = rewards[:, i] + self.cfg.gamma * (1.0 - dones) * q_next  # y_i = r_i + γ(1−d) Q̄_i(x', A') (F3)
            q_now = critic(state, joint_now)  # текущая оценка Q_i(x, A) (F4)
            critic_loss = (q_now - y).pow(2).mean()  # J(Q_i) = E[(Q_i(x,A) − y_i)²] (F5)
            self.opt_critics[net].zero_grad()  # обнуляем градиенты критика
            critic_loss.backward()  # градиент по φ_i
            nn.utils.clip_grad_norm_(critic.parameters(), self.cfg.grad_clip)  # ограничение нормы градиента критиков (grad_norm_clipping=0.5)
            self.opt_critics[net].step()  # шаг Adam по φ_i
            critic_losses.append(float(critic_loss.item()))  # сохраняем потерю критика
            actor = self.actors[net]  # текущая политика μ_i(·|θ_i)
            own_action = actor(obs[:, i])  # a_i = μ_i(o_i) — своё действие по локальному наблюдению (F6)
            joint_mod = joint_now.clone()  # копия совместного действия батча
            start = i * own_action.shape[-1]  # смещение действий агента i в векторе A (i·act_dim)
            joint_mod[:, start:start + own_action.shape[-1]] = own_action  # подставляем a_i = μ_i(o_i) в слот агента i
            q_policy = critic(state, joint_mod)  # Q_i(x, a_1, …, μ_i(o_i), …, a_N) (F6)
            p_reg = actor.raw(obs[:, i]).pow(2).mean()  # L2-регуляризация выхода политики (p_reg в openai/maddpg)
            actor_loss = -q_policy.mean() + self.cfg.actor_reg * p_reg  # J(μ_i) = −E[Q_i(x, …, μ_i(o_i), …)] + c·E[‖μ_i^raw‖²]
            self.opt_actors[net].zero_grad()  # обнуляем градиенты политики
            actor_loss.backward()  # градиент по θ_i (через μ_i(o_i) в критике и регуляризацию выхода)
            nn.utils.clip_grad_norm_(actor.parameters(), self.cfg.grad_clip)  # ограничение нормы градиента политики
            self.opt_actors[net].step()  # шаг Adam по θ_i
            actor_losses.append(float(actor_loss.item()))  # сохраняем потерю политики
        for a_t, a in zip(self.actors_target, self.actors):  # мягкое обновление target-политик (F7)
            soft_update(a_t, a, self.cfg.tau)  # θ̄_i ← τθ_i + (1−τ)θ̄_i
        for c_t, c in zip(self.critics_target, self.critics):  # мягкое обновление target-критиков (F7)
            soft_update(c_t, c, self.cfg.tau)  # φ̄_i ← τφ_i + (1−τ)φ̄_i
        return {"critic_loss": float(np.mean(critic_losses)), "actor_loss": float(np.mean(actor_losses))}  # средние потери по агентам


# --------------------------------------------------------------------------- #
# Цикл обучения MADDPG на команде AUV
# --------------------------------------------------------------------------- #

def train_maddpg(env: EnvAdapter, cfg: MADDPGConfig, device: torch.device,  # среда, параметры, устройство
                 seed: int = 0, episodes: int = 100, out_dir: str = "runs") -> Dict[str, object]:  # сид, бюджет, каталог логов
    """Собирает опыт команды в общий буфер и обучает политики с централизованными критиками (CTDE)."""
    set_seed(seed)  # фиксируем сиды
    rng = np.random.default_rng(seed)  # генератор шума исследования
    n_agents = env.n_agents  # число AUV
    obs0 = env.reset()  # пробный сброс для размерностей
    obs_dim = obs0.shape[1]  # размерность локального наблюдения
    act_dim = env.action_space.shape[0]  # размерность действия одного агента
    controller = MADDPG(obs_dim, act_dim, n_agents, cfg, env.action_space, device)  # сети MADDPG (акторы + критики)
    buffer = JointReplayBuffer(cfg.buffer_size, n_agents, obs_dim, act_dim, device)  # общий буфер переходов команды
    returns_history: List[float] = []  # история средней награды агента по эпизодам
    loss_rows: List[Dict[str, float]] = []  # история потерь обучения
    total_steps = 0  # счётчик шагов среды (для warmup и периодичности обновлений)
    horizon = env.max_steps if hasattr(env, "max_steps") else 10_000  # горизонт эпизода среды (max-episode-len)
    warmup = cfg.warmup_steps if cfg.warmup_steps is not None else cfg.batch_size * horizon  # max_replay_buffer_len = batch_size · max_episode_len (openai/maddpg)
    for episode in range(episodes):  # цикл по эпизодам
        obs = env.reset()  # наблюдения команды в начале эпизода
        episode_return = np.zeros(n_agents, dtype=np.float32)  # накопленная награда каждого агента
        for step in range(horizon):  # шаги эпизода
            noise = 0.0 if total_steps < cfg.random_steps else cfg.exploration_noise  # шум исследования (случайный warmup)
            actions = controller.act(obs, noise_std=noise, rng=rng)  # действия команды: a_i = μ_i(o_i) + N(0, σ²) (Algorithm 1, строка выбора действия)
            next_obs, rewards, dones, _ = env.step(actions)  # шаг среды Webots/MATLAB/Mock
            done_all = bool(np.all(dones))  # эпизод завершён для всей команды
            buffer.add(obs, obs.reshape(-1), actions, rewards, next_obs,  # сохраняем переход команды в общий буфер
                       next_obs.reshape(-1), done_all)  # следующее состояние и флаг завершения
            episode_return += rewards  # накапливаем награду
            obs = next_obs  # следующее наблюдение становится текущим
            total_steps += 1  # счётчик шагов среды
            if len(buffer) >= warmup and total_steps % cfg.update_every == 0:  # буфер заполнен и прошло 100 шагов среды (статья/код)
                for _ in range(cfg.updates_per_step):  # число градиентных шагов на одно обновление (1 в статье)
                    loss_rows.append(controller.update(buffer.sample(cfg.batch_size)))  # обучение критиков и политик (F1..F8)
            if done_all:  # эпизод завершён
                break  # выходим из шагов эпизода
        returns_history.append(float(np.mean(episode_return)))  # средняя награда агента за эпизод
    last = loss_rows[-1] if loss_rows else {"critic_loss": 0.0, "actor_loss": 0.0}  # последние потери
    metrics = {"episode_return_mean": float(np.mean(returns_history)) if returns_history else 0.0,  # средняя награда
               "episode_return_last10": float(np.mean(returns_history[-10:])) if returns_history else 0.0,  # последние 10 эпизодов
               "critic_loss_last": last["critic_loss"], "actor_loss_last": last["actor_loss"],  # последние потери
               "episodes": episodes, "buffer_size": cfg.buffer_size, "n_updates": len(loss_rows)}  # метаданные обучения
    metrics["summary_path"] = save_run_summary(out_dir, "MADDPG", seed, metrics, cfg.__dict__)  # сохраняем сводку запуска
    return {"metrics": metrics, "controller": controller}  # возвращаем метрики и обученные сети


def build_argparser() -> argparse.ArgumentParser:  # парсер аргументов MADDPG
    """Общие аргументы среды + гиперпараметры MADDPG."""
    argparser = argparse.ArgumentParser(description="MADDPG для команды AUV (один файл — один метод)")  # парсер
    add_common_args(argparser)  # аргументы среды/сида/выходов
    add_method_args(argparser, gamma=0.95, tau=0.01, batch_size=1024, buffer_size=1_000_000, hidden=(64, 64))  # дефолты статьи (64×64 ReLU)
    argparser.add_argument("--lr-actor", type=float, default=1e-2, help="Скорость обучения политик")  # lr политик
    argparser.add_argument("--lr-critic", type=float, default=1e-2, help="Скорость обучения критиков")  # lr критиков
    argparser.add_argument("--exploration-noise", type=float, default=0.1, help="σ шума исследования политики")  # σ шума
    argparser.add_argument("--updates-per-step", type=int, default=1, help="Градиентных обновлений на одно обновление")  # число обновлений
    argparser.add_argument("--update-every", type=int, default=100, help="Период обновления в шагах среды")  # период обновления
    argparser.add_argument("--warmup-steps", type=int, default=None, help="Порог заполненности буфера (по умолчанию batch_size×горизонт)")  # порог буфера
    argparser.add_argument("--random-steps", type=int, default=0, help="Шагов чистого случайного исследования")  # warmup
    argparser.add_argument("--grad-clip", type=float, default=0.5, help="Норма градиента (grad_norm_clipping)")  # клип градиента
    argparser.add_argument("--actor-reg", type=float, default=1e-3, help="L2-регуляризация выхода политики")  # регуляризация
    argparser.add_argument("--no-share-networks", action="store_true", help="Отдельные сети на агента (без parameter sharing)")  # флаг
    return argparser  # парсер с аргументами MADDPG


def parse_maddpg_config(args: argparse.Namespace) -> MADDPGConfig:  # argparse -> MADDPGConfig
    """Собирает MADDPGConfig из аргументов командной строки."""
    return MADDPGConfig(gamma=args.gamma, tau=args.tau, lr_actor=args.lr_actor, lr_critic=args.lr_critic,  # дисконт, τ, lr
                        batch_size=args.batch_size, buffer_size=args.buffer_size,  # батч и буфер
                        hidden=tuple(args.hidden), exploration_noise=args.exploration_noise,  # архитектура и шум
                        updates_per_step=args.updates_per_step, random_steps=args.random_steps,  # обновления и warmup
                        update_every=args.update_every, warmup_steps=args.warmup_steps,  # период обновления и порог буфера
                        grad_clip=args.grad_clip, actor_reg=args.actor_reg,  # клип градиента и регуляризация
                        share_networks=not args.no_share_networks)  # общие/отдельные сети


def main(argv: Optional[List[str]] = None) -> None:  # точка входа CLI MADDPG
    """Запуск обучения MADDPG из командной строки: python -m auv_marl.maddpg --env mock."""
    args = build_argparser().parse_args(argv)  # разбор аргументов
    config = load_config(args.config)  # JSON-конфиг среды (пустой для Mock)
    device = resolve_device(args.device)  # устройство обучения
    env = make_env(args, config)  # адаптер среды (Mock/Webots/MATLAB)
    try:  # обучение с обязательным закрытием среды
        cfg = parse_maddpg_config(args)  # гиперпараметры MADDPG
        result = train_maddpg(env, cfg, device, seed=args.seed, episodes=args.episodes, out_dir=args.out_dir)  # запуск обучения
        print(result["metrics"])  # печатаем метрики
        if args.checkpoint:  # если запрошен чекпоинт
            save_checkpoint(args.checkpoint, {"actors": [a.state_dict() for a in result["controller"].actors],  # веса политик
                                              "critics": [c.state_dict() for c in result["controller"].critics]})  # веса критиков
    finally:  # всегда закрываем среду
        env.close()  # освобождаем Webots/MATLAB


if __name__ == "__main__":  # запуск модуля как скрипта
    main()  # вызываем точку входа


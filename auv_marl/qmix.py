# -*- coding: utf-8 -*-
# =============================================================================
# auv_marl/qmix.py — QMIX (Value-Decomposition) для кооперативной команды AUV.
# Один файл — один метод. Формулы: docs/formulas_qmix.md (метки V1..V6, F1..F10).
# Нумерация строк в таблице соответствия docs/formulas_qmix.md — по этому файлу.
#
# Постановка (Dec-POMDP с общей наградой команды, Rashid et al., 2018):
#   * каждый агент i имеет сеть Q_i(o_i, u_i | θ) — оценку индивидуальной ценности
#     действия u_i по своей истории наблюдений (GRU-агент, локальная политика);
#   * микшер Q_tot = f(Q_1, ..., Q_N; s | φ) объединяет индивидуальные Q_i в общую
#     ценность команды по глобальному состоянию s; веса микшера неотрицательны
#     (гиперсети с |·|), поэтому ∂Q_tot/∂Q_i ≥ 0 (монотония);
#   * обучение — централизованное (одна общая цель Q_tot), исполнение —
#     децентрализованное (агент i выбирает argmax_{u_i} Q_i(o_i, ·));
#   * эпизодный буфер воспроизведения, double-Q цель, обновление target-сетей
#     каждые target_update_interval эпизодов, optimizer RMSprop.
# Источник: Rashid T. et al. «QMIX: Monotonic Value Function Factorisation for
# Deep Multi-Agent Reinforcement Learning» (ICML 2018, arXiv:1803.11485);
# официальная реализация oxwhirl/pymarl.
#
# Адаптация для AUV: среды Mock/Webots/MATLAB имеют непрерывное действие, поэтому
# QMIX обучается в дискретном адаптере DiscreteActionEnv (core.py): действие —
# индекс дискретной команды из сетки make_action_grid(low, high, levels).
# =============================================================================

from __future__ import annotations  # отложенные аннотации типов

import argparse  # разбор аргументов командной строки
import copy  # глубокое копирование target-сетей микшера
from dataclasses import dataclass  # контейнер гиперпараметров
from typing import Dict, List, Optional, Tuple  # типы

import numpy as np  # массивы для среды и эпизодного буфера
import torch  # нейросети и автодифференцирование
import torch.nn as nn  # модули сетей
import torch.nn.functional as F  # функции активации ELU/ReLU

from .core import (DiscreteActionEnv, EnvAdapter, add_common_args,  # дискретный адаптер QMIX и общие аргументы CLI
                   add_method_args, load_config, make_env, resolve_device,  # ядро: конфиг, фабрика среды, устройство
                   save_checkpoint, save_run_summary, set_seed)  # чекпоинты, сводки, сиды


# --------------------------------------------------------------------------- #
# Гиперпараметры QMIX (значения по умолчанию — статья Rashid et al., 2018 и pymarl)
# --------------------------------------------------------------------------- #

@dataclass  # контейнер настроек метода
class QMIXConfig:  # гиперпараметры QMIX
    """Параметры QMIX: γ=0.99, lr=5e-4 (RMSprop α=0.99, eps=1e-5), batch 32 эпизода,
    buffer 5000 эпизодов, GRU 64, mixing_embed_dim=32, hypernet 2×64, ε 1.0→0.05 за 50000 шагов."""

    gamma: float = 0.99  # дисконт γ (default.yaml pymarl)
    lr: float = 5e-4  # скорость обучения RMSprop (lr=0.0005 в pymarl)
    optim_alpha: float = 0.99  # α RMSprop (optim_alpha=0.99)
    optim_eps: float = 1e-5  # eps RMSprop (optim_eps=1e-5)
    grad_norm_clip: float = 10.0  # клип нормы градиента (grad_norm_clip=10 в pymarl)
    batch_size: int = 32  # число эпизодов в батче обучения (batch_size: 32 в pymarl)
    buffer_size: int = 5000  # ёмкость буфера в эпизодах (buffer_size: 5000 в qmix.yaml)
    rnn_hidden_dim: int = 64  # размер скрытого состояния GRU (rnn_hidden_dim=64)
    mixing_embed_dim: int = 32  # ширина скрытого слоя микшера (mixing_embed_dim=32)
    hypernet_layers: int = 2  # число слоёв гиперсетей (hypernet_layers=2)
    hypernet_embed: int = 64  # ширина скрытого слоя гиперсетей (hypernet_embed=64)
    eps_start: float = 1.0  # начальное ε ε-greedy (epsilon_start: 1.0)
    eps_finish: float = 0.05  # конечное ε (epsilon_finish: 0.05)
    eps_anneal_steps: int = 50000  # шагов среды линейного спада ε (epsilon_anneal_time: 50000, default.yaml t_max)
    target_update_interval: int = 200  # период жёсткого обновления target-сетей в эпизодах (200)
    double_q: bool = True  # double-Q: действия цели по текущей сети, значения — по target (double_q: True)
    discrete_levels: int = 3  # уровней квантования на измерение действия (адаптация для непрерывных AUV)
    hidden: Tuple[int, ...] = (64,)  # (не используется GRU-агентом; оставлено для единообразия CLI)


# --------------------------------------------------------------------------- #
# Агентная сеть Q_i(o_i, u_i): fc1 -> GRU -> fc2 (RNNAgent из pymarl)
# --------------------------------------------------------------------------- #

class AgentNetwork(nn.Module):  # индивидуальная сеть Q_i(o_i, u_i | θ), общая для однородных агентов
    """RNNAgent pymarl: Linear(input, rnn_dim) -> ReLU -> GRU(rnn_dim) -> Linear(rnn_dim, n_actions).

    Вход: obs_i (obs_dim) + one-hot agent_id (n_agents) + one-hot прошлого действия (n_actions),
    поэтому input_dim = obs_dim + n_agents + n_actions.
    """

    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int) -> None:  # размер входа, число действий, ширина GRU
        super().__init__()  # инициализация nn.Module
        self.n_actions = n_actions  # число дискретных действий K
        self.hidden_dim = hidden_dim  # размер скрытого состояния GRU h_t
        self.fc1 = nn.Linear(input_dim, hidden_dim)  # входной слой: [o_i, id_i, u_{i,t−1}] -> 64
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)  # GRU-ячейка: h_t = GRU(x_t, h_{t−1}) (память истории)
        self.fc2 = nn.Linear(hidden_dim, n_actions)  # выходной слой: h_t -> Q_i(o_i, ·) (K значений)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:  # начальное скрытое состояние
        """h_0 = 0 формы (batch, n_agents, rnn_hidden_dim) — как init_hidden в pymarl."""
        return torch.zeros(batch_size, 1, self.hidden_dim, device=device)  # нулевое состояние (расширяется на N агентов)

    def forward(self, inputs: torch.Tensor, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # прямой проход
        """inputs (B, N, input_dim), hidden (B, N, hidden_dim) -> Q_i (B, N, K), h_t (B, N, hidden_dim)."""
        b, n, _ = inputs.shape  # размер батча и число агентов
        x = F.relu(self.fc1(inputs.reshape(b * n, -1)))  # fc1 + ReLU над плоским (B·N) входом
        h_in = hidden.reshape(b * n, self.hidden_dim)  # предыдущее скрытое состояние (B·N, hidden_dim)
        h = self.rnn(x, h_in)  # шаг GRU: h_t = GRU(x, h_{t−1})
        q = self.fc2(h)  # Q_i(o_i, u_i) для каждого действия (B·N, K)
        return q.view(b, n, self.n_actions), h.view(b, n, self.hidden_dim)  # возвращаем Q и новое скрытое


# --------------------------------------------------------------------------- #
# Микшер QMIX: Q_tot = f(Q_1, ..., Q_N; s) с монотонностью ∂Q_tot/∂Q_i ≥ 0
# --------------------------------------------------------------------------- #

class QMixer(nn.Module):  # гиперсетевой микшер Q_tot = f(Q_1, ..., Q_N; s)
    """Микшер Rashid et al. (2018), реализация pymarl:

    w1 = |hyper_w_1(s)| ∈ ℝ₊^{N×E},  b1 = hyper_b_1(s)
    hidden = ELU(Q_1×1 · w1 + b1)
    w_final = |hyper_w_final(s)| ∈ ℝ₊^{E×1},  V(s) = V_net(s)
    Q_tot = hidden · w_final + V(s)

    Поскольку w1 ≥ 0 и w_final ≥ 0, производные ∂Q_tot/∂Q_i = Σ_e w1_{i,e}·w_final_e·ELU'(·) ≥ 0.
    """

    def __init__(self, n_agents: int, state_dim: int,  # число агентов и размерность глобального состояния s
                 embed_dim: int = 32, hypernet_layers: int = 2,  # ширина микшера и число слоёв гиперсетей
                 hypernet_embed: int = 64) -> None:  # ширина скрытого слоя гиперсетей
        super().__init__()  # инициализация nn.Module
        self.n_agents = n_agents  # число AUV N
        self.state_dim = state_dim  # размерность глобального состояния s (N·obs_dim)
        self.embed_dim = embed_dim  # ширина скрытого слоя микшера E
        self.hypernet_layers = hypernet_layers  # число слоёв гиперсетей
        if hypernet_layers == 1:  # однослойные гиперсети (вариант статьи)
            self.hyper_w_1 = nn.Linear(state_dim, embed_dim * n_agents)  # s -> w1 (N·E)
            self.hyper_w_final = nn.Linear(state_dim, embed_dim)  # s -> w_final (E)
        elif hypernet_layers == 2:  # двухслойные гиперсети (pymarl: hypernet_layers=2)
            self.hyper_w_1 = nn.Sequential(nn.Linear(state_dim, hypernet_embed), nn.ReLU(),  # s -> 64 -> ReLU
                                           nn.Linear(hypernet_embed, embed_dim * n_agents))  # -> N·E весов
            self.hyper_w_final = nn.Sequential(nn.Linear(state_dim, hypernet_embed), nn.ReLU(),  # s -> 64 -> ReLU
                                               nn.Linear(hypernet_embed, embed_dim))  # -> E весов
        else:  # значение > 2 не поддерживается и в pymarl
            raise ValueError("hypernet_layers must be 1 or 2")  # понятная ошибка
        self.hyper_b_1 = nn.Linear(state_dim, embed_dim)  # s -> b1 (E): state-dependent bias скрытого слоя
        self.V = nn.Sequential(nn.Linear(state_dim, embed_dim), nn.ReLU(),  # V-сеть: s -> E -> ReLU
                               nn.Linear(embed_dim, 1))  # -> V(s) скаляр (ценность состояния при u=0)

    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:  # прямой проход микшера
        """agent_qs (B, T, N) индивидуальные Q_i; states (B, T, state_dim) -> Q_tot (B, T, 1).

        Форма (B, T, N) как в pymarl: время T свёрнуто в батч внутри микшера.
        """
        bs = agent_qs.shape[0]  # первый размер батча B (эпизоды)
        states = states.reshape(-1, self.state_dim)  # (B·T, state_dim) все шаги батча
        q = agent_qs.reshape(-1, 1, self.n_agents)  # (B·T, 1, N) вектор Q_1..Q_N
        w1 = torch.abs(self.hyper_w_1(states))  # |hyper_w_1(s)| ≥ 0, (B·T, N·E)
        b1 = self.hyper_b_1(states)  # b1(s), (B·T, E)
        w1 = w1.reshape(-1, self.n_agents, self.embed_dim)  # (B·T, N, E) неотрицательные веса первого слоя
        b1 = b1.reshape(-1, 1, self.embed_dim)  # (B·T, 1, E) смещение
        hidden = F.elu(torch.bmm(q, w1) + b1)  # ELU(Q_1..Q_N × w1 + b1), (B·T, 1, E)
        w_final = torch.abs(self.hyper_w_final(states))  # |hyper_w_final(s)| ≥ 0, (B·T, E)
        w_final = w_final.reshape(-1, self.embed_dim, 1)  # (B·T, E, 1) неотрицательные веса второго слоя
        v = self.V(states).reshape(-1, 1, 1)  # V(s) — state-dependent bias последнего слоя, (B·T, 1, 1)
        q_tot = torch.bmm(hidden, w_final) + v  # Q_tot = hidden · w_final + V(s), (B·T, 1, 1)
        return q_tot.reshape(bs, -1, 1)  # (B, T, 1) общая ценность команды по шагам

# --------------------------------------------------------------------------- #
# Эпизодный буфер воспроизведения: (o, s, u, r, terminated) с маской filled
# --------------------------------------------------------------------------- #

class EpisodeReplayBuffer:  # кольцевой буфер целых эпизодов команды (EpisodeBatch pymarl)
    """Хранит до capacity эпизодов переменной длины: obs (T+1, N, obs_dim), state (T+1, S),
    actions (T, N), rewards (T,), terminated (T,), filled (T,), где T — длина эпизода.

    Эпизоды разной длины не дополняются до общего max_len при хранении; дополнение
    нулями до максимальной длины в батче происходит только при выборке (sample).
    filled[t] = 1 для реально пройденных шагов; terminated[t] = 1 для истинного завершения.
    """

    def __init__(self, capacity: int, n_agents: int, obs_dim: int,  # ёмкость в эпизодах и размеры
                 device: torch.device) -> None:  # устройство тензоров батча
        self.capacity = capacity  # число эпизодов в буфере (buffer_size)
        self.n_agents = n_agents  # число AUV
        self.obs_dim = obs_dim  # размерность наблюдения
        self.state_dim = n_agents * obs_dim  # размерность глобального состояния s = concat(o_1..o_N)
        self.device = device  # устройство тензоров батча
        self.episodes: List[Dict[str, np.ndarray]] = []  # кольцо эпизодов (список переменной длины)
        self.ptr = 0  # указатель записи следующего эпизода (кольцевой)
        self.size = 0  # текущее число эпизодов в буфере

    def add_episode(self, obs: np.ndarray, state: np.ndarray, actions: np.ndarray,  # (T+1,N,obs), (T+1,S), (T,N)
                    rewards: np.ndarray, terminated: np.ndarray, filled: np.ndarray) -> None:  # (T,), (T,), (T,)
        """Кладёт один эпизод в кольцевой буфер (эпизоды хранятся как массивы переменной длины)."""
        episode = {"obs": np.asarray(obs, dtype=np.float32),  # o_i^t (T+1, N, obs_dim)
                   "state": np.asarray(state, dtype=np.float32),  # s_t (T+1, S)
                   "actions": np.asarray(actions, dtype=np.int64),  # u_i^t (T, N)
                   "rewards": np.asarray(rewards, dtype=np.float32),  # r_t (T,)
                   "terminated": np.asarray(terminated, dtype=np.float32),  # d_t (T,)
                   "filled": np.asarray(filled, dtype=np.float32)}  # filled_t (T,)
        if self.size < self.capacity:  # буфер ещё не заполнен
            self.episodes.append(episode)  # добавляем новый эпизод в конец
        else:  # буфер заполнен — вытесняем самый старый
            self.episodes[self.ptr] = episode  # замена по кольцу
        self.ptr = (self.ptr + 1) % self.capacity  # сдвигаем указатель кольца
        self.size = min(self.size + 1, self.capacity)  # учитываем заполненность

    def can_sample(self, batch_size: int) -> bool:  # достаточно ли эпизодов для обучения
        """Эпизодный батч можно собрать, если в буфере не меньше batch_size эпизодов."""
        return self.size >= max(1, batch_size)  # проверка заполненности (как ReplayBuffer.can_sample в pymarl)

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:  # выборка эпизодного батча
        """Случайные эпизоды (без повторений): батч-тензоры (B, T, ...) на устройстве обучения."""
        idx = np.random.choice(self.size, size=batch_size, replace=False)  # случайные эпизоды (B,)
        eps = [self.episodes[i] for i in idx]  # выбранные эпизоды (длины T_i)
        t_max = max(1, max(int(ep["filled"].sum()) for ep in eps))  # максимальная реальная длина в батче
        def to_t(x: np.ndarray) -> torch.Tensor:  # numpy -> float-тензор на устройстве
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)  # перевод без копирования
        def padded(key: str, shape: Tuple[int, ...], t_len: int,  # дополнение эпизода нулями до t_len
                   dtype=np.float32) -> np.ndarray:  # тип массива
            out = np.zeros((batch_size,) + (t_len,) + shape, dtype=dtype)  # заполненный нулями батч
            for j, ep in enumerate(eps):  # по эпизодам батча
                t = min(t_len, ep[key].shape[0])  # число реальных шагов эпизода
                out[j, :t] = ep[key][:t]  # копируем реальные шаги
            return out  # (B, t_len, *shape)
        return {"obs": to_t(padded("obs", (self.n_agents, self.obs_dim), t_max + 1)),  # (B, T+1, N, obs_dim)
                "state": to_t(padded("state", (self.state_dim,), t_max + 1)),  # (B, T+1, state_dim)
                "actions": torch.as_tensor(padded("actions", (self.n_agents,), t_max, np.int64),  # (B, T, N)
                                           dtype=torch.long, device=self.device),  # дискретные действия
                "rewards": to_t(padded("rewards", (), t_max)),  # (B, T)
                "terminated": to_t(padded("terminated", (), t_max)),  # (B, T)
                "filled": to_t(padded("filled", (), t_max))}  # (B, T)

    def __len__(self) -> int:  # число эпизодов в буфере
        """Возвращает число сохранённых эпизодов."""
        return self.size  # заполненность буфера

# --------------------------------------------------------------------------- #
# Контроллер QMIX: агент и микшер с target-копиями, ε-greedy исполнение, double-Q обучение
# --------------------------------------------------------------------------- #

class QMIX:  # сети QMIX команды: агентная сеть + микшер и их target-копии
    """Общая (parameter sharing) сеть Q_i для однородных AUV, микшер Q_tot, target-копии,
    optimizer RMSprop и обновление target-сетей каждые target_update_interval эпизодов."""

    def __init__(self, obs_dim: int, n_agents: int, n_actions: int,  # размерность наблюдения, число агентов и действий
                 state_dim: int, cfg: QMIXConfig, device: torch.device) -> None:  # размерность s и параметры
        self.cfg = cfg  # гиперпараметры
        self.device = device  # устройство обучения
        self.n_agents = n_agents  # число AUV N
        self.n_actions = n_actions  # число дискретных действий K
        input_dim = obs_dim + n_agents + n_actions  # вход агента: o_i + one-hot id + one-hot прошлого действия
        self.agent = AgentNetwork(input_dim, n_actions, cfg.rnn_hidden_dim).to(device)  # текущая сеть Q_i (GRU-агент)
        self.target_agent = copy.deepcopy(self.agent)  # target-сеть Q̄_i (жёсткая копия каждые N эпизодов)
        self.mixer = QMixer(n_agents, state_dim, cfg.mixing_embed_dim,  # текущий микшер Q_tot
                            cfg.hypernet_layers, cfg.hypernet_embed).to(device)  # гиперсети и V(s)
        self.target_mixer = copy.deepcopy(self.mixer)  # target-микшер Q̄_tot
        params = list(self.agent.parameters()) + list(self.mixer.parameters())  # обучаемые параметры θ и φ
        self.optimiser = torch.optim.RMSprop(params, lr=cfg.lr, alpha=cfg.optim_alpha, eps=cfg.optim_eps)  # RMSprop
        self.last_target_update_episode = 0  # эпизод последнего обновления target-сетей
        self.hidden: Optional[torch.Tensor] = None  # скрытые состояния GRU исполнения (1, N, rnn_dim)
        self.agent_id = torch.eye(n_agents, device=device).unsqueeze(0)  # one-hot идентификаторы агентов (1, N, N)

    def init_hidden(self) -> None:  # сброс скрытых состояний GRU
        """h_0 = 0 для каждого агента (начало эпизода)."""
        self.hidden = torch.zeros(1, self.n_agents, self.cfg.rnn_hidden_dim, device=self.device)  # нулевые h

    def _inputs(self, obs: torch.Tensor, actions_onehot: torch.Tensor) -> torch.Tensor:  # сборка входа агента
        """Конкатенация [o_i, one-hot id_i, one-hot u_{i,prev}] по последнему измерению: (B, N, input_dim)."""
        b = obs.shape[0]  # размер батча
        ids = self.agent_id.expand(b, -1, -1)  # (B, N, N) идентификаторы агентов
        return torch.cat([obs, ids, actions_onehot], dim=-1)  # вход (B, N, obs_dim+N+K)

    @torch.no_grad()  # исполнение без градиентов
    def act(self, obs: np.ndarray, epsilon: float = 0.0,  # наблюдения команды и текущее ε
            last_actions: Optional[np.ndarray] = None,  # прошлые действия (для one-hot входа)
            rng: Optional[np.random.Generator] = None) -> np.ndarray:  # генератор случайных действий
        """ε-greedy: с вероятностью ε — случайное действие, иначе argmax_u Q_i(o_i, u); (N,) индексы действий."""
        rng = rng or np.random  # генератор по умолчанию
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)  # (1, N, obs_dim)
        prev = np.zeros((1, self.n_agents), dtype=np.int64) if last_actions is None else last_actions.reshape(1, -1)  # прошлые u
        prev_oh = F.one_hot(torch.as_tensor(prev, device=self.device), self.n_actions).float()  # one-hot (1, N, K)
        q, self.hidden = self.agent(self._inputs(obs_t, prev_oh), self.hidden)  # Q_i (1, N, K) и новое h
        greedy = q.argmax(dim=-1).reshape(-1).cpu().numpy()  # жадное действие argmax_u Q_i (N,)
        if epsilon > 0.0:  # исследование ε-greedy
            random_acts = rng.integers(0, self.n_actions, size=self.n_agents)  # случайные действия
            pick_random = rng.random(self.n_agents) < epsilon  # какие агенты действуют случайно
            greedy = np.where(pick_random, random_acts, greedy)  # смешиваем случайные и жадные действия
        return greedy.astype(np.int64)  # (N,) индексы дискретных действий

    def _forward_sequence(self, obs: torch.Tensor, actions: torch.Tensor,  # наблюдения (B,T+1,N,D) и действия (B,T,N)
                          use_target: bool = False) -> torch.Tensor:  # target-сети вместо текущих
        """Q_i для всех шагов эпизода через GRU (BPTT): (B, T+1, N, K)."""
        agent = self.target_agent if use_target else self.agent  # выбранная сеть (текущая или target)
        b, t1, n, _ = obs.shape  # Batch, T+1, N, obs_dim
        hidden = agent.init_hidden(b, self.device).expand(b, n, -1)  # h_0 (B, N, rnn_dim)
        outs: List[torch.Tensor] = []  # выходы по шагам
        zeros = torch.zeros(b, n, self.n_actions, device=self.device)  # one-hot прошлого действия на t=0
        for t in range(t1):  # по всем шагам эпизода (включая конечное состояние)
            prev_oh = zeros if t == 0 else F.one_hot(actions[:, t - 1], self.n_actions).float()  # u_{t−1}
            q, hidden = agent(self._inputs(obs[:, t], prev_oh), hidden)  # Q_i^t, h_t
            outs.append(q)  # сохраняем Q_i^t
        return torch.stack(outs, dim=1)  # (B, T+1, N, K)

    def update(self, batch: Dict[str, torch.Tensor], episode_num: int) -> Dict[str, float]:  # шаг обучения (F4..F7)
        """Double-Q цель по Q̄_tot, MSE по исполненным Q_tot(Q_i(u_i)), клип градиента, шаг RMSprop."""
        obs, state, actions = batch["obs"], batch["state"], batch["actions"]  # o, s, u
        rewards, terminated, filled = batch["rewards"], batch["terminated"], batch["filled"]  # r, d, маска
        mask = filled.clone()  # маска заполненности (B, T)
        mask[:, 1:] = mask[:, 1:] * (1.0 - terminated[:, :-1])  # обнуляем шаги после истинного завершения
        mac_out = self._forward_sequence(obs, actions)  # Q_i для всех шагов (B, T+1, N, K)
        chosen = mac_out[:, :-1].gather(3, actions.unsqueeze(-1)).squeeze(-1)  # Q_i(o_i^t, u_i^t) исполненных действий (B,T,N)
        target_out = self._forward_sequence(obs, actions, use_target=True)[:, 1:]  # Q̄_i на шагах 1..T (B,T,N,K)
        if self.cfg.double_q:  # double-Q: действие цели по текущей сети
            cur_max_actions = mac_out.detach()[:, 1:].argmax(dim=3, keepdim=True)  # a* = argmax_a Q_i(o_i^{t+1}, a)
            target_max = target_out.gather(3, cur_max_actions).squeeze(-1)  # Q̄_i(o_i^{t+1}, a*) (B,T,N)
        else:  # обычный Q-learning: max по target-сети
            target_max = target_out.max(dim=3)[0]  # max_a Q̄_i(o_i^{t+1}, a)
        chosen_tot = self.mixer(chosen, state[:, :-1])  # Q_tot(Q_1..Q_N; s_t) (B, T, 1)
        with torch.no_grad():  # цель не дифференцируема
            target_tot = self.target_mixer(target_max, state[:, 1:])  # Q̄_tot(Q̄_1..Q̄_N; s_{t+1}) (B, T, 1)
            y = rewards.unsqueeze(-1) + self.cfg.gamma * (1.0 - terminated.unsqueeze(-1)) * target_tot  # y = r + γ(1−d) Q̄_tot
        td_error = chosen_tot - y  # TD-ошибка δ (B, T, 1)
        masked_td = td_error * mask.unsqueeze(-1)  # обнуляем дополненные шаги
        loss = masked_td.pow(2).sum() / mask.sum().clamp(min=1.0)  # MSE по реальным шагам (F5)
        self.optimiser.zero_grad()  # обнуляем градиенты
        loss.backward()  # обратное распространение по θ и φ (через GRU и микшер)
        grad_norm = nn.utils.clip_grad_norm_(
            list(self.agent.parameters()) + list(self.mixer.parameters()), self.cfg.grad_norm_clip)  # клип нормы (F6)
        self.optimiser.step()  # шаг RMSprop
        if (episode_num - self.last_target_update_episode) / self.cfg.target_update_interval >= 1.0:  # пора копировать
            self.target_agent.load_state_dict(self.agent.state_dict())  # Q̄_i ← Q_i (F7)
            self.target_mixer.load_state_dict(self.mixer.state_dict())  # Q̄_tot ← Q_tot (F7)
            self.last_target_update_episode = episode_num  # запоминаем эпизод копирования
        return {"loss": float(loss.item()), "grad_norm": float(grad_norm),  # метрики обучения
                "td_error_abs": float(masked_td.abs().sum().item() / mask.sum().clamp(min=1.0).item()),  # средняя |δ|
                "q_taken_mean": float(chosen.mean().item()), "target_mean": float(y.mean().item())}  # средние Q_tot и y

# --------------------------------------------------------------------------- #
# Цикл обучения QMIX на команде AUV (эпизодный сбор -> эпизодный батч -> double-Q)
# --------------------------------------------------------------------------- #

def epsilon_schedule(t_env: int, cfg: QMIXConfig) -> float:  # линейный спад ε (DecayThenFlatSchedule)
    """ε(t) = max(ε_finish, ε_start − (ε_start − ε_finish)·t / eps_anneal_steps)."""
    delta = (cfg.eps_start - cfg.eps_finish) / max(1, cfg.eps_anneal_steps)  # шаг спада ε за шаг среды
    return float(max(cfg.eps_finish, cfg.eps_start - delta * t_env))  # ε на шаге t_env


def train_qmix(env: EnvAdapter, cfg: QMIXConfig, device: torch.device,  # среда, параметры, устройство
               seed: int = 0, episodes: int = 100, out_dir: str = "runs",  # сид, бюджет, каталог логов
               max_steps: int = 100) -> Dict[str, object]:  # горизонт эпизода для сред без max_steps
    """QMIX: эпизодный буфер, ε-greedy сбор, эпизодный батч, double-Q MSE по Q_tot, target каждые 200 эпизодов."""
    set_seed(seed)  # фиксируем сиды
    rng = np.random.default_rng(seed)  # генератор случайных действий ε-greedy
    env = env if isinstance(env, DiscreteActionEnv) else DiscreteActionEnv(env, levels=cfg.discrete_levels)  # дискретный адаптер
    n_agents = env.n_agents  # число AUV N
    obs0 = env.reset()  # пробный сброс для размерностей
    obs_dim = int(obs0.shape[1])  # размерность локального наблюдения
    n_actions = int(env.n_actions)  # число дискретных действий K
    state_dim = n_agents * obs_dim  # размерность глобального состояния s = concat(o_1..o_N)
    horizon = int(getattr(env, "max_steps", max_steps))  # горизонт эпизода (шагов)
    controller = QMIX(obs_dim, n_agents, n_actions, state_dim, cfg, device)  # сети QMIX (агент + микшер + target)
    buffer = EpisodeReplayBuffer(cfg.buffer_size, n_agents, obs_dim, device)  # эпизодный буфер воспроизведения
    returns_history: List[float] = []  # история средней награды агента по эпизодам
    loss_rows: List[Dict[str, float]] = []  # история метрик обучения
    total_steps = 0  # счётчик шагов среды (ε-расписание)
    for episode in range(episodes):  # цикл по эпизодам
        obs = env.reset()  # начальные наблюдения команды (N, obs_dim)
        controller.init_hidden()  # h_0 = 0 (начало эпизода)
        obs_seq = [obs.copy()]  # o^0..o^T (T+1, N, obs_dim)
        state_seq = [obs.reshape(-1).copy()]  # s^0..s^T (T+1, N·obs_dim)
        act_seq: List[np.ndarray] = []  # u^0..u^{T−1} (N,)
        rew_seq: List[float] = []  # общие награды команды r^t
        term_seq: List[float] = []  # флаги истинного завершения terminated^t
        fill_seq: List[float] = []  # маска заполненности filled^t
        episode_return = np.zeros(n_agents, dtype=np.float32)  # накопленная награда каждого агента
        last_actions: Optional[np.ndarray] = None  # прошлые действия для входа агента
        for step in range(horizon):  # шаги эпизода
            eps = epsilon_schedule(total_steps, cfg)  # текущее ε по линейному расписанию
            actions = controller.act(obs, epsilon=eps, last_actions=last_actions, rng=rng)  # ε-greedy (N,)
            next_obs, rewards, dones, _ = env.step(actions)  # шаг среды дискретными командами
            done_all = bool(np.all(dones))  # эпизод завершён для всей команды
            terminated = float(done_all and (step + 1) < horizon)  # истинное завершение (не усечение по горизонту)
            act_seq.append(actions)  # действие u^t
            rew_seq.append(float(np.mean(rewards)))  # общая награда команды r^t = среднее по агентам
            term_seq.append(terminated)  # terminated^t
            fill_seq.append(1.0)  # шаг реально пройден
            obs_seq.append(next_obs.copy())  # o^{t+1}
            state_seq.append(next_obs.reshape(-1).copy())  # s^{t+1}
            episode_return += rewards  # накапливаем награду
            obs = next_obs  # следующее наблюдение
            last_actions = actions  # сохраняем действие для one-hot входа
            total_steps += 1  # счётчик шагов среды
            if done_all:  # эпизод завершён
                break  # выходим из шагов эпизода
        buffer.add_episode(np.asarray(obs_seq), np.asarray(state_seq), np.asarray(act_seq),  # сохраняем эпизод в буфер
                           np.asarray(rew_seq), np.asarray(term_seq), np.asarray(fill_seq))  # награды, terminated, filled
        if buffer.can_sample(cfg.batch_size):  # буфер заполнен для эпизодного батча
            episode_sample = buffer.sample(cfg.batch_size)  # случайный эпизодный батч (B, T, ...)
            stats = controller.update(episode_sample, episode)  # double-Q MSE и (при необходимости) копия target
            loss_rows.append(stats)  # сохраняем метрики шага обучения
        returns_history.append(float(np.mean(episode_return)))  # средняя награда агента за эпизод
    last = loss_rows[-1] if loss_rows else {"loss": 0.0, "grad_norm": 0.0, "td_error_abs": 0.0,  # последние метрики
                                            "q_taken_mean": 0.0, "target_mean": 0.0}  # значения по умолчанию
    metrics = {"episode_return_mean": float(np.mean(returns_history)) if returns_history else 0.0,  # средняя награда
               "episode_return_last10": float(np.mean(returns_history[-10:])) if returns_history else 0.0,  # последние 10
               "loss_last": last["loss"], "grad_norm_last": last["grad_norm"],  # последние потери и норма градиента
               "td_error_abs_last": last["td_error_abs"], "q_taken_mean_last": last["q_taken_mean"],  # TD-ошибка и Q
               "target_mean_last": last["target_mean"], "epsilon_final": epsilon_schedule(total_steps, cfg),  # цель и ε
               "n_actions": n_actions, "episodes": episodes, "n_updates": len(loss_rows)}  # число действий и обновлений
    metrics["summary_path"] = save_run_summary(out_dir, "QMIX", seed, metrics, cfg.__dict__)  # сохраняем сводку
    return {"metrics": metrics, "controller": controller, "action_grid": env.action_grid}  # метрики, сети, сетка действий


def build_argparser() -> argparse.ArgumentParser:  # парсер аргументов QMIX
    """Общие аргументы среды + гиперпараметры QMIX."""
    argparser = argparse.ArgumentParser(description="QMIX для команды AUV (один файл — один метод)")  # парсер
    add_common_args(argparser)  # аргументы среды/сида/выходов
    add_method_args(argparser, lr=5e-4, gamma=0.99, batch_size=32, buffer_size=5000,  # дефолты pymarl/qmix.yaml
                    hidden=(64,), tau=1.0)  # hidden/tau не используются GRU-агентом и жёсткой копией target
    argparser.add_argument("--optim-alpha", type=float, default=0.99, help="α RMSprop")  # optim_alpha
    argparser.add_argument("--optim-eps", type=float, default=1e-5, help="eps RMSprop")  # optim_eps
    argparser.add_argument("--grad-norm-clip", type=float, default=10.0, help="Клип нормы градиента")  # grad_norm_clip
    argparser.add_argument("--rnn-hidden-dim", type=int, default=64, help="Размер скрытого состояния GRU")  # rnn_hidden_dim
    argparser.add_argument("--mixing-embed-dim", type=int, default=32, help="Ширина скрытого слоя микшера")  # mixing_embed_dim
    argparser.add_argument("--hypernet-layers", type=int, default=2, choices=[1, 2], help="Число слоёв гиперсетей")  # hypernet_layers
    argparser.add_argument("--hypernet-embed", type=int, default=64, help="Ширина скрытого слоя гиперсетей")  # hypernet_embed
    argparser.add_argument("--eps-start", type=float, default=1.0, help="Начальное ε ε-greedy")  # epsilon_start
    argparser.add_argument("--eps-finish", type=float, default=0.05, help="Конечное ε ε-greedy")  # epsilon_finish
    argparser.add_argument("--eps-anneal-steps", type=int, default=50000, help="Шагов среды спада ε")  # epsilon_anneal_time
    argparser.add_argument("--target-update-interval", type=int, default=200, help="Период копирования target в эпизодах")  # target_update_interval
    argparser.add_argument("--no-double-q", action="store_true", help="Отключить double-Q (обычный max по target)")  # double_q
    argparser.add_argument("--discrete-levels", type=int, default=3, help="Уровней квантования действия на измерение")  # сетка действий AUV
    return argparser  # парсер с аргументами QMIX


def parse_qmix_config(args: argparse.Namespace) -> QMIXConfig:  # argparse -> QMIXConfig
    """Собирает QMIXConfig из аргументов командной строки."""
    return QMIXConfig(gamma=args.gamma, lr=args.lr, optim_alpha=args.optim_alpha, optim_eps=args.optim_eps,  # γ, RMSprop
                      grad_norm_clip=args.grad_norm_clip, batch_size=args.batch_size,  # клип градиента, батч эпизодов
                      buffer_size=args.buffer_size, rnn_hidden_dim=args.rnn_hidden_dim,  # буфер эпизодов, ширина GRU
                      mixing_embed_dim=args.mixing_embed_dim, hypernet_layers=args.hypernet_layers,  # микшер и гиперсети
                      hypernet_embed=args.hypernet_embed, eps_start=args.eps_start,  # гиперсети, ε_start
                      eps_finish=args.eps_finish, eps_anneal_steps=args.eps_anneal_steps,  # ε_finish и длина спада
                      target_update_interval=args.target_update_interval,  # период копирования target
                      double_q=not args.no_double_q, discrete_levels=args.discrete_levels,  # double-Q и сетка действий
                      hidden=tuple(args.hidden))  # (не используется GRU-агентом)


def main(argv: Optional[List[str]] = None) -> None:  # точка входа CLI QMIX
    """Запуск обучения QMIX из командной строки: python -m auv_marl.qmix --env mock."""
    args = build_argparser().parse_args(argv)  # разбор аргументов
    config = load_config(args.config)  # JSON-конфиг среды (пустой для Mock)
    device = resolve_device(args.device)  # устройство обучения
    env = make_env(args, config)  # адаптер среды (Mock/Webots/MATLAB)
    cfg = parse_qmix_config(args)  # гиперпараметры QMIX
    discrete_env = DiscreteActionEnv(env, levels=cfg.discrete_levels)  # дискретный адаптер QMIX (сетка действий)
    try:  # обучение с обязательным закрытием среды
        result = train_qmix(discrete_env, cfg, device, seed=args.seed, episodes=args.episodes,  # запуск обучения
                            out_dir=args.out_dir, max_steps=args.max_steps)  # каталог логов и горизонт
        print(result["metrics"])  # печатаем метрики
        if args.checkpoint:  # если запрошен чекпоинт
            save_checkpoint(args.checkpoint, {"agent": result["controller"].agent.state_dict(),  # веса GRU-агента
                                              "mixer": result["controller"].mixer.state_dict(),  # веса микшера
                                              "action_grid": result["action_grid"]})  # сетка дискретных команд
    finally:  # всегда закрываем среду
        discrete_env.close()  # освобождаем Webots/MATLAB (делегируется исходной среде)


if __name__ == "__main__":  # запуск модуля как скрипта
    main()  # вызываем точку входа

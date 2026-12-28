# -*- coding: utf-8 -*-
# =============================================================================
# auv_marl/sac.py — Soft Actor-Critic (SAC) для команды AUV.
# Один файл — один метод. Формулы метода: docs/formulas_sac.md (метки F1..F12).
# Нумерация строк в комментариях соответствует docs/formulas_sac.md, раздел
# "Соответствие формул и кода" (таблица формула -> строки файла).
#
# Постановка MARL: N агентов с общими параметрами политики и critic'ов
# (parameter-sharing CTDE): каждый агент видит своё наблюдение и исполняет
# своё действие, распределённые critic'ы оценивают пару (s_i, a_i).
# Ничего сверх SAC не добавлено: централизованное обучение — только через
# общий буфер переходов команды и общего critic'а на всех агентов.
# =============================================================================

from __future__ import annotations  # отложенные аннотации типов

import argparse  # разбор аргументов командной строки
from dataclasses import dataclass  # компактный контейнер гиперпараметров
from typing import Dict, Tuple  # типы возвращаемых значений

import numpy as np  # массивы для среды и буфера
import torch  # нейросети и автодифференцирование
import torch.nn as nn  # модули сетей
from torch.distributions import Normal  # гауссово распределение политики

from .core import (Box, EnvAdapter, add_common_args, add_method_args,  # общие компоненты ядра
                   hard_update, load_config, make_env, mlp, resolve_device,  # конфиг, сеть, устройство, фабрика среды
                   save_checkpoint, save_run_summary, set_seed, soft_update)  # чекпоинты, сводки, сиды


# --------------------------------------------------------------------------- #
# Гиперпараметры SAC
# --------------------------------------------------------------------------- #

@dataclass  # контейнер настроек метода
class SACConfig:  # гиперпараметры SAC (значения по умолчанию — из статьи Haarnoja et al., 2018)
    """Параметры SAC: дисконт, скорость обучения, энтропийный коэффициент, размеры сетей."""

    gamma: float = 0.99  # коэффициент дисконтирования γ
    lr: float = 3e-4  # скорость обучения всех сетей
    tau: float = 0.005  # коэффициент мягкого обновления target-сетей
    batch_size: int = 256  # размер мини-батча
    buffer_size: int = 100_000  # ёмкость буфера воспроизведения
    hidden: Tuple[int, ...] = (256, 256)  # ширины скрытых слоёв
    target_entropy_scale: float = 1.0  # множитель целевой энтропии -scale * dim(A)
    updates_per_step: int = 1  # число градиентных шагов на один шаг среды

# --------------------------------------------------------------------------- #
# Буфер воспроизведения переходов команды
# --------------------------------------------------------------------------- #

class ReplayBuffer:  # кольцевой буфер переходов (s, a, r, s', d) для команды AUV
    """Хранит переходы всех агентов в одном пуле: общий буфер = централизованный опыт команды."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int,  # ёмкость и размерности
                 n_agents: int, device: torch.device) -> None:  # размер команды и устройство тензоров
        self.capacity = capacity  # максимальное число переходов
        self.device = device  # устройство, куда переносятся батчи
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)  # наблюдения s_i
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)  # следующие наблюдения s'_i
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)  # действия a_i
        self.rew = np.zeros((capacity, 1), dtype=np.float32)  # награды r_i
        self.done = np.zeros((capacity, 1), dtype=np.float32)  # флаги завершения d_i
        self.agent = np.zeros((capacity,), dtype=np.int64)  # индекс агента (для общей политики)
        self.ptr = 0  # указатель записи (кольцевой)
        self.size = 0  # текущее число сохранённых переходов

    def add(self, obs: np.ndarray, act: np.ndarray, rew: np.ndarray,  # добавление шага команды
            next_obs: np.ndarray, done: np.ndarray) -> None:  # следующий шаг и флаги
        """Раскладывает шаг команды (N агентов) на N переходов в общем пуле."""
        n = obs.shape[0]  # число агентов в шаге
        idx = (self.ptr + np.arange(n)) % self.capacity  # позиции записи в кольце
        self.obs[idx] = obs  # записываем наблюдения
        self.act[idx] = act  # записываем действия
        self.rew[idx, 0] = rew  # записываем награды
        self.next_obs[idx] = next_obs  # записываем следующие наблюдения
        self.done[idx, 0] = done.astype(np.float32)  # записываем флаги завершения
        self.agent[idx] = np.arange(n)  # записываем индексы агентов
        self.ptr = int((self.ptr + n) % self.capacity)  # сдвигаем указатель записи
        self.size = min(self.size + n, self.capacity)  # учитываем заполненность

    def sample(self, batch_size: int) -> Dict[str, torch.Tensor]:  # выборка мини-батча
        """Случайный мини-батч переходов, тензоры на устройстве обучения."""
        idx = np.random.randint(0, self.size, size=batch_size)  # случайные индексы переходов
        return {"obs": torch.as_tensor(self.obs[idx], device=self.device),  # s
                "next_obs": torch.as_tensor(self.next_obs[idx], device=self.device),  # s'
                "act": torch.as_tensor(self.act[idx], device=self.device),  # a
                "rew": torch.as_tensor(self.rew[idx], device=self.device),  # r
                "done": torch.as_tensor(self.done[idx], device=self.device),  # d
                "agent": torch.as_tensor(self.agent[idx], device=self.device)}  # индекс агента

    def __len__(self) -> int:  # размер буфера
        """Возвращает число сохранённых переходов."""
        return self.size  # текущая заполненность

# --------------------------------------------------------------------------- #
# Стохастическая гауссова политика (reparameterization trick)
# --------------------------------------------------------------------------- #

class GaussianPolicy(nn.Module):  # стохастическая политика π_θ(a|s)
    """MLP выдаёт (μ, log σ²); выборка a = tanh(μ + σ ⊙ ε), ε ~ N(0, I)."""

    LOG_STD_MIN = -20.0  # нижняя граница log σ (стабильность)
    LOG_STD_MAX = 2.0  # верхняя граница log σ

    def __init__(self, obs_dim: int, act_dim: int, hidden: Tuple[int, ...],  # размеры входов/выходов
                 low: np.ndarray, high: np.ndarray) -> None:  # границы действия для масштабирования
        super().__init__()  # инициализация nn.Module
        self.backbone = mlp(obs_dim, hidden, 2 * act_dim)  # общий MLP: 2*dim outputs (μ и log σ)
        self.register_buffer("act_scale", torch.as_tensor((high - low) / 2.0, dtype=torch.float32))  # масштаб масштабирования
        self.register_buffer("act_bias", torch.as_tensor((high + low) / 2.0, dtype=torch.float32))  # сдвиг масштабирования

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # прямой проход политики
        """Возвращает (μ, σ) для батча наблюдений."""
        out = self.backbone(obs)  # выход MLP (батч, 2*dim)
        mu, log_std = out.chunk(2, dim=-1)  # делим выход на среднее и логарифм дисперсии
        log_std = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)  # ограничиваем log σ
        return mu, log_std.exp()  # среднее и стандартное отклонение

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # выборка действия
        """Reparameterization trick: ε ~ N(0, I), a_pre = μ + σ ⊙ ε, a = tanh(a_pre). Возвращает (a, log π)."""
        mu, std = self.forward(obs)  # параметры гауссовского распределения
        normal = Normal(mu, std)  # распределение для выбора ε
        eps = normal.rsample()  # ε ~ N(0, 1) (reparameterization, градиент по μ и σ)
        a_pre = mu + std * eps  # неограниченное действие μ + σ ⊙ ε
        action = torch.tanh(a_pre)  # сжатие в (-1, 1)
        log_prob = normal.log_prob(eps) - torch.log(1.0 - action.pow(2) + 1e-6)  # log π(a|s): поправка Якобиана tanh
        log_prob = log_prob.sum(dim=-1, keepdim=True)  # суммирование по измерениям действия
        return action, log_prob  # действие и его логарифм вероятности

    def scale(self, action: torch.Tensor) -> torch.Tensor:  # перевод из (-1,1) в границы среды
        """Линейно масштабирует tanh-выход в [low, high] среды AUV."""
        return self.act_bias + self.act_scale * action  # a_env = bias + scale * a

# --------------------------------------------------------------------------- #
# Двойной critic: две независимые Q-сети (clipped double-Q trick)
# --------------------------------------------------------------------------- #

class TwinCritic(nn.Module):  # Q_φ1 и Q_φ2 оценивают Q(s, a)
    """Два независимых MLP, каждый: (s, a) -> R (скалярная оценка Q для одного агента)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: Tuple[int, ...]) -> None:  # размеры входов/выходов
        super().__init__()  # инициализация nn.Module
        self.q1 = mlp(obs_dim + act_dim, hidden, 1)  # первый Q-критик
        self.q2 = mlp(obs_dim + act_dim, hidden, 1)  # второй Q-критик

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:  # оценка пары (s, a)
        """Возвращает (Q_φ1(s,a), Q_φ2(s,a)) для батча."""
        sa = torch.cat([obs, act], dim=-1)  # конкатенация (s, a) -> вход обоих критиков
        return self.q1(sa), self.q2(sa)  # две независимые оценки Q

    def min_q(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:  # клиппированная double-Q оценка
        """min(Q_φ1, Q_φ2) для снижения переоценки (clipped double-Q trick)."""
        q1, q2 = self.forward(obs, act)  # обе оценки Q
        return torch.min(q1, q2)  # поточечный минимум

# --------------------------------------------------------------------------- #
# Агент SAC: сети, целевая энтропийная функция обновления
# --------------------------------------------------------------------------- #

class SACAgent:  # контейнер сетей и оптимизаторов SAC (политика общая для всех AUV)
    """Политика π_θ, два критика Q_φ1, Q_φ2, их target-копии и обучаемый коэффициент α."""

    def __init__(self, obs_dim: int, act_dim: int, cfg: SACConfig,  # размерности задачи и параметры
                 action_space: Box, device: torch.device) -> None:  # границы действия и устройство
        self.device = device  # устройство обучения
        self.cfg = cfg  # гиперпараметры
        self.policy = GaussianPolicy(obs_dim, act_dim, cfg.hidden,  # текущая политика π_θ
                                     action_space.low, action_space.high).to(device)  # переносим на устройство
        self.critic = TwinCritic(obs_dim, act_dim, cfg.hidden).to(device)  # текущий двойной критик
        self.critic_target = TwinCritic(obs_dim, act_dim, cfg.hidden).to(device)  # target-копия критика
        hard_update(self.critic_target, self.critic)  # синхронизируем target-критик с текущим
        self.opt_policy = torch.optim.Adam(self.policy.parameters(), lr=cfg.lr)  # оптимизатор политики θ
        self.opt_critic = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)  # оптимизатор критиков φ1, φ2
        self.log_alpha = torch.tensor(np.log(1.0), dtype=torch.float32, device=device,  # log α как обучаемый скаляр
                                      requires_grad=True)  # требует градиента
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr=cfg.lr)  # оптимизатор для α
        self.target_entropy = -cfg.target_entropy_scale * act_dim  # целевая энтропия H̄ = -dim(A) (Haarnoja et al., 2018)

    def alpha(self) -> torch.Tensor:  # коэффициент энтропийного бонуса α
        """α = exp(log α), обучаемый в пределах > 0."""
        return self.log_alpha.exp()  # экспонента логарифма

    def update_critic(self, batch: Dict[str, torch.Tensor]) -> float:  # шаг обучения критиков (формулы F3..F6)
        """Критик: MSE на target y = r + γ (1 - d)(min_i Q_tgt(s', a'_tgt) - α log π(a'|s'))."""
        obs, act, rew, next_obs, done = (batch["obs"], batch["act"], batch["rew"],  # распаковка батча: s, a, r
                                         batch["next_obs"], batch["done"])  # s', d
        with torch.no_grad():  # цель обучения не дифференцируема
            a_next, logp_next = self.policy.sample(next_obs)  # a' ~ π_θ(·|s'), log π_θ(a'|s')
            q_tgt = self.critic_target.min_q(next_obs, a_next)  # min(Q_tgt1, Q_tgt2)(s', a')
            y = rew + self.cfg.gamma * (1.0 - done) * (q_tgt - self.alpha() * logp_next)  # целевое значение y (софт-добавка энтропии)
        q1, q2 = self.critic.forward(obs, act)  # текущие оценки Q_φ1, Q_φ2(s, a)
        loss = ((q1 - y).pow(2) + (q2 - y).pow(2)).mean() * 0.5  # MSE обоих критиков против y
        self.opt_critic.zero_grad()  # обнуляем градиенты критиков
        loss.backward()  # градиент по φ1 и φ2
        self.opt_critic.step()  # шаг обновления φ1 и φ2
        soft_update(self.critic_target, self.critic, self.cfg.tau)  # мягкое обновление target-критиков (τ)
        return float(loss.item())  # возвращаем значение потерь для логов

    def update_actor(self, batch: Dict[str, torch.Tensor]) -> float:  # шаг обучения политики (формулы F7..F9)
        """Политика: J(θ) = E[ α log π_θ(a'|s) - min_i Q_φi(s, a') ], a' = tanh(μ + σ ⊙ ε)."""
        obs = batch["obs"]  # наблюдения батча
        act, logp = self.policy.sample(obs)  # a' и log π_θ(a'|s) с reparameterization
        q_min = self.critic.min_q(obs, act)  # min(Q_φ1, Q_φ2)(s, a')
        loss = (self.alpha().detach() * logp - q_min).mean()  # J(θ) с α без градиента по α
        self.opt_policy.zero_grad()  # обнуляем градиенты политики
        loss.backward()  # градиент по θ
        self.opt_policy.step()  # шаг обновления θ
        return float(loss.item())  # возвращаем значение функции потерь

    def update_alpha(self, batch: Dict[str, torch.Tensor]) -> float:  # шаг обучения коэффициента α (формулы F10..F11)
        """α: J(α) = E[ -α (log π_θ(a'|s) + H̄) ], градиент по log α."""
        obs = batch["obs"]  # наблюдения батча
        with torch.no_grad():  # действие считается без градиентов к политике
            _, logp = self.policy.sample(obs)  # log π_θ(a'|s)
        loss = -(self.log_alpha * (logp + self.target_entropy)).mean()  # функция потерь J(α) через log α
        self.opt_alpha.zero_grad()  # обнуляем градиент α
        loss.backward()  # градиент по log α
        self.opt_alpha.step()  # шаг обновления α
        return float(loss.item())  # возвращаем потери для логов

    def act(self, obs: np.ndarray, deterministic: bool = False) -> np.ndarray:  # выбор действия для исполнения
        """Действие команды для среды: tanh-выход политики (детерминированно — через μ), масштабированный в границы."""
        with torch.no_grad():  # исполнение без градиентов
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)  # (N, obs_dim) -> тензор
            if deterministic:  # для оценки политики
                mu, _ = self.policy.forward(obs_t)  # среднее распределения μ
                action = torch.tanh(mu)  # детерминированное действие tanh(μ)
            else:  # для сбора опыта
                action, _ = self.policy.sample(obs_t)  # стохастическая выборка a = tanh(μ + σ ⊙ ε)
            return self.policy.scale(action).cpu().numpy()  # масштабируем в границы среды и переводим в numpy


# --------------------------------------------------------------------------- #
# Цикл обучения SAC для команды AUV
# --------------------------------------------------------------------------- #

def train_sac(env: EnvAdapter, cfg: SACConfig, device: torch.device,  # среда, параметры, устройство
              seed: int = 0, episodes: int = 100, out_dir: str = "runs") -> Dict[str, object]:  # сид, бюджет, каталог логов
    """Собирает опыт командой AUV в общий буфер и обучает общую политику SAC (CTDE)."""
    set_seed(seed)  # фиксируем сиды
    n_agents = env.n_agents  # число агентов в команде
    obs_sample = env.reset()  # пробный сброс для размерностей
    obs_dim = obs_sample.shape[1]  # размерность наблюдения
    act_dim = env.action_space.shape[0]  # размерность действия одного агента
    agent = SACAgent(obs_dim, act_dim, cfg, env.action_space, device)  # создаём SAC-агента (общие сети)
    buffer = ReplayBuffer(cfg.buffer_size, obs_dim, act_dim, n_agents, device)  # общий буфер переходов команды
    returns_history = []  # история суммарных наград команды по эпизодам (логи)
    losses = {"critic": [], "actor": [], "alpha": []}  # история функций потерь для логов
    for episode in range(episodes):  # внешний цикл по эпизодам
        obs = env.reset()  # начальные наблюдения команды (N, obs_dim)
        episode_return = np.zeros(n_agents, dtype=np.float32)  # накопленная награда каждого агента
        for step in range(env.max_steps if hasattr(env, "max_steps") else 10_000):  # цикл по шагам эпизода
            actions = agent.act(obs, deterministic=False)  # стохастические действия команды для сбора опыта
            next_obs, rewards, dones, _ = env.step(actions)  # шаг среды Webots/MATLAB/Mock
            buffer.add(obs, actions, rewards, next_obs, dones)  # сохраняем переходы всех агентов в общий буфер
            episode_return += rewards  # накапливаем награды
            obs = next_obs  # следующее наблюдение становится текущим
            if len(buffer) >= cfg.batch_size:  # достаточно опыта для обучения
                for _ in range(cfg.updates_per_step):  # число градиентных шагов на шаг среды
                    batch = buffer.sample(cfg.batch_size)  # случайный мини-батч переходов
                    losses["critic"].append(agent.update_critic(batch))  # обновление критиков φ1, φ2
                    losses["actor"].append(agent.update_actor(batch))  # обновление политики θ
                    losses["alpha"].append(agent.update_alpha(batch))  # обновление коэффициента α
            if bool(np.all(dones)):  # эпизод завершён для всей команды
                break  # выходим из внутреннего цикла
        returns_history.append(float(np.mean(episode_return)))  # средняя награда агента за эпизод
    metrics = {"episode_return_mean": float(np.mean(returns_history)) if returns_history else 0.0,  # средняя награда
               "episode_return_last10": float(np.mean(returns_history[-10:])) if returns_history else 0.0,  # последние 10
               "critic_loss_last": losses["critic"][-1] if losses["critic"] else 0.0,  # последний loss критика
               "actor_loss_last": losses["actor"][-1] if losses["actor"] else 0.0,  # последний loss политики
               "alpha_last": float(agent.alpha().item()),  # финальный коэффициент α
               "episodes": episodes, "buffer_size": cfg.buffer_size}  # метаданные обучения
    summary_path = save_run_summary(out_dir, "SAC", seed, metrics, cfg.__dict__)  # сохраняем сводку запуска
    metrics["summary_path"] = summary_path  # добавляем путь к сводке
    return {"metrics": metrics, "agent": agent}  # возвращаем метрики и обученного агента


# --------------------------------------------------------------------------- #
# Точка входа CLI: python -m auv_marl.sac --env mock --episodes 50
# --------------------------------------------------------------------------- #

def build_argparser() -> argparse.ArgumentParser:  # парсер аргументов SAC
    """Общие аргументы среды + гиперпараметры SAC."""
    parser = argparse.ArgumentParser(description="SAC для команды AUV (один файл — один метод)")  # создаём парсер
    add_common_args(parser)  # общие аргументы среды/сида/выходов
    add_method_args(parser)  # общие гиперпараметры обучения (lr, gamma, batch, buffer, hidden, tau)
    parser.add_argument("--target-entropy-scale", type=float, default=1.0,  # целевая энтропия H̄ = -scale*dim(A)
                        help="Множитель целевой энтропии SAC")  # подсказка
    parser.add_argument("--updates-per-step", type=int, default=1,  # число градиентных шагов на шаг среды
                        help="Градиентных обновлений на один шаг среды")  # подсказка
    return parser  # парсер аргументов


def parse_sac_config(args: argparse.Namespace) -> SACConfig:  # перенос аргументов CLI в SACConfig
    """Собирает SACConfig из argparse."""
    return SACConfig(gamma=args.gamma, lr=args.lr, tau=args.tau,  # дисконт, скорость обучения, tau
                     batch_size=args.batch_size, buffer_size=args.buffer_size,  # батч и буфер
                     hidden=tuple(args.hidden),  # ширины скрытых слоёв
                     target_entropy_scale=args.target_entropy_scale,  # множитель H̄
                     updates_per_step=args.updates_per_step)  # обновлений на шаг


def main(argv: list[str] | None = None) -> None:  # главная функция CLI
    """Запуск обучения SAC из командной строки."""
    args = build_argparser().parse_args(argv)  # разбираем аргументы
    config = load_config(args.config)  # читаем JSON-конфиг среды, если указан
    device = resolve_device(args.device)  # выбираем устройство обучения
    env = make_env(args, config)  # создаём адаптер среды (Mock/Webots/MATLAB)
    try:  # обучение с гарантированным закрытием среды
        cfg = parse_sac_config(args)  # гиперпараметры SAC
        result = train_sac(env, cfg, device, seed=args.seed, episodes=args.episodes,  # запускаем обучение
                           out_dir=args.out_dir)  # каталог сводки
        print(result["metrics"])  # печатаем метрики запуска
        if args.checkpoint:  # если запрошен чекпоинт
            save_checkpoint(args.checkpoint, {"policy": result["agent"].policy.state_dict(),  # веса политики
                                              "critic": result["agent"].critic.state_dict(),  # веса критиков
                                              "log_alpha": result["agent"].log_alpha.item()})  # коэффициент α
    finally:  # всегда закрываем симулятор
        env.close()  # освобождаем ресурсы Webots/MATLAB


if __name__ == "__main__":  # запуск модуля как скрипта
    main()  # вызываем точку входа


# -*- coding: utf-8 -*-
# =============================================================================
# auv_marl/core.py — общее ядро репозитория MARL для AUV.
# Ни один метод обучения здесь не реализован; файл содержит только:
#   * сиды, конфигурация, сохранение метрик;
#   * адаптеры среды: Mock, Webots, MATLAB (matlabengine);
#   * сетевые примитивы (MLP, ортогональная инициализация);
#   * нормировка наблюдений (RunningMeanStd);
#   * общий разбор аргументов командной строки.
# Правило репозитория: один файл — один метод обучения.
# =============================================================================

from __future__ import annotations  # отложенные аннотации типов

import argparse  # разбор аргументов командной строки
import importlib  # динамический импорт модулей контроллеров/сред
import json  # чтение/запись JSON
import os  # атомарная замена файлов (os.replace)
import random  # сид стандартной библиотеки
import subprocess  # запуск консоли webots.exe
import tempfile  # временные файлы обмена с контроллером Webots
import time  # ожидание файлов наблюдений и таймауты
from pathlib import Path  # работа с путями
from typing import Any, Dict, List, Optional, Sequence, Tuple  # типы

import numpy as np  # численные массивы для сред и буферов
import torch  # нейросети и автодифференцирование
import torch.nn as nn  # модули нейросетей


# --------------------------------------------------------------------------- #
# Воспроизводимость и конфигурация
# --------------------------------------------------------------------------- #

def set_seed(seed: int) -> None:  # единая точка установки сидов
    """Фиксирует сиды Python, NumPy и PyTorch для воспроизводимости."""
    random.seed(seed)  # сид стандартной библиотеки
    np.random.seed(seed)  # сид NumPy
    torch.manual_seed(seed)  # сид CPU-генератора PyTorch
    if torch.cuda.is_available():  # если доступна CUDA
        torch.cuda.manual_seed_all(seed)  # сид всех CUDA-генераторов


def resolve_device(name: Optional[str] = None) -> torch.device:  # выбор устройства
    """Возвращает torch.device по строке 'cpu'/'cuda' или автоопределению."""
    if name is None:  # устройство не задано явно
        name = "cuda" if torch.cuda.is_available() else "cpu"  # автоопределение
    return torch.device(name)  # обёртка строки в torch.device


def load_config(path: Optional[str]) -> Dict[str, Any]:  # чтение JSON-конфига
    """Читает JSON-конфиг среды/эксперимента; без файла возвращает пустой dict."""
    if not path:  # конфиг не передан
        return {}  # пустая конфигурация
    with open(path, "r", encoding="utf-8") as fh:  # открываем файл в UTF-8
        return json.load(fh)  # парсим JSON в словарь


def save_json(path: str, payload: Any) -> None:  # запись метрик/конфига
    """Сохраняет JSON-полезную нагрузку, создавая каталоги при необходимости."""
    target = Path(path)  # путь как объект Path
    target.parent.mkdir(parents=True, exist_ok=True)  # создаём родительские каталоги
    with open(target, "w", encoding="utf-8") as fh:  # открываем файл на запись
        json.dump(payload, fh, ensure_ascii=False, indent=2)  # сохраняем с отступами


def save_run_summary(out_dir: str, algo: str, seed: int,  # сводка запуска алгоритма
                     metrics: Dict[str, Any], config: Dict[str, Any]) -> str:  # метрики и конфиг
    """Сохраняет runs/<algo>/seed_<seed>/summary.json и возвращает путь к нему."""
    path = Path(out_dir) / algo.lower() / f"seed_{seed}" / "summary.json"  # путь сводки
    save_json(str(path), {"algo": algo, "seed": seed,  # метаданные запуска
                          "metrics": metrics, "config": config})  # метрики и конфиг
    return str(path)  # путь сохранённого файла


# --------------------------------------------------------------------------- #
# Пространства и конвертация в тензоры
# --------------------------------------------------------------------------- #

class Box:  # облегчённая замена gymnasium.spaces.Box (зависимость только numpy)
    """Непрерывное ограниченное пространство: границы и метод sample()."""

    def __init__(self, low: Sequence[float], high: Sequence[float],  # границы пространства
                 shape: Optional[Tuple[int, ...]] = None) -> None:  # явная форма (опционально)
        self.low = np.broadcast_to(np.asarray(low, dtype=np.float32),  # нижние границы
                                   shape or np.shape(low)).copy()  # приводим к нужной форме
        self.high = np.broadcast_to(np.asarray(high, dtype=np.float32),  # верхние границы
                                    shape or np.shape(high)).copy()  # приводим к нужной форме
        self.shape = self.low.shape  # итоговая форма

    def sample(self, rng: Optional[np.random.Generator] = None) -> np.ndarray:  # случайная точка
        """Равномерная выборка внутри [low, high]."""
        rng = rng or np.random  # генератор по умолчанию — глобальный numpy
        return rng.uniform(self.low, self.high, size=self.shape).astype(np.float32)  # выборка


def torchify(x: Any, device: torch.device) -> torch.Tensor:  # перевод массива в тензор
    """Преобразует numpy/list/scalar в float32-тензор на заданном устройстве."""
    if isinstance(x, torch.Tensor):  # уже тензор
        return x.to(device=device, dtype=torch.float32)  # переносим и приводим тип
    return torch.as_tensor(np.asarray(x, dtype=np.float32),  # прочие типы -> массив -> тензор
                           device=device)  # сразу на нужном устройстве

# --------------------------------------------------------------------------- #
# Сетевые примитивы
# --------------------------------------------------------------------------- #

_ACTIVATIONS: Dict[str, Any] = {  # словарь допустимых активаций по имени
    "relu": nn.ReLU,  # выпрямитель
    "tanh": nn.Tanh,  # гиперболический тангенс
    "elu": nn.ELU,  # экспоненциальная линейная активация
    "gelu": nn.GELU,  # гауссова активация
}  # конец словаря


def mlp(in_dim: int, hidden: Sequence[int], out_dim: int,  # конструктор многослойного перцептрона
        activation: str = "relu",  # функция активации скрытых слоёв
        out_activation: Optional[str] = None) -> nn.Module:  # активация выходного слоя (или None)
    """Создаёт MLP: Linear -> активация на каждом скрытом слое; выход — Linear (+ опц. активация)."""
    act_cls = _ACTIVATIONS[activation.lower()]  # класс активации по имени
    layers: List[nn.Module] = []  # список слоёв собираемой сети
    last = in_dim  # размерность предыдущего слоя
    for width in hidden:  # перебор ширин скрытых слоёв
        layers.append(nn.Linear(last, width))  # линейный слой last -> width
        layers.append(act_cls())  # нелинейность после него
        last = width  # следующая размерность входа
    layers.append(nn.Linear(last, out_dim))  # выходной линейный слой
    if out_activation is not None:  # если задана активация выхода
        layers.append(_ACTIVATIONS[out_activation.lower()]())  # добавляем её
    return nn.Sequential(*layers)  # собираем в последовательную модель


def orthogonal_init(module: nn.Module, gain: float = 2.0 ** 0.5) -> nn.Module:  # ортогональная инициализация
    """Ортогональная инициализация Linear-слоёв (как в MAPPO/MADDPG): W ~ Ort(gain), b = 0."""
    for layer in module.modules():  # обходим все подмодули
        if isinstance(layer, nn.Linear):  # только линейные слои
            nn.init.orthogonal_(layer.weight, gain=gain)  # ортогональная матрица весов
            nn.init.constant_(layer.bias, 0.0)  # нулевой вектор смещений
    return module  # возвращаем тот же модуль для цепочек вызовов


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:  # экспоненциальное усреднение весов
    """theta_target <- tau * theta_source + (1 - tau) * theta_target для каждого параметра."""
    with torch.no_grad():  # обновление без градиентов
        for p_tgt, p_src in zip(target.parameters(), source.parameters()):  # парами параметров
            p_tgt.data.mul_(1.0 - tau).add_(p_src.data, alpha=tau)  # взвешенное обновление на месте


def hard_update(target: nn.Module, source: nn.Module) -> None:  # полное копирование весов
    """theta_target <- theta_source (используется при инициализации target-сетей)."""
    with torch.no_grad():  # копирование без градиентов
        for p_tgt, p_src in zip(target.parameters(), source.parameters()):  # парами параметров
            p_tgt.data.copy_(p_src.data)  # копируем значения

# --------------------------------------------------------------------------- #
# Нормировка наблюдений
# --------------------------------------------------------------------------- #

class RunningMeanStd:  # онлайн-оценка среднего и дисперсии (для нормализации входов)
    """Потоковый расчёт mean/var по алгоритму Уэлфорда с поправкой на сдвиг средних."""

    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-4) -> None:  # форма потока данных
        self.mean = np.zeros(shape, dtype=np.float64)  # накопленное среднее
        self.var = np.ones(shape, dtype=np.float64)  # накопленная дисперсия
        self.count = epsilon  # счётчик наблюдений (сглаженный начальный)
        self.epsilon = epsilon  # стабилизирующая константа

    def update(self, batch: np.ndarray) -> None:  # подпитка новыми данными
        """Обновляет mean/var по батчу (формула параллельного объединения оценок Уэлфорда)."""
        batch_mean = np.mean(batch, axis=0)  # среднее батча по каждому измерению
        batch_var = np.var(batch, axis=0)  # дисперсия батча по каждому измерению
        batch_count = batch.shape[0]  # число элементов в батче
        delta = batch_mean - self.mean  # разница средних
        tot = self.count + batch_count  # суммарный счётчик наблюдений
        new_mean = self.mean + delta * batch_count / tot  # обновлённое среднее
        m2 = self.var * self.count + batch_var * batch_count  # сумма квадратов отклонений
        self.mean = new_mean  # сохраняем среднее
        self.var = m2 / tot + delta ** 2 * self.count * batch_count / tot ** 2  # обновлённая дисперсия
        self.count = tot  # обновляем счётчик


def normalize_obs(obs: np.ndarray, rms: RunningMeanStd) -> np.ndarray:  # нормализация наблюдения
    """(obs - mean) / sqrt(var + eps), обрезанная до диапазона [-10, 10]."""
    return np.clip((obs - rms.mean) / np.sqrt(rms.var + 1e-8), -10.0, 10.0).astype(np.float32)  # нормализуем


# --------------------------------------------------------------------------- #
# Адаптеры среды
# --------------------------------------------------------------------------- #

class EnvAdapter:  # единый интерфейс среды для всех методов обучения
    """Обёртка среды: reset() -> obs, step(actions) -> (obs, rewards, dones, info), spaces."""

    n_agents: int  # число AUV в команде

    def reset(self) -> np.ndarray:  # сброс эпизода
        """Возвращает начальные наблюдения формы (n_agents, obs_dim)."""
        raise NotImplementedError  # реализуется конкретным адаптером

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:  # шаг среды
        """Возвращает (obs[n_agents, obs_dim], rewards[n_agents], dones[n_agents], info)."""
        raise NotImplementedError  # реализуется конкретным адаптером

    def close(self) -> None:  # освобождение ресурсов симулятора
        """Закрывает симулятор; по умолчанию ничего не делает."""
        pass  # необязательный метод

class MockAUVEnv(EnvAdapter):  # синтетическая среда для дымового теста (без Webots/MATLAB)
    """Команда AUV в кольцевом течении: наблюдения и награды детерминированы сидом."""

    def __init__(self, n_agents: int = 3,  # число агентов в тестовой команде
                 obs_dim: int = 12,  # размерность наблюдения одного агента
                 action_dim: int = 3,  # размерность действия одного агента
                 max_steps: int = 100,  # длина эпизода
                 seed: int = 0) -> None:  # сид генератора среды
        self.n_agents = n_agents  # сохраняем число агентов
        self.max_steps = max_steps  # сохраняем горизонт эпизода
        self.rng = np.random.default_rng(seed)  # независимый генератор среды
        self.action_dim = action_dim  # сохраняем размерность действия
        self.obs_dim = obs_dim  # сохраняем размерность наблюдения
        low = np.array([-1.0, -0.6, -1.0], dtype=np.float32)  # минимумы действия (ω, u, ψ̇)
        high = np.array([1.0, 0.6, 1.0], dtype=np.float32)  # максимумы действия
        self.action_space = Box(low, high, shape=(action_dim,))  # пространство действия одного агента
        self.obs_space = Box(-np.inf, np.inf, shape=(obs_dim,))  # пространство наблюдения одного агента
        self._state: Optional[np.ndarray] = None  # текущее состояние среды (позиции всех AUV)
        self._t = 0  # текущий шаг эпизода

    def reset(self) -> np.ndarray:  # сброс эпизода
        """Случайные начальные позиции агентов; наблюдения строятся из состояния."""
        self._state = self.rng.uniform(-1.0, 1.0, (self.n_agents, 3)).astype(np.float32)  # позиции (x, y, z)
        self._t = 0  # обнуляем шаг эпизода
        return self._obs()  # возвращаем начальные наблюдения

    def _obs(self) -> np.ndarray:  # сборка наблюдений команды
        """Наблюдение агента i: 3 координаты + расстояния до остальных агентов + шум."""
        pos = self._state  # позиции всех агентов
        rel = pos[:, None, :] - pos[None, :, :]  # разности позиций (i, j, :)
        dists = np.linalg.norm(rel, axis=-1)  # матрица расстояний (i, j)
        rows = []  # список наблюдений агентов
        for i in range(self.n_agents):  # по каждому агенту
            others = np.delete(dists[i], i).astype(np.float32)  # расстояния до остальных агентов
            obs_i = np.concatenate([pos[i], others])  # координаты + расстояния
            obs_i = np.pad(obs_i, (0, max(0, self.obs_dim - obs_i.size)))[: self.obs_dim]  # до obs_dim
            obs_i = obs_i + self.rng.normal(0.0, 0.01, self.obs_dim).astype(np.float32)  # небольшой шум
            rows.append(obs_i)  # добавляем наблюдение агента
        return np.stack(rows).astype(np.float32)  # (n_agents, obs_dim)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:  # шаг среды
        """Применяет действия: смещение по курсу/скорости; награда = продвижение к цели минус энергозатраты."""
        actions = np.asarray(actions, dtype=np.float32).reshape(self.n_agents, self.action_dim)  # (n_agents, action_dim)
        actions = np.clip(actions, self.action_space.low, self.action_space.high)  # ограничиваем границами действия
        self._t += 1  # инкремент шага эпизода
        dt = 0.1  # шаг интегрирования, с
        prev = self._state.copy()  # позиции до шага (для расчёта продвижения)
        self._state[:, 0] += dt * actions[:, 1] * np.cos(actions[:, 2])  # смещение по x от хода и курса
        self._state[:, 1] += dt * actions[:, 1] * np.sin(actions[:, 2])  # смещение по y от хода и курса
        self._state[:, 2] += dt * actions[:, 0] * 0.5  # смещение по z от вертикального управления
        target = np.zeros((self.n_agents, 3), dtype=np.float32)  # общая цель в начале координат
        dist_before = np.linalg.norm(prev - target, axis=1)  # расстояние до цели до шага
        dist_after = np.linalg.norm(self._state - target, axis=1)  # расстояние до цели после шага
        rewards = (dist_before - dist_after) - 0.01 * np.sum(actions ** 2, axis=1)  # продвижение минус энергия
        dones = np.full(self.n_agents, self._t >= self.max_steps, dtype=bool)  # флаг завершения эпизода
        info = {"t": self._t}  # информационный словарь шага
        return self._obs(), rewards.astype(np.float32), dones, info  # результаты шага

class WebotsEnv(EnvAdapter):  # адаптер Webots: MARL-метод снаружи, физика внутри контроллера Webots
    """Связь с SupervisedController через временные JSON-файлы и процесс консоли webots.exe."""

    def __init__(self, webots_exe: str,  # путь к webots.exe
                 world: str,  # путь к .wbt-миру с командой AUV
                 controller_cls: str,  # 'пакет.модуль:Класс' контроллера-моста
                 n_agents: int,  # число AUV в мире
                 obs_dim: int,  # размерность наблюдения одного агента
                 action_low: Sequence[float],  # нижние границы действия (измерения одного AUV)
                 action_high: Sequence[float],  # верхние границы действия
                 timeout: float = 120.0,  # таймаут ожидания файла наблюдений, с
                 seed: int = 0) -> None:  # сид для имён временных файлов
        self.n_agents = n_agents  # число агентов
        self.action_space = Box(action_low, action_high, shape=np.shape(action_low))  # пространство действия
        self.obs_space = Box(-np.inf, np.inf, shape=(obs_dim,))  # пространство наблюдения
        self._launch = [webots_exe, "--mode=fast", "--batch", "--minimize",  # команда запуска консоли Webots
                        "--stdout", "--stderr", world]  # мир и режим без GUI
        self._cmd_file = Path(tempfile.gettempdir()) / f"auv_marl_cmd_{seed}.json"  # файл команд контроллеру
        self._obs_file = Path(tempfile.gettempdir()) / f"auv_marl_obs_{seed}.json"  # файл наблюдений от контроллера
        self._cmd_file.unlink(missing_ok=True)  # удаляем старый файл команд
        self._obs_file.unlink(missing_ok=True)  # удаляем старый файл наблюдений
        self._timeout = timeout  # таймаут ожидания
        self._proc: Optional[Any] = None  # процесс консоли Webots
        module_name, cls_name = controller_cls.split(":")  # разбор ссылки на контроллер
        module = importlib.import_module(module_name)  # импорт модуля контроллера
        self._controller = getattr(module, cls_name)(cmd_file=str(self._cmd_file),  # создаём контроллер-мост
                                                      obs_file=str(self._obs_file), n_agents=n_agents)  # он открывает интерфейсы AUV

    def _start(self) -> None:  # запуск консоли Webots
        """Запускает webots.exe в пакетном режиме (один раз за жизнь адаптера)."""
        if self._proc is None:  # ещё не запущен
            self._proc = subprocess.Popen(self._launch, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # старт процесса

    def _write_cmd(self, payload: Dict[str, Any]) -> None:  # запись команды контроллеру
        """Атомарная запись JSON-команды (запись во временный файл + переименование)."""
        tmp = self._cmd_file.with_suffix(".tmp")  # временный файл для атомарной записи
        tmp.write_text(json.dumps(payload), encoding="utf-8")  # пишем JSON-команду
        os.replace(tmp, self._cmd_file)  # атомарно заменяем файл команд

    def _read_obs(self) -> Dict[str, Any]:  # чтение наблюдений от контроллера
        """Ждёт появления свежего файла наблюдений и разбирает его JSON."""
        deadline = time.time() + self._timeout  # момент истечения таймаута
        while time.time() < deadline:  # ждём в пределах таймаута
            if self._obs_file.exists():  # файл наблюдений появился
                data = json.loads(self._obs_file.read_text(encoding="utf-8"))  # читаем JSON
                self._obs_file.unlink(missing_ok=True)  # удаляем обработанный файл наблюдений
                return data  # возвращаем разобранные данные
            time.sleep(0.005)  # короткая пауза между опросами
        raise TimeoutError("Webots controller did not produce an observation file in time")  # таймаут

    def _unpack(self, data: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:  # разбор ответа
        """Преобразует ответ контроллера (obs, rewards, dones) в numpy-массивы команды."""
        obs = np.stack([self._controller.feature_vector(i + 1) for i in range(self.n_agents)], axis=0)  # (N, obs_dim)
        obs = np.asarray(data["obs"], dtype=np.float32)[: self.n_agents] if "obs" in data else obs  # obs из файла, если есть
        rewards = np.asarray(data.get("rewards", [0.0] * self.n_agents), dtype=np.float32)  # награды агентов
        dones = np.asarray(data.get("dones", [data.get("done", False)] * self.n_agents), dtype=bool)  # флаги завершения
        return obs, rewards, dones, data.get("info", {})  # результат шага

    def reset(self) -> np.ndarray:  # сброс эпизода в Webots
        """Запускает симулятор и запрашивает у контроллера начальный шаг (reset)."""
        self._start()  # стартуем Webots при необходимости
        self._write_cmd({"cmd": "reset", "n_agents": self.n_agents})  # просим контроллер сбросить мир
        obs, _, _, _ = self._unpack(self._read_obs())  # читаем наблюдения после сброса
        return obs  # (n_agents, obs_dim)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:  # шаг Webots
        """Передаёт действия (уже в границах [low, high]) контроллеру и получает результат шага."""
        actions = np.asarray(actions, dtype=np.float32).reshape(self.n_agents, -1)  # (N, action_dim)
        clipped = np.clip(actions, self.action_space.low, self.action_space.high)  # ограничиваем физическими границами (методы выдают действия в этих границах)
        self._write_cmd({"cmd": "step", "actions": clipped.tolist()})  # отправляем действия контроллеру
        obs, rewards, dones, info = self._unpack(self._read_obs())  # читаем ответ контроллера
        return obs, rewards, dones, info  # результаты шага

    def close(self) -> None:  # остановка Webots и очистка файлов
        """Просит контроллер завершиться, гасит процесс и удаляет временные файлы."""
        try:  # завершение контроллера может упасть, если процесс уже закрыт
            self._write_cmd({"cmd": "finish"})  # контроллер завершает эпизод и выходит
        except OSError:  # файл уже недоступен
            pass  # игнорируем
        if self._proc is not None:  # процесс был запущен
            self._proc.terminate()  # мягко завершаем процесс
            try:  # ждём завершения процесса
                self._proc.wait(timeout=10.0)  # ожидание с ограничением
            except subprocess.TimeoutExpired:  # не завершился мягко
                self._proc.kill()  # принудительно убиваем
        self._cmd_file.unlink(missing_ok=True)  # удаляем файл команд
        self._obs_file.unlink(missing_ok=True)  # удаляем файл наблюдений

class MatlabEnv(EnvAdapter):  # адаптер MATLAB через matlab.engine (Python API MATLAB)
    """Вызывает MATLAB-функции сброса/шага среды AUV через движок matlab.engine."""

    def __init__(self, n_agents: int,  # число AUV в модели MATLAB
                 obs_dim: int,  # размерность наблюдения одного агента
                 action_low: Sequence[float],  # нижние границы действия
                 action_high: Sequence[float],  # верхние границы действия
                 reset_fn: str = "auv_reset",  # имя MATLAB-функции сброса эпизода
                 step_fn: str = "auv_step",  # имя MATLAB-функции шага среды
                 matlab_dir: Optional[str] = None,  # каталог с .m-файлами (добавляется в path)
                 timeout: float = 120.0,  # таймаут MATLAB-вызовов, с
                 seed: int = 0) -> None:  # сид эксперимента (передаётся в reset при наличии)
        self.n_agents = n_agents  # число агентов
        self.action_space = Box(action_low, action_high, shape=np.shape(action_low))  # пространство действия
        self.obs_space = Box(-np.inf, np.inf, shape=(obs_dim,))  # пространство наблюдения
        self.reset_fn = reset_fn  # имя функции сброса
        self.step_fn = step_fn  # имя функции шага
        self.timeout = timeout  # таймаут вызовов
        self._matlab_dir = matlab_dir  # каталог MATLAB-кода
        self._eng: Optional[Any] = None  # объект движка MATLAB (стартует лениво)
        self._seed = seed  # сид для передачи в среду MATLAB

    def _engine(self) -> Any:  # ленивое создание движка MATLAB
        """Поднимает общий движок MATLAB (shared session) при первом обращении."""
        if self._eng is None:  # движок ещё не создан
            import matlab.engine  # импорт Python API MATLAB (matlabengine)
            self._eng = matlab.engine.connect_matlab() or matlab.engine.start_matlab("-nodesktop")  # подключаемся к общей сессии или стартуем
            if self._matlab_dir:  # задан каталог .m-файлов
                self._eng.addpath(self._matlab_dir, nargout=0)  # добавляем его в путь MATLAB
        return self._eng  # возвращаем движок

    def reset(self) -> np.ndarray:  # сброс эпизода в MATLAB
        """Вызывает reset_fn(n_agents, seed, nargout=1) и ждёт матрицу наблюдений N x obs_dim."""
        eng = self._engine()  # получаем движок
        fn = getattr(eng, self.reset_fn)  # MATLAB-функция сброса
        obs = fn(float(self.n_agents), float(self._seed), nargout=1)  # вызов функции сброса
        return np.asarray(obs, dtype=np.float32).reshape(self.n_agents, -1)  # к массиву (n_agents, obs_dim)

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:  # шаг в MATLAB
        """Вызывает step_fn(actions, nargout=4) -> (obs, rewards, dones, info) в MATLAB."""
        eng = self._engine()  # получаем движок
        fn = getattr(eng, self.step_fn)  # MATLAB-функция шага
        actions = np.asarray(actions, dtype=np.float32).reshape(self.n_agents, -1)  # (n_agents, action_dim)
        actions = np.clip(actions, self.action_space.low, self.action_space.high)  # ограничиваем физическими границами
        out = fn(actions.tolist(), nargout=4)  # вызов MATLAB-шага
        obs, rewards, dones, info = out  # распаковываем четыре результата
        obs = np.asarray(obs, dtype=np.float32).reshape(self.n_agents, -1)  # наблюдения команды
        rewards = np.asarray(rewards, dtype=np.float32).reshape(-1)  # награды агентов
        dones = np.asarray(dones, dtype=bool).reshape(-1)  # флаги завершения
        info = dict(info) if isinstance(info, dict) else {"raw": info}  # информационный словарь
        return obs, rewards, dones, info  # результаты шага

    def close(self) -> None:  # завершение MATLAB-сессии
        """Закрывает движок MATLAB, поднятый этим адаптером."""
        if self._eng is not None:  # движок был создан
            try:  # завершение сессии MATLAB
                self._eng.quit()  # закрываем движок
            except Exception:  # сессия могла быть общей и уже закрытой
                pass  # игнорируем
            self._eng = None  # забываем движок

# --------------------------------------------------------------------------- #
# Фабрика среды и общие аргументы CLI
# --------------------------------------------------------------------------- #

def make_env(args: argparse.Namespace, config: Dict[str, Any]) -> EnvAdapter:  # выбор адаптера среды по args.env
    """Создаёт Mock/Webots/MATLAB-адаптер из аргументов CLI и JSON-конфига среды."""
    env_kind = args.env.lower()  # тип среды из CLI
    if env_kind == "mock":  # синтетическая среда для дымового теста
        return MockAUVEnv(n_agents=args.n_agents, obs_dim=args.obs_dim, action_dim=args.action_dim,  # параметры среды
                          max_steps=args.max_steps, seed=args.seed)  # горизонт и сид
    if env_kind == "webots":  # реальная среда Webots
        try:  # обязательные поля конфига среды Webots
            return WebotsEnv(webots_exe=config["webots_exe"], world=config["world"],  # путь и мир
                             controller_cls=config["controller_cls"],  # ссылка на контроллер-мост
                             n_agents=args.n_agents, obs_dim=args.obs_dim,  # размеры задачи
                             action_low=config.get("action_low", [-1.0, -0.6, -1.0]),  # границы действия
                             action_high=config.get("action_high", [1.0, 0.6, 1.0]),  # границы действия
                             timeout=config.get("timeout", 120.0), seed=args.seed)  # таймаут и сид имён файлов
        except KeyError as exc:  # не хватает поля в конфиге
            raise SystemExit(f"Webots config missing key {exc}; see docs/01_INSTRUCTIONS.md") from exc  # понятная ошибка
    if env_kind == "matlab":  # реальная среда MATLAB
        return MatlabEnv(n_agents=args.n_agents, obs_dim=args.obs_dim,  # размеры задачи
                         action_low=config.get("action_low", [-1.0, -0.6, -1.0]),  # границы действия
                         action_high=config.get("action_high", [1.0, 0.6, 1.0]),  # границы действия
                         reset_fn=config.get("reset_fn", "auv_reset"),  # MATLAB-функция сброса
                         step_fn=config.get("step_fn", "auv_step"),  # MATLAB-функция шага
                         matlab_dir=config.get("matlab_dir"),  # каталог .m-файлов
                         timeout=config.get("timeout", 120.0), seed=args.seed)  # таймаут и сид
    raise ValueError(f"Unknown --env '{args.env}'; expected mock|webots|matlab")  # неизвестный тип среды


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:  # общие аргументы CLI всех методов
    """Добавляет аргументы среды, сида и сохранения результатов, общие для всех методов."""
    parser.add_argument("--env", type=str, default="mock", choices=["mock", "webots", "matlab"],  # тип среды
                        help="Симулятор AUV: mock (дымовой тест), webots или matlab")  # подсказка
    parser.add_argument("--config", type=str, default=None,  # путь к JSON-конфигу среды
                        help="JSON с параметрами среды (пути Webots, имена MATLAB-функций)")  # подсказка
    parser.add_argument("--seed", type=int, default=0, help="Сид эксперимента")  # воспроизводимость
    parser.add_argument("--episodes", type=int, default=100, help="Число эпизодов обучения")  # бюджет обучения
    parser.add_argument("--max-steps", type=int, default=100, help="Горизонт эпизода")  # длина эпизода
    parser.add_argument("--n-agents", type=int, default=3, help="Число AUV в команде")  # размер команды
    parser.add_argument("--obs-dim", type=int, default=12, help="Размерность наблюдения одного AUV")  # размерность obs
    parser.add_argument("--action-dim", type=int, default=3, help="Размерность действия одного AUV")  # размерность action
    parser.add_argument("--out-dir", type=str, default="runs", help="Каталог для метрик и сводок запусков")  # выход
    parser.add_argument("--device", type=str, default=None, help="cpu|cuda (по умолчанию автоопределение)")  # устройство
    return parser  # парсер с добавленными аргументами


def add_method_args(parser: argparse.ArgumentParser, lr: float = 3e-4, gamma: float = 0.99,  # аргументы гиперпараметров метода
                    batch_size: int = 256, buffer_size: int = 100000,  # значения по умолчанию (метод может переопределить)
                    hidden: Sequence[int] = (256, 256), tau: float = 0.005) -> argparse.ArgumentParser:
    """Добавляет типовые гиперпараметры обучения (LR, размер буфера, батч, размерности скрытых слоёв)."""
    parser.add_argument("--lr", type=float, default=lr, help="Скорость обучения")  # learning rate
    parser.add_argument("--gamma", type=float, default=gamma, help="Дисконт")  # дисконтирование
    parser.add_argument("--batch-size", type=int, default=batch_size, help="Размер батча обновления")  # батч
    parser.add_argument("--buffer-size", type=int, default=buffer_size, help="Ёмкость буфера воспроизведения")  # буфер
    parser.add_argument("--hidden", type=int, nargs="+", default=list(hidden), help="Ширины скрытых слоёв")  # архитектура
    parser.add_argument("--tau", type=float, default=tau, help="Коэффициент мягкого обновления target-сетей")  # tau
    parser.add_argument("--checkpoint", type=str, default=None, help="Путь для сохранения финальных весов")  # чекпоинт
    return parser  # парсер с гиперпараметрами


def save_checkpoint(path: str, payload: Dict[str, Any]) -> None:  # сохранение весов модели
    """Сохраняет torch-словарь (state_dict/оптимизаторы) через torch.save."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)  # создаём каталог назначения
    torch.save(payload, path)  # сериализуем словарь весов


def load_checkpoint(path: str, device: torch.device) -> Dict[str, Any]:  # загрузка весов модели
    """Загружает torch.load-словарь на заданное устройство."""
    return torch.load(path, map_location=device)  # читаем чекпоинт на нужное устройство


# --------------------------------------------------------------------------- #
# Дискретизация непрерывного действия для value-based методов (QMIX)
# --------------------------------------------------------------------------- #

def make_action_grid(low: Sequence[float], high: Sequence[float],  # границы непрерывного действия среды
                     levels: int = 3) -> np.ndarray:  # число уровней квантования на измерение
    """Дискретная сетка действий QMIX: декартово произведение уровней linspace(low_j, high_j, levels).

    Возвращает массив (n_actions, act_dim): строка k — k-я дискретная команда в физических единицах
    непрерывного действия AUV. Уровни включают границы [low, high]; levels=1 даёт только mid-точку.
    """
    low = np.asarray(low, dtype=np.float32).reshape(-1)  # нижние границы (act_dim,)
    high = np.asarray(high, dtype=np.float32).reshape(-1)  # верхние границы (act_dim,)
    levels = max(1, int(levels))  # минимум один уровень на измерение
    axes = [np.linspace(float(lo), float(hi), levels, dtype=np.float32)  # уровни квантования по измерению j
            if levels > 1 else (0.5 * (low + high))[j:j + 1]  # levels=1: единственная средняя точка
            for j, (lo, hi) in enumerate(zip(low, high))]  # по всем измерениям действия
    mesh = np.meshgrid(*axes, indexing="ij")  # декартово произведение уровней (act_dim осей)
    grid = np.stack([m.reshape(-1) for m in mesh], axis=-1).astype(np.float32)  # (act_dim, levels^act_dim) -> (K, act_dim)
    return grid  # таблица дискретных команд (K, act_dim)


class DiscreteActionEnv(EnvAdapter):  # адаптер непрерывной среды AUV к дискретному пространству QMIX
    """Оборачивает непрерывную среду (Mock/Webots/MATLAB): агент выбирает индекс дискретной команды,
    адаптер переводит индекс в физическое действие из сетки make_action_grid и клиппирует его к границам."""

    def __init__(self, env: EnvAdapter, levels: int = 3) -> None:  # оборачиваемая среда и число уровней
        self.env = env  # исходная непрерывная среда команды AUV
        self.n_agents = env.n_agents  # число AUV (прокси)
        self.obs_space = env.obs_space  # пространство наблюдений (для единообразия)
        self.action_space = env.action_space  # исходное непрерывное пространство действия одного AUV
        self.action_grid = make_action_grid(env.action_space.low, env.action_space.high, levels)  # (K, act_dim) команды
        self.n_actions = int(self.action_grid.shape[0])  # число дискретных действий K = levels^act_dim
        self.action_dim = int(self.action_grid.shape[1])  # размерность физического действия act_dim
        if hasattr(env, "max_steps"):  # исходная среда задаёт горизонт эпизода
            self.max_steps = int(env.max_steps)  # пробрасываем горизонт (для warmup/эпизодного буфера)

    def reset(self) -> np.ndarray:  # сброс эпизода: прокси к исходной среде
        """Возвращает начальные наблюдения команды формы (n_agents, obs_dim)."""
        return self.env.reset()  # делегируем исходной среде

    def step(self, actions: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:  # шаг среды
        """actions: индексы дискретных команд (n_agents,) или (n_agents, 1) -> физические действия (n_agents, act_dim)."""
        idx = np.asarray(actions, dtype=np.int64).reshape(-1)  # индексы дискретных действий агентов
        phys = self.action_grid[idx]  # (n_agents, act_dim) физические команды из сетки
        phys = np.clip(phys, self.env.action_space.low, self.env.action_space.high).astype(np.float32)  # к границам среды
        return self.env.step(phys)  # шаг исходной среды физическими действиями

    def close(self) -> None:  # освобождение ресурсов исходной среды
        """Закрывает исходный адаптер (Webots/MATLAB)."""
        self.env.close()  # делегируем закрытие


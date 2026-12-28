# auv-marl

**MARL-методы управления командой автономных подводных аппаратов (AUV) на Python.**

Репозиторий содержит реализации пяти алгоритмов мультиагентного обучения с подкреплением (MARL) для управления группой AUV. Правило репозитория: **один файл — один метод обучения**. Каждый метод снабжён построчными комментариями и парным документом с формулами и таблицей «формула → где в коде».

## Содержание

- [Поддерживаемые методы](#поддерживаемые-методы)
- [Структура репозитория](#структура-репозитория)
- [Установка](#установка)
- [Быстрый старт](#быстрый-старт)
- [Запуск на симуляторах](#запуск-на-симуляторах)
- [Совместимость со средами Webots и MATLAB](#совместимость-со-средами-webots-и-matlab)
- [Особенности QMIX](#особенности-qmix)
- [Артефакты запусков](#артефакты-запусков)
- [Требования](#требования)
- [Лицензия](#лицензия)

## Поддерживаемые методы

| Метод       | Код                  | Формулы / соответствие коду | Статус |
|-------------|----------------------|-----------------------------|--------|
| SAC         | `auv_marl/sac.py`    | `docs/formulas_sac.md`      | готово |
| MAPPO       | `auv_marl/mappo.py`  | `docs/formulas_mappo.md`    | готово |
| MADDPG      | `auv_marl/maddpg.py` | `docs/formulas_maddpg.md`   | готово |
| MATD3 / TD3 | `auv_marl/td3.py`    | `docs/formulas_td3.md`      | готово |
| QMIX        | `auv_marl/qmix.py`   | `docs/formulas_qmix.md`     | готово |

> Графовые MARL-методы (Graph-MARL) в репозиторий не входят — по решению заказчика.

Общее ядро (среды, сетевые примитивы, CLI): `auv_marl/core.py`.

## Структура репозитория

```text
auv-marl/
├── auv_marl/
│   ├── core.py            общее ядро: адаптеры сред Mock/Webots/MATLAB, MLP, нормировка, CLI
│   ├── sac.py             SAC          (один файл — один метод)
│   ├── mappo.py           MAPPO        (один файл — один метод)
│   ├── maddpg.py          MADDPG       (один файл — один метод)
│   ├── td3.py             MATD3 / TD3  (один файл — один метод)
│   └── qmix.py            QMIX         (один файл — один метод; дискретный адаптер действий)
├── docs/
│   ├── formulas_sac.md    формулы SAC   + таблица «формула → строки кода»
│   ├── formulas_mappo.md  формулы MAPPO + таблица «формула → строки кода»
│   ├── formulas_maddpg.md формулы MADDPG + таблица «формула → строки кода»
│   ├── formulas_td3.md    формулы MATD3 + таблица «формула → строки кода»
│   └── formulas_qmix.md   формулы QMIX  + таблица «формула → строки кода»
├── configs/
│   └── env.example.json   пример конфигурации сред Webots / MATLAB
├── runs/                  метрики запусков (создаётся автоматически)
├── requirements.txt       numpy, torch; опционально: matlabengine (MATLAB)
└── README.md
```

## Установка

```bash
git clone https://github.com/<your-username>/auv-marl.git
cd auv-marl

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Опционально (для MATLAB-среды):

```bash
pip install matlabengine
```

## Быстрый старт

Дымовой тест без симуляторов (среда `mock`):

```bash
python -m auv_marl.sac     --env mock --episodes 50 --max-steps 100
python -m auv_marl.mappo   --env mock --episodes 50 --max-steps 100 --steps-per-update 100
python -m auv_marl.maddpg  --env mock --episodes 50 --max-steps 100
python -m auv_marl.td3     --env mock --episodes 50 --max-steps 100
python -m auv_marl.qmix    --env mock --episodes 50 --max-steps 100
```

Быстрый тест обучения MADDPG / TD3 с малым порогом буфера (по умолчанию порог = `batch_size` × горизонт):

```bash
python -m auv_marl.maddpg --env mock --episodes 3 --max-steps 20 \
    --batch-size 8 --hidden 32 32 --warmup-steps 20 --update-every 10

python -m auv_marl.td3 --env mock --episodes 3 --max-steps 20 \
    --batch-size 8 --hidden 32 32 --warmup-steps 20 --update-every 10
```

Быстрый тест QMIX (батч — число эпизодов; при эпизодах ≥ `batch_size` обучение стартует сразу):

```bash
python -m auv_marl.qmix --env mock --episodes 6 --max-steps 20 \
    --batch-size 4 --rnn-hidden-dim 16
```

## Запуск на симуляторах

### Webots

```bash
python -m auv_marl.sac     --env webots --config configs/env.example.json --episodes 100
python -m auv_marl.mappo   --env webots --config configs/env.example.json --episodes 100
python -m auv_marl.maddpg  --env webots --config configs/env.example.json --episodes 100
python -m auv_marl.td3     --env webots --config configs/env.example.json --episodes 100
python -m auv_marl.qmix    --env webots --config configs/env.example.json --episodes 100
```

### MATLAB

Требуется Python API MATLAB: `pip install matlabengine`.

```bash
python -m auv_marl.sac     --env matlab --config configs/env.example.json --episodes 100
python -m auv_marl.mappo   --env matlab --config configs/env.example.json --episodes 100
python -m auv_marl.maddpg  --env matlab --config configs/env.example.json --episodes 100
python -m auv_marl.td3     --env matlab --config configs/env.example.json --episodes 100
python -m auv_marl.qmix    --env matlab --config configs/env.example.json --episodes 100
```

## Совместимость со средами Webots и MATLAB

- **Webots.** `WebotsEnv` (в `auv_marl/core.py`) запускает консоль `webots.exe --mode=fast --batch` с миром AUV и контроллером-мостом `SupervisedController`. Обмен наблюдениями и действиями идёт через атомарно записываемые JSON-файлы. Контроллер подключается строкой `controller_cls` из конфига среды.
- **MATLAB.** `MatlabEnv` (в `auv_marl/core.py`) вызывает функции `auv_reset(n_agents, seed)` и `auv_step(actions)` через `matlab.engine`. Имена функций и каталог `.m`-файлов задаются в конфиге.

## Особенности QMIX

Среды AUV имеют непрерывное действие, поэтому QMIX работает через дискретный адаптер `DiscreteActionEnv` (в `auv_marl/core.py`):

- сетка команд: `make_action_grid(action_low, action_high, levels)`;
- по умолчанию `--discrete-levels 3` → K = 3³ = 27 действий на один AUV;
- число уровней меняется флагом `--discrete-levels`.

## Артефакты запусков

- Сводка запуска: `runs/<метод>/seed_<seed>/summary.json`.
- Веса модели: флаг `--checkpoint path.pt`.

## Требования

| Компонент    | Версия | Обязателен            |
|--------------|--------|-----------------------|
| Python       | 3.10+  | да                    |
| numpy        | 1.24+  | да                    |
| torch        | 2.x    | да                    |
| matlabengine | —      | опционально (MATLAB)  |
| Webots       | R2023+ | опционально (Webots)  |

## Лицензия

MIT. См. файл [LICENSE](LICENSE).

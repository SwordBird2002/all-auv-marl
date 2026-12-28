# QMIX (Monotonic Value Function Factorisation) — формулы и соответствие коду

Модуль: `auv_marl/qmix.py` · Дискретный адаптер сред AUV: `auv_marl/core.py` (`DiscreteActionEnv`, `make_action_grid`) ·
Запуск: `python -m auv_marl.qmix --env mock --episodes 50 --max-steps 100`
Источники: Rashid T., Samvelyan M., de Witt C. Schroeder, Farquhar G., Foerster J., Whiteson S. «QMIX: Monotonic Value Function
Factorisation for Deep Multi-Agent Reinforcement Learning» (ICML 2018, arXiv:1803.11485); официальная реализация `oxwhirl/pymarl`
(`src/learners/q_learner.py`, `src/modules/mixers/qmix.py`, `src/modules/agents/rnn_agent.py`, `src/controllers/basic_controller.py`,
`src/config/algs/qmix.yaml`, `src/config/default.yaml`).

## 1. Постановка для команды AUV

Кооперативная задача с общей наградой (Dec-POMDP): N агентов, глобальное состояние s, частные наблюдения o_i,
дискретные действия u_i ∈ {1, …, K}, общая награда команды r = r(s, u). История агента i: τ_i = (o_i^0, u_i^0, …, o_i^t).
Цель — жадная децентрализованная политика u_i = argmax_{u} Q_i(τ_i, u), максимизирующая дисконтированный
возврат команды R = Σ_{t≥0} γ^t r^t.

Обозначения: Q_i(τ_i, u_i | θ) — индивидуальная ценность действия (GRU-агент, общие параметры θ для однородных AUV);
Q_tot(s, u | φ) = f(Q_1, …, Q_N; s) — общая ценность команды (микшер); Q̄_i, Q̄_tot — target-копии;
γ — дисконт; d ∈ {0, 1} — истинное завершение эпизода (terminated, не усечение по горизонту);
𝒟 — эпизодный буфер ∋ (o, s, u, r, d); filled — маска реально пройденных шагов; B — число эпизодов в батче,
T — длина эпизода; s^t = concat(o_1^t, …, o_N^t).

Адаптация для AUV: среды Mock/Webots/MATLAB имеют непрерывное действие (Box, `action_low`/`action_high`), а QMIX требует
конечного набора действий (argmax по Q_i). Поэтому действие — индекс дискретной команды из сетки
`make_action_grid(low, high, levels)`: по каждому измерению действия `linspace(low_j, high_j, levels)` (включая границы),
декартово произведение → K = levels^act_dim команд (по умолчанию levels=3, act_dim=3 → K=27). Адаптер `DiscreteActionEnv`
переводит индекс в физическое действие и клиппирует к границам среды.

## 2. Функции ценности и преимущества

**V1. Общая ценность команды (функция Q_tot).**
```
Q_tot(s, u_1, …, u_N) = 𝔼 [ Σ_{l≥0} γ^l r^{t+l} | s_t = s, u_t = (u_1, …, u_N) ]
Q_tot(s, u) = f(Q_1(τ_1, u_1), …, Q_N(τ_N, u_N); s),  ∂Q_tot/∂Q_i ≥ 0
```
Уравнение Беллмана: `Q_tot*(s, u) = 𝔼_{s'} [ r + γ · max_{u'} Q_tot*(s', u') ]`.

**V2. Индивидуальная ценность действия Q_i и ценность состояния V_i (децентрализованно).**
```
Q_i(τ_i, u_i) = 𝔼 [ Σ_{l≥0} γ^l r^{t+l} | τ_i^t = τ_i, u_i^t = u_i ]
V_i(τ_i) = max_{u_i} Q_i(τ_i, u_i),   u_i* = argmax_{u_i} Q_i(τ_i, u_i)
```
Отдельной сети V_i нет: `V_i(τ_i)` вычисляется как максимум выхода GRU-агента по действиям (`argmax` в `act`).

**V3. Функция ценности состояния V(s) (V-сеть микшера).**
```
V(s) = Q_tot(s, 0, …, 0) = V_net(s) = W_2 ReLU(W_1 s + b_1) + b_2
```
В микшере QMIX V(s) — state-dependent bias последнего слоя (в pymarl: `self.V = Sequential(Linear(s, E), ReLU, Linear(E, 1))`).
При монотонии Q_tot совместный максимум распадается на независимые максимумы агентов (V6):
`V_tot(s) = max_u Q_tot(s, u) = Q_tot(s, argmax_{u_1} Q_1(τ_1, ·), …, argmax_{u_N} Q_N(τ_N, ·))`.

**V4. Преимущество (advantage) в value-based QMIX.**
```
A_i(τ_i, u_i) = Q_i(τ_i, u_i) − V_i(τ_i) = Q_i(τ_i, u_i) − max_{u'} Q_i(τ_i, u')
δ^t = Q_tot(s^t, u^t) − y^t   (TD-ошибка команды — оценка преимущества выбранного совместного действия)
```
Явной сети преимущества, как в actor-critic, нет: роль преимущества играют (а) жадное преимущество A_i выхода
GRU-агента и (б) TD-ошибка δ^t, квадрат которой минимизируется (F7).

**V5. Целевое значение Q_tot (double-Q).**
```
y^t = r^t + γ (1 − d^t) · Q̄_tot(s^{t+1}, û^{t+1})
û_i^{t+1} = argmax_{u} Q_i(τ_i^{t+1}, u),   Q̄_tot(s', û') = f̄(Q̄_1(τ_1', û_1'), …, Q̄_N(τ_N', û_N'); s')
```
Действия цели выбирает текущая сеть Q_i, значения даёт target-сеть Q̄ (double_q=True в pymarl); при `--no-double-q`
используется `max_u Q̄_i(τ_i', u)` (F6).

**V6. Монотонная факторизация (свойство микшера).**
```
∂Q_tot / ∂Q_i ≥ 0  ⟹  argmax_u Q_tot(s, u) = ( argmax_{u_1} Q_1, …, argmax_{u_N} Q_N )
```
Обеспечивается неотрицательными весами гиперсетей (F1–F3): w1 ≥ 0, w_final ≥ 0, ELU′ ≥ 0.

## 3. Формулы алгоритма

**F1. Неотрицательные веса гиперсетей микшера.**
```
w_1 = |hyper_w_1(s)| ∈ ℝ₊^{N×E},   b_1 = hyper_b_1(s) ∈ ℝ^{E},   w_final = |hyper_w_final(s)| ∈ ℝ₊^{E×1}
```
`hyper_w_1`, `hyper_w_final` — гиперсети state → веса (в pymarl `hypernet_layers=2`: Linear(s, 64)→ReLU→Linear(64, ·);
для 1 слоя — один Linear); `hyper_b_1` — Linear(s, E); E = `mixing_embed_dim` = 32.

**F2. Скрытый слой микшера.**
```
hidden = ELU( Q^⊤ · w_1 + b_1 ),   Q = (Q_1, …, Q_N),   hidden ∈ ℝ^{1×E}
```

**F3. Выход микшера (общая ценность).**
```
Q_tot(s, Q_1, …, Q_N) = hidden · w_final + V(s),   V(s) = V_net(s) ∈ ℝ
```
Для эпизодного батча формы (B, T, N) и (B, T, state_dim) время сворачивается в батч: (B·T) строк.

**F4. GRU-агент (индивидуальная сеть Q_i).**
```
x^t = ReLU( W_1 [ o_i^t ; id_i ; onehot(u_i^{t−1}) ] + b_1 )
h_i^t = GRU( x^t, h_i^{t−1} ),   h_i^0 = 0
Q_i(o_i^t, ·) = W_2 h_i^t + b_2 ∈ ℝ^K
```
`id_i` — one-hot идентификатор агента (obs_agent_id=True), `onehot(u_i^{t−1})` — прошлое действие (obs_last_action=True);
параметры θ общие для однородных AUV (RNNAgent pymarl: fc1→ReLU→GRUCell→fc2).

**F5. Выбранные Q_i и текущий Q_tot.**
```
q_i^t = Q_i(o_i^t, u_i^t)   (gather по исполненному действию u_i^t из эпизодного буфера)
Q_tot^t = f(q_1^t, …, q_N^t; s^t)   (текущий микшер)
```

**F6. Цель обучения (double-Q / обычный Q-learning).**
```
double_q:  û_i^{t+1} = argmax_u Q_i(o_i^{t+1}, u),   q̂_i^{t+1} = Q̄_i(o_i^{t+1}, û_i^{t+1})
иначе:     q̂_i^{t+1} = max_u Q̄_i(o_i^{t+1}, u)
y^t = r^t + γ (1 − d^t) · Q̄_tot(s^{t+1}, q̂^{t+1})
```

**F7. Функция потерь (MSE с маской filled) и TD-ошибка.**
```
δ^t = Q_tot(s^t, u^t) − y^t,   mask^t = filled^t · (1 − d^{t−1})   (шаги после terminated обнуляются)
ℒ(θ, φ) = Σ_{j,t} mask^{j,t} (δ^{j,t})² / Σ_{j,t} mask^{j,t}
```

**F8. Обновление параметров (RMSprop, клип нормы градиента).**
```
g ← ∇_{θ,φ} ℒ,   ‖g‖₂ ≤ grad_norm_clip = 10,   RMSprop(η = 5·10⁻⁴, α = 0.99, eps = 10⁻⁵)
```

**F9. Обновление target-сетей (жёсткая копия каждые 200 эпизодов).**
```
если (episode − last_update_episode) / target_update_interval ≥ 1:
    Q̄_i ← Q_i,   Q̄_tot ← Q_tot,   last_update_episode ← episode
```

**F10. Исполнение: ε-greedy и линейный спад ε.**
```
ε(t) = max( ε_finish, ε_start − (ε_start − ε_finish) · t / eps_anneal_steps ),  ε: 1.0 → 0.05 за 50000 шагов
u_i = случайное равномерное из {1..K} с вероятностью ε, иначе argmax_u Q_i(o_i^t, u)
```

**F11. Дискретизация действия AUV (адаптер `core.py`).**
```
G = { (g_1, …, g_d) : g_j ∈ linspace(low_j, high_j, levels) } ⊂ ℝ^d,   |G| = levels^d = K
a^t = G[u^t],   a^t ∈ [low, high]   (физическая команда среды)
```
levels = `discrete_levels` = 3, d = act_dim = 3 → K = 27 команд; сетка строится в `make_action_grid` (`auv_marl/core.py`),
преобразование индекса — в `DiscreteActionEnv.step` (`auv_marl/core.py`).

## 4. Соответствие формул и кода (таблица)

| Формула | Где в коде (файл `auv_marl/qmix.py`, если не указано иное) |
|---|---|
| V1. Q_tot(s, u), монотония | `QMixer.forward` — 142–159: `hidden = F.elu(torch.bmm(q, w1) + b1)` — 154, `q_tot = torch.bmm(hidden, w_final) + v` — 158; `QMIX.update`: `chosen_tot = self.mixer(chosen, state[:, :-1])` — 312; `target_tot = self.target_mixer(target_max, state[:, 1:])` — 314 |
| V2. Q_i(o_i, u_i), V_i = max Q_i | `AgentNetwork.forward` — 95–102 (`q = self.fc2(h)` — 101); `QMIX.act`: `greedy = q.argmax(dim=-1).reshape(-1).cpu().numpy()` — 277; исполненные Q — `QMIX.update`: `chosen = mac_out[:, :-1].gather(3, actions.unsqueeze(-1)).squeeze(-1)` — 305 |
| V3. V(s) — V-сеть микшера | `QMixer.__init__`: `self.V = nn.Sequential(nn.Linear(state_dim, embed_dim), nn.ReLU(), ...)` — 139–140; `QMixer.forward`: `v = self.V(states).reshape(-1, 1, 1)` — 157 |
| V4. Преимущество A_i, TD-ошибка δ | `QMIX.act`: `argmax` — 277; `QMIX.update`: `td_error = chosen_tot - y` — 316, `masked_td = td_error * mask.unsqueeze(-1)` — 317, `loss = masked_td.pow(2).sum() / mask.sum().clamp(min=1.0)` — 318; метрика `td_error_abs` — 329 |
| V5. Цель double-Q y^t | `QMIX.update`: `cur_max_actions = mac_out.detach()[:, 1:].argmax(dim=3, keepdim=True)` — 308, `target_max = target_out.gather(3, cur_max_actions).squeeze(-1)` — 309; `target_tot = self.target_mixer(target_max, state[:, 1:])` — 314; `y = rewards.unsqueeze(-1) + gamma * (1.0 - terminated.unsqueeze(-1)) * target_tot` — 315 |
| V6. Монотонная факторизация | `QMixer.forward`: `w1 = torch.abs(self.hyper_w_1(states))` — 150, `w_final = torch.abs(self.hyper_w_final(states))` — 155; `hidden = F.elu(torch.bmm(q, w1) + b1)` — 154 (ELU′ ≥ 0) → ∂Q_tot/∂Q_i ≥ 0 |
| F1. Неотрицательные веса гиперсетей | `QMixer.__init__`: 1 слой — `self.hyper_w_1 = nn.Linear(state_dim, embed_dim * n_agents)` — 129, `self.hyper_w_final = nn.Linear(state_dim, embed_dim)` — 130; 2 слоя — `nn.Sequential(nn.Linear(state_dim, hypernet_embed), nn.ReLU(), nn.Linear(...))` — 132–135; `self.hyper_b_1 = nn.Linear(state_dim, embed_dim)` — 138; `abs` — 150 и 155 |
| F2. hidden = ELU(Q·w1 + b1) | `QMixer.forward`: `b1 = self.hyper_b_1(states)` — 151, `w1 = w1.reshape(-1, self.n_agents, self.embed_dim)` — 152, `b1 = b1.reshape(-1, 1, self.embed_dim)` — 153, `hidden = F.elu(torch.bmm(q, w1) + b1)` — 154 |
| F3. Q_tot = hidden·w_final + V(s) | `QMixer.forward`: `w_final = w_final.reshape(-1, self.embed_dim, 1)` — 156, `v = self.V(states).reshape(-1, 1, 1)` — 157, `q_tot = torch.bmm(hidden, w_final) + v` — 158, `return q_tot.reshape(bs, -1, 1)` — 159 |
| F4. GRU-агент Q_i | `AgentNetwork.__init__`: `self.fc1 = nn.Linear(input_dim, hidden_dim)` — 87, `self.rnn = nn.GRUCell(hidden_dim, hidden_dim)` — 88, `self.fc2 = nn.Linear(hidden_dim, n_actions)` — 89; `AgentNetwork.forward`: `x = F.relu(self.fc1(...))` — 98, `h = self.rnn(x, h_in)` — 100, `q = self.fc2(h)` — 101; вход `[o_i; id_i; onehot(u_{t−1})]` — `QMIX._inputs` 261–265 (конкатенация — 265), one-hot прошлого действия — `QMIX._forward_sequence` 293, one-hot id — `torch.eye(n_agents)` 255 |
| F5. Выбранные Q_i и текущий Q_tot | `QMIX.update`: распаковка батча — 300–301; `chosen = mac_out[:, :-1].gather(3, actions.unsqueeze(-1)).squeeze(-1)` — 305; `chosen_tot = self.mixer(chosen, state[:, :-1])` — 312; глобальное состояние s = concat(o_i) — `train_qmix`: `state_seq.append(next_obs.reshape(-1).copy())` — 382 |
| F6. Цель обучения (double-Q / обычный max) | `QMIX.update`: 307–315 — `if self.cfg.double_q:` 307, `cur_max_actions` 308, `target_max = target_out.gather(...)` 309, `else:` 310, `target_max = target_out.max(dim=3)[0]` 311, `target_tot = self.target_mixer(...)` 314, `y = rewards... + gamma * (1.0 - terminated...) * target_tot` 315; target-сети — `target_agent` 247, `target_mixer` 250 |
| F7. MSE с маской filled, δ | `QMIX.update`: `mask = filled.clone()` — 302, `mask[:, 1:] = mask[:, 1:] * (1.0 - terminated[:, :-1])` — 303; `terminated` из буфера — `train_qmix`: `terminated = float(done_all and (step + 1) < horizon)` — 376; `td_error = chosen_tot - y` — 316, `masked_td = td_error * mask.unsqueeze(-1)` — 317, `loss = masked_td.pow(2).sum() / mask.sum().clamp(min=1.0)` — 318 |
| F8. RMSprop, клип градиента | `QMIX.__init__`: `self.optimiser = torch.optim.RMSprop(params, lr=cfg.lr, alpha=cfg.optim_alpha, eps=cfg.optim_eps)` — 252; `QMIX.update`: `self.optimiser.zero_grad()` — 319, `loss.backward()` — 320, `grad_norm = nn.utils.clip_grad_norm_(..., self.cfg.grad_norm_clip)` — 321–322, `self.optimiser.step()` — 323 |
| F9. Обновление target каждые 200 эпизодов | `QMIX.update`: `if (episode_num - self.last_target_update_episode) / self.cfg.target_update_interval >= 1.0:` — 324, `self.target_agent.load_state_dict(self.agent.state_dict())` — 325, `self.target_mixer.load_state_dict(self.mixer.state_dict())` — 326, `self.last_target_update_episode = episode_num` — 327 |
| F10. ε-greedy и линейный спад ε | `epsilon_schedule`: `delta = (cfg.eps_start - cfg.eps_finish) / max(1, cfg.eps_anneal_steps)` — 338, `return float(max(cfg.eps_finish, cfg.eps_start - delta * t_env))` — 339; `QMIX.act`: `greedy = q.argmax(dim=-1)...` — 277, `if epsilon > 0.0:` — 278, `random_acts = rng.integers(...)` — 279, `pick_random = rng.random(self.n_agents) < epsilon` — 280, `greedy = np.where(pick_random, random_acts, greedy)` — 281; вызов в цикле — `train_qmix`: `eps = epsilon_schedule(total_steps, cfg)` — 372, `actions = controller.act(obs, epsilon=eps, last_actions=last_actions, rng=rng)` — 373 |
| F11. Дискретизация действия AUV | `auv_marl/core.py`: `make_action_grid` — 492–507 (`axes = [np.linspace(...) ...]` — 502–504, `mesh = np.meshgrid(*axes, indexing="ij")` — 505, `grid = np.stack([m.reshape(-1) for m in mesh], axis=-1)` — 506); `DiscreteActionEnv.__init__`: 514–523 (`self.action_grid = make_action_grid(...)` — 519, `self.n_actions = int(self.action_grid.shape[0])` — 520); `DiscreteActionEnv.step`: 529–534 (`phys = self.action_grid[idx]` — 532, `phys = np.clip(phys, self.env.action_space.low, self.env.action_space.high)` — 533, `return self.env.step(phys)` — 534); обёртка среды — `QMIX.main` (`auv_marl/qmix.py`): `discrete_env = DiscreteActionEnv(env, levels=cfg.discrete_levels)` — 450 |

## 5. Гиперпараметры по умолчанию (статья Rashid et al., 2018 + `oxwhirl/pymarl`)

| Параметр | Значение | Источник / константа |
|---|---|---|
| γ (дисконт) | 0.99 | `default.yaml`: `gamma: 0.99`; `QMIXConfig.gamma` (52), `--gamma` |
| η (скорость обучения) | 5·10⁻⁴ | `default.yaml`: `lr: 0.0005`; `QMIXConfig.lr` (53), `--lr` |
| α, eps RMSprop | 0.99, 10⁻⁵ | `default.yaml`: `optim_alpha: 0.99`, `optim_eps: 0.00001`; `optim_alpha` (54), `optim_eps` (55) |
| Клип нормы градиента | 10 | `default.yaml`: `grad_norm_clip: 10`; `grad_norm_clip` (56), `--grad-norm-clip` |
| batch size (эпизоды) | 32 | `default.yaml`: `batch_size: 32 # Number of episodes to train on`; `batch_size` (57), `--batch-size` |
| Ёмкость буфера (эпизоды) | 5000 | `qmix.yaml`: `buffer_size: 5000`; `buffer_size` (58), `--buffer-size` |
| Ширина GRU | 64 | `default.yaml`: `rnn_hidden_dim: 64`; `rnn_hidden_dim` (59), `--rnn-hidden-dim` |
| Вход агента | obs + one-hot id + one-hot прошлого действия | `default.yaml`: `obs_agent_id: True`, `obs_last_action: True`; `QMIX._inputs` (261–265) |
| Ширина микшера E | 32 | `qmix.yaml`: `mixing_embed_dim: 32`; `mixing_embed_dim` (60), `--mixing-embed-dim` |
| Гиперсети | 2 слоя, ширина 64 | `qmix.yaml`: `hypernet_layers: 2`, `hypernet_embed: 64`; `hypernet_layers` (61), `hypernet_embed` (62) |
| ε-greedy | 1.0 → 0.05 за 50000 шагов | `qmix.yaml`: `epsilon_start: 1.0`, `epsilon_finish: 0.05`, `epsilon_anneal_time: 50000` (в `default.yaml` `t_max: 10000`); `eps_start` (63)–`eps_anneal_steps` (65) |
| Период обновления target | 200 эпизодов | `qmix.yaml`: `target_update_interval: 200`; `target_update_interval` (66), `--target-update-interval` |
| Double-Q | вкл. | `qmix.yaml`: `double_q: True`; `double_q` (67), `--no-double-q` |
| Тип микшера / агента | `qmix` / `rnn` (`agent: "rnn"` в `default.yaml`) | `qmix.yaml`: `mixer: "qmix"`, `agent_output_type: "q"`, `learner: "q_learner"`; `QMixer` (109–159), `AgentNetwork` (76–102) |
| Дискретизация действий AUV | levels = 3 (K = 27 при act_dim = 3) | адаптация репозитория (в статье действия дискретные, StarCraft II); `discrete_levels` (68), `--discrete-levels` |

## 6. Замечания о реализации для AUV

- Среда: Webots или MATLAB (`WebotsEnv`, `MatlabEnv` в `auv_marl/core.py`); дымовой тест — `MockAUVEnv`.
  QMIX всегда работает через `DiscreteActionEnv`: `main` оборачивает адаптер (строка 450), `train_qmix` — при прямом вызове (348).
- Глобальное состояние s = concat(o_1, …, o_N) (`next_obs.reshape(-1)`, строка 382) — как в статье: микшер видит наблюдения всех AUV.
- Общая награда команды: r^t = среднее наград агентов (`np.mean(rewards)`, строка 378); в однородной команде AUV награда общая.
- Усечение по горизонту (Mock `dones` на последнем шаге) не считается истинным завершением: `terminated = done_all and (step+1) < horizon`
  (строка 376), поэтому цель `y = r + γ(1−d) Q̄_tot` сохраняет бутстрэп на границе горизонта (как `terminated != episode_limit` в pymarl).
- Double-Q: действия цели `û` берутся по текущей сети (`mac_out.detach()[:, 1:].argmax`, строка 308), значения — по target-сети
  (`target_out.gather`, строка 309); target-сети обновляются жёсткой копией каждые `target_update_interval` эпизодов (324–327).
- Эпизодный буфер хранит эпизоды переменной длины и дополняет их нулями до максимальной длины батча при выборке (метод `sample`);
  маска `mask = filled · (1 − terminated)` исключает дополненные шаги и шаги после истинного завершения (302–303).
- Оптимизация: RMSprop по параметрам агента и микшера, клип L2-нормы градиента 10; GRU обучается BPTT по шагам эпизода
  (`QMIX._forward_sequence`, 284–296).
- ε-greedy действует независимо для каждого агента (случайное действие с вероятностью ε(t), строка 280–281) с линейным спадом
  от ε_start = 1.0 до ε_finish = 0.05 за `eps_anneal_steps` шагов среды (336–339).
- Адаптация непрерывных сред AUV: сетка `make_action_grid(low, high, levels)` включает границы `low` и `high` (у Mock —
  [-1, -0.6, -1] и [1, 0.6, 1]); `DiscreteActionEnv` дополнительно клиппирует физическое действие к `action_space` среды.

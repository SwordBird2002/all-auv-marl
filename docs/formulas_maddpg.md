# MADDPG (Multi-Agent DDPG) — формулы и соответствие коду

Модуль: `auv_marl/maddpg.py` · Запуск: `python -m auv_marl.maddpg --env mock --episodes 50 --max-steps 100`
Источник формул: Lowe R., Wu Y., Tamar A., Harb J., Abbeel P., Mordatch I. «Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments» (NeurIPS 2017, arXiv:1706.02275); официальная реализация `openai/maddpg` (TensorFlow).

## 1. Постановка для команды AUV

Частично наблюдаемая марковская игра (Markov game) с N агентами:
S — глобальное состояние, 𝒜_1, …, 𝒜_N — пространства действий, O_i — пространство наблюдений агента i.
Агент i получает частное наблюдение o_i: S ↦ O_i, выбирает действие по детерминированной политике
a_i = μ_i(o_i | θ_i), получает награду r_i: S × 𝒜_i ↦ ℝ и максимизирует свой возврат
R_i = Σ_{t=0}^{T} γ^t r_i^t.

CTDE (centralized training with decentralized execution): политика μ_i при исполнении видит только
локальное наблюдение o_i; критик Q_i при обучении видит глобальное состояние x и действия ВСЕХ
агентов A = (a_1, …, a_N). В простейшем случае x = (o_1, …, o_N) — конкатенация наблюдений команды
(для однородных AUV — общая награда команды, r_1 = … = r_N = r).

Обозначения: o_i — локальное наблюдение агента i; x — глобальное состояние (конкатенация o_1..o_N);
a_i — действие агента i; μ_i(·|θ_i) — детерминированная политика; θ_i' — параметры её target-копии μ'_i;
Q_i(x, A | φ_i) — централизованный критик; Q̄_i — его target-копия;
γ — дисконт; τ — коэффициент мягкого обновления; r_i — награда агента i (общая награда команды);
d ∈ {0, 1} — флаг завершения эпизода; 𝒟 — буфер воспроизведения (x, o, a, r, x', o', d).

## 2. Функции ценности и преимущества

**V1. Централизованная Q-функция (критик агента i).**
```
Q_i(x, a_1, …, a_N) = 𝔼 [ Σ_{l≥0} γ^l r_i^{t+l} | x_t = x, A_t = (a_1, …, a_N) ]
```
Оптимальное уравнение Беллмана в марковской игре:
```
Q_i*(x, A) = 𝔼_{x' ~ P(·|x, A)} [ r_i(x, A) + γ · Q_i*(x', A') ],   A' = (μ'_1(o'_1), …, μ'_N(o'_N))
```
Критик обучается минимизацией TD-ошибки (V3); отдельной сети функции ценности V нет —
ценность входит в Q через Bellman backup Q_i(x, μ_1(o_1), …, μ_N(o_N)).

**V2. Функция ценности состояния (неявно).**
```
V_i(x) = Q_i(x, μ_1(o_1), …, μ_N(o_N))
```
Отдельная сеть V_i в коде не строится: Q_i(x, μ_i(o_i)) используется в градиенте политики (F6),
а одношаговый TD-вывод Q_i(x, A) → r_i + γ Q̄_i(x', A') задаёт цель обучения критика (F3).

**V3. Целевое значение критика и TD-ошибка для агента i.**
```
y_i^j = r_i^j + γ (1 − d^j) · Q̄_i(x'^j, μ̄'_1(o'^j_1), …, μ̄'_N(o'^j_N))
δ_i^j = Q_i(x^j, A^j) − y_i^j
```
В статье цель записана без множителя (1 − d): y = r_i + γ Q̄_i(x', a'_1, …, a'_N)|_{a'_k = μ'_k(o'_k)};
множитель (1 − d) добавлен в реализации для исключения завершённых переходов.

**V4. Функция преимущества (детерминированный policy gradient).**
```
∇_{θ_i} J(μ_i) = 𝔼_{x, A~𝒟} [ ∇_{θ_i} μ_i(o_i) · ∇_{a_i} Q_i(x, A)|_{a_i = μ_i(o_i)} ]
```
Явного GAE/критика преимуществ нет; роль преимущества играет градиент Q_i по собственному
действию a_i в точке a_i = μ_i(o_i) (форма DPG из Lowe et al., 2017, ур. (5)).

**V5. Мягкое обновление target-сетей.**
```
θ_i' ← τ θ_i + (1 − τ) θ_i'      (target-политика μ̄'_i)
φ_i' ← τ φ_i + (1 − τ) φ_i'      (target-критик Q̄_i)
```
τ = 0.01 в статье (в openai/maddpg: polyak = 1 − τ, target ← polyak·target + τ·source — то же
обновление в другой записи).

## 3. Формулы алгоритма

**F1. Детерминированная политика (актор агента i).**
```
μ_i(o_i) = low + (high − low) ⊙ (tanh(MLP_i(o_i)) + 1)/2
```
Масштабирование tanh ∈ (−1, 1) в физические границы среды [low, high].
`raw_i(o_i) = MLP_i(o_i)` — сырой выход до tanh, используется для L2-регуляризации выхода политики.

**F2. Совместные действия и вход критиков (CTDE).**
```
A_t = (a_1^t, …, a_N^t) ∈ ℝ^{N·act_dim},   A_t' = (μ̄'_1(o'_1), …, μ̄'_N(o'_N))
x_t = concat(o_1^t, …, o_N^t) ∈ ℝ^{N·obs_dim}
Q_i(x, A) = MLP_i(concat(x, a_1, …, a_N))
```
Для однородных AUV — parameter sharing: одна политика μ(·|θ) и один критик Q(·|φ) на всех
агентов; каждый агент подаёт своё o_i и подставляет своё действие в свой слот A.
Флаг `share_networks=False` включает отдельные сети на агента (как в статье при разных наградах).

**F3. Целевое значение критика (target).**
```
y_i = r_i + γ (1 − d) · Q̄_i(x', A'),   A' = (μ̄'_1(o'_1), …, μ̄'_N(o'_N))
```

**F4. Текущая оценка критика.**
```
Q_i(x, A) = Q_i(x, a_1, …, a_N)   (действия всех агентов из буфера)
```

**F5. Функция потерь критика (MSE по мини-батчу из буфера).**
```
ℒ(φ_i) = (1/S) Σ_{j=1}^{S} ( y_i^j − Q_i(x^j, A^j) )²
∇_{φ_i} ℒ(φ_i),  ‖∇_{φ_i}‖ ≤ grad_clip = 0.5   (grad_norm_clipping в openai/maddpg)
```

**F6. Градиент и потеря политики агента i.**
```
a_i = μ_i(o_i),  A^{(i)} = (a_1, …, a_{i−1}, μ_i(o_i), a_{i+1}, …, a_N)
J(θ_i) = −(1/S) Σ_j Q_i(x^j, A^{(i),j}) + c_reg · (1/S) Σ_j ‖raw_i(o_i^j)‖²,   c_reg = 10⁻³
```
Градиент проходит через μ_i(o_i) внутрь аргумента Q_i (детерминированный policy gradient);
действия остальных агентов в слоте A^{(i)} не дифференцируются.

**F7. Мягкое обновление target-сетей.**
```
θ' ← τ θ + (1 − τ) θ',   φ' ← τ φ + (1 − τ) φ',   τ = 0.01
```
выполняется после каждого обновления (F5, F6) для всех агентов.

**F8. Буфер, периодичность обновлений, мини-батч.**
```
𝒟 — кольцевой буфер ёмкостью 10⁶ переходов (x, o, a, r, x', o', d).
Обновление после каждых 100 шагов среды (статья: «after every 100 samples»;
openai/maddpg: t % 100 == 0) и при заполненном буфере (≥ batch_size · max_episode_len).
Мини-батч S = 1024, один градиентный шаг на обновление.
```

**F9. Исследование (шум действия).**
```
a_i = μ_i(o_i) + 𝒩_t   (𝒩_t — процесс шума исследования; в статье числовое значение не задано)
```
В нашей реализации — независимый гауссов шум N(0, σ²), σ = exploration_noise (по умолчанию 0.1;
число 0.1 — конвенция репозитория, в первоисточниках амплитуда подбирается под задачу).
Действие обрезается к физическим границам среды [low, high].

## 4. Соответствие формул и кода (таблица)

| Формула | Где в коде (файл `auv_marl/maddpg.py`) |
|---|---|
| V1. Q_i(x, A) — централизованный критик | `CentralizedCritic.__init__`: `in_dim = state_dim + n_agents * act_dim` — 92, `self.q = mlp(in_dim, hidden, 1, activation)` — 93; `forward`: `x = torch.cat([state, joint_action], dim=-1)` — 97, `return self.q(x)` — 98; создание критиков — 174–176 |
| V2. V_i(x) = Q_i(x, μ_1(o_1), …, μ_N(o_N)) | отдельной сети нет; Q_i(x, μ_i(o_i)) вычисляется в градиенте политики: `q_policy = critic(state, joint_mod)` — 242 |
| V3. y_i = r_i + γ(1 − d) Q̄_i(x', A'), δ_i | `MADDPG.update`: `q_next = critic_tgt(next_state, joint_next)` — 228; `y = rewards[:, i] + gamma * (1.0 - dones) * q_next` — 229; `q_now = critic(state, joint_now)` — 230 |
| V4. Преимущество через ∇_{a_i} Q_i (детерминированный PG) | `MADDPG.update`: `own_action = actor(obs[:, i])` — 238; подстановка в слот агента `joint_mod[:, start:...] = own_action` — 241; `q_policy = critic(state, joint_mod)` — 242; `actor_loss = -q_policy.mean() + actor_reg * p_reg` — 244 |
| V5. Мягкое обновление target (θ', φ') | `MADDPG.update`: `soft_update(a_t, a, tau)` — 251, `soft_update(c_t, c, tau)` — 253; сама функция — `auv_marl/core.py`, `soft_update` строки 142–146 (`p_tgt.data.mul_(1 - tau).add_(p_src.data, alpha=tau)` — 146); начальная копия `hard_update` — 179 и 181 |
| F1. μ_i(o_i) = low + (high − low)(tanh(MLP) + 1)/2 | `DeterministicActor.forward`: `raw = torch.tanh(self.body(obs))` — 81; `return self.act_low + (raw + 1.0) * 0.5 * (self.act_high - self.act_low)` — 82; тело MLP — 71 |
| F2. Совместные действия A, A' и глобальное состояние x | `MADDPG.joint_actions`: `acts = [actors[self._idx(i)](obs[:, i]) ...]` — 207, `torch.stack(acts, dim=1)` — 208; `MADDPG.update`: `joint_now = actions.reshape(...)` — 218; `next_actions = self.joint_actions(next_obs, use_target=True)` — 219; `joint_next = next_actions.reshape(...)` — 220; буфер `JointReplayBuffer.add`: `self.state[i] = state` — 131, `self.next_state[i] = next_state` — 135 |
| F3. Цель критика y_i | `MADDPG.update`: `q_next = critic_tgt(next_state, joint_next)` — 228; `y = rewards[:, i] + gamma * (1.0 - dones) * q_next` — 229; совместные target-действия — `joint_actions` (203–211) |
| F4. Текущая Q_i(x, A) | `MADDPG.update`: `q_now = critic(state, joint_now)` — 230 |
| F5. Потеря критика MSE, клип градиента, шаг Adam | `MADDPG.update`: `critic_loss = (q_now - y).pow(2).mean()` — 231; `critic_loss.backward()` — 233; `nn.utils.clip_grad_norm_(critic.parameters(), grad_clip)` — 234; `self.opt_critics[net].step()` — 235; оптимизаторы Adam: `self.opt_critics = [torch.optim.Adam(c.parameters(), lr=cfg.lr_critic) ...]` — 183 (акторы — 182) |
| F6. Потеря политики с L2-регуляризацией выхода | `MADDPG.update`: `own_action = actor(obs[:, i])` — 238; `start = i * own_action.shape[-1]` — 240; подстановка — 241; `q_policy = critic(state, joint_mod)` — 242; `p_reg = actor.raw(obs[:, i]).pow(2).mean()` — 243; `actor_loss = -q_policy.mean() + actor_reg * p_reg` — 244; `actor_loss.backward()` — 246; `clip_grad_norm_(actor.parameters(), grad_clip)` — 247; `self.opt_actors[net].step()` — 248; `DeterministicActor.raw` — 75–77 (возврат `return self.body(obs)` — 77) |
| F7. Мягкое обновление target | `MADDPG.update`: цикл по target-политикам — 250, `soft_update(a_t, a, tau)` — 251; цикл по target-критикам — 252, `soft_update(c_t, c, tau)` — 253 |
| F8. Буфер, периодичность обновлений, мини-батч | `JointReplayBuffer.__init__` — 108–123 (ёмкость из `cfg.buffer_size`); `add` — 125–138 (`self.dones[i, 0] = float(done)` — 136); `sample` — 140–148; `train_maddpg`: `buffer = JointReplayBuffer(...)` — 271; `warmup = ... cfg.batch_size * horizon` — 276; условие обновления `if len(buffer) >= warmup and total_steps % cfg.update_every == 0` — 290; `for _ in range(cfg.updates_per_step)` — 291; `controller.update(buffer.sample(cfg.batch_size))` — 292 |
| F9. Шум исследования и обрезка к границам | `MADDPG.act`: `if noise_std > 0.0` — 196; `actions = actions + rng.normal(0.0, noise_std, ...)` — 198; `return np.clip(actions, low, high)` — 201; выбор шума в цикле обучения — `train_maddpg`: `noise = 0.0 if total_steps < cfg.random_steps else cfg.exploration_noise` — 281, `actions = controller.act(obs, noise_std=noise, rng=rng)` — 282 |

## 5. Гиперпараметры по умолчанию (статья Lowe et al., 2017 + `openai/maddpg`)

| Параметр | Значение | Источник / константа |
|---|---|---|
| γ (дисконт) | 0.95 | статья, `train.py --gamma 0.95`; `MADDPGConfig.gamma` (строка 43), `--gamma` |
| τ (мягкое обновление) | 0.01 | статья («τ=0.01 for updating the target networks»); `MADDPGConfig.tau` (44), `--tau` |
| η_actor (политика, Adam) | 0.01 | статья («Adam optimizer with a learning rate of 0.01»); `lr_actor` (45), `--lr-actor` |
| η_critic (критик, Adam) | 0.01 | статья; `lr_critic` (46), `--lr-critic` |
| batch size S | 1024 | статья («batch size of 1024»), `train.py --batch-size 1024`; `batch_size` (47), `--batch-size` |
| ёмкость буфера 𝒟 | 10⁶ переходов | статья, `ReplayBuffer(1e6)` в `openai/maddpg`; `buffer_size` (48), `--buffer-size` |
| Скрытые слои MLP | 64 × 64, ReLU | статья («two-layer ReLU MLP with 64 units per layer»), `train.py --num-units 64`; `hidden` (49), `activation` (50), `--hidden` |
| Шум исследования σ | 0.1 (в статье значение не задано) | `exploration_noise` (51), `--exploration-noise`; статья: случайный процесс 𝒩_t в `a_i = μ_i(o_i) + 𝒩_t` |
| Период обновлений | каждые 100 шагов среды | статья («update the network parameters after every 100 samples»), `openai/maddpg`: `t % 100 == 0`; `update_every` (53), `--update-every` |
| Порог заполненности буфера | batch_size · max_episode_len | `openai/maddpg`: `max_replay_buffer_len`; `warmup_steps` (54), `--warmup-steps` |
| Обновлений на один шаг обновления | 1 | статья/код; `updates_per_step` (52), `--updates-per-step` |
| Клип нормы градиента | 0.5 | `openai/maddpg`: `grad_norm_clipping=0.5`; `grad_clip` (56), `--grad-clip` |
| L2-регуляризация выхода политики | 10⁻³ | `openai/maddpg`: `loss = pg_loss + p_reg * 1e-3`; `actor_reg` (57), `--actor-reg` |
| Parameter sharing | вкл. (одна сеть на однородных AUV) | статья использует отдельные сети на агента; в репозитории по умолчанию общие сети для однородных AUV; `share_networks` (58), `--no-share-networks` |

## 6. Замечания о реализации для AUV

- Среда: Webots или MATLAB (`WebotsEnv`, `MatlabEnv` в `auv_marl/core.py`); дымовой тест — `MockAUVEnv`.
- Глобальное состояние x = concat(o_1, …, o_N) (`train_maddpg`: `obs.reshape(-1)`), как в статье: «x could consist of the observations of all agents».
- Действие политики μ_i(o_i) масштабируется линейно из tanh ∈ (−1, 1) в физические границы [low, high] и обрезано к ним в цикле обучения (F9); адаптер среды получает уже физические действия и дополнительно клиппирует к `action_space`.
- Награда команды: в однородной команде AUV награда общая (r_1 = … = r_N = r); критики в режиме parameter sharing получают одинаковый r, а раздельные сети (`--no-share-networks`) поддерживают индивидуальные r_i, как в статье для смешанных/конкурентных сценариев.
- Расширение с двойным критиком и задержанными обновлениями политики: MATD3 (Ackermann et al., 2019) — `auv_marl/td3.py`, формулы в `docs/formulas_td3.md`.


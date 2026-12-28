# MATD3 / TD3 (Multi-Agent Twin Delayed DDPG) — формулы и соответствие коду

Модуль: `auv_marl/td3.py` · Запуск: `python -m auv_marl.td3 --env mock --episodes 50 --max-steps 100`
Источники формул:
- Ackermann J., Gabler V., Osa T., Sugiyama M. «Reducing Overestimation Bias in Multi-Agent Domains Using Double Centralized Critics» (arXiv:1910.01465v2, 2019) — MATD3;
- Fujimoto S., van Hoof H., Meger D. «Addressing Function Approximation Error in Actor-Critic Methods» (ICML 2018, arXiv:1802.09477) — исходный TD3: двойной критик, сглаживание target-политики, задержанные обновления политики.

## 1. Постановка для команды AUV

Марковская игра с N агентами (как в MADDPG): глобальное состояние x, частные наблюдения o_i,
детерминированные политики μ_i(o_i | θ_i), награды r_i: S × A_1 × … × A_N ↦ ℝ, возврат
R_i = Σ_{t=0}^{T} γ^t r_i^t. CTDE: исполнение по локальному o_i; критики при обучении видят
глобальное состояние x и совместные действия всех агентов A = (a_1, …, a_N).
Для однородной команды AUV награда общая r_1 = … = r_N = r; по умолчанию сети общие
(parameter sharing), флаг `share_networks=False` включает отдельные сети на агента.

Обозначения: o_i — локальное наблюдение агента i; x — глобальное состояние (конкатенация o_1..o_N);
a_i — действие агента i; μ_i(·|θ_i) — детерминированная политика; θ_i' — параметры её target-копии μ'_i;
Q_{i,1}(x, A | φ_{i,1}), Q_{i,2}(x, A | φ_{i,2}) — пара централизованных критиков агента i;
Q̄'_{i,1}, Q̄'_{i,2} — их target-копии; γ — дисконт; τ — коэффициент мягкого обновления;
r_i — награда агента i; d ∈ {0, 1} — флаг завершения эпизода; 𝒟 — буфер воспроизведения;
d_policy = policy_delay — задержка обновления политики и target-сетей (в статье MATD3 d=2).

## 2. Функции ценности и преимущества

**V1. Централизованная Q-функция (пара критиков агента i).**
```
Q_{i,j}(x, a_1, …, a_N) = 𝔼 [ Σ_{l≥0} γ^l r_i^{t+l} | x_t = x, A_t = (a_1, …, a_N) ],   j ∈ {1, 2}
```
Уравнение Беллмана в марковской игре с двойным критиком (clipped double-Q):
```
Q_{i,j}*(x, A) = 𝔼_{x' ~ P(·|x, A)} [ r_i(x, A) + γ · min_{k=1,2} Q_{i,k}*(x', A') ],   A' = (μ'_1(o'_1), …, μ'_N(o'_N))
```

**V2. Функция ценности состояния (неявно).**
```
V_i(x) = Q_{i,1}(x, μ_1(o_1), …, μ_N(o_N))
```
Отдельная сеть V_i не строится; в градиенте политики используется только первый критик Q_{i,1}
(в статье MATD3: «The policies are updated similar to (4), but using Q_{i,θ_1} instead of Q_i»).

**V3. Целевое значение критика и TD-ошибка (двойной минимум + сглаживание).**
```
ε_j ~ clip( N(0, σ_target), −c, c )                          (шум сглаживания target-политики)
a'_j = clip( μ'_j(o'_j) + ε_j, low, high )                     (target-действие агента j с шумом)
y_i = r_i + γ (1 − d) · min_{k=1,2} Q_{i,k}(x', a'_1, …, a'_N)
δ_{i,j} = Q_{i,j}(x, A) − y_i
```
Точно по статье (ур. 5): y_i = r_i + γ min_{j=1,2} Q^π_{i,θ'_j}(x', μ'_1(o'_1) + ε, …, μ'_N(o'_N) + ε);
множитель (1 − d) добавлен в реализации, как в MADDPG-коде команды.

**V4. Функция преимущества (детерминированный policy gradient).**
```
∇_{θ_i} J(μ_i) = 𝔼_{x, A~𝒟} [ ∇_{θ_i} μ_i(o_i) · ∇_{a_i} Q_{i,1}(x, A)|_{a_i = μ_i(o_i)} ]
```
Явного GAE нет; роль преимущества играет ∇_{a_i} Q_{i,1} в точке a_i = μ_i(o_i) (только первый критик).

**V5. Мотивация метода — переоценка MADDPG (раздел 3 статьи).**
```
При P(s'|s, a_1, …, a_N) ≈ P(s'|s, a_i):  Q_i^π(x, A) ≈ Q_i^π(x, a_i);
min_{k=1,2} в цели y_i снижает переоценку: завышенное действие реже выбирается
политикой и ошибка не распространяется в цель обучения.
```

**V6. Мягкое обновление target-сетей (раз в d обновлений политики).**
```
θ_i' ← τ θ_i + (1 − τ) θ_i',   φ_{i,j}' ← τ φ_{i,j} + (1 − τ) φ_{i,j}',   j ∈ {1, 2}
```
выполняется только на шаге обновления политики (t mod d == 0), а не на каждом шаге критика.

## 3. Формулы алгоритма

**F1. Детерминированная политика (актор агента i).**
```
μ_i(o_i) = low + (high − low) ⊙ (tanh(MLP_i(o_i)) + 1)/2
```
`raw_i(o_i) = MLP_i(o_i)` — сырой выход до tanh для L2-регуляризации политики.

**F2. Совместные действия и вход критиков (CTDE).**
```
A_t = (a_1^t, …, a_N^t),   x_t = concat(o_1^t, …, o_N^t)
Q_{i,j}(x, A) = MLP_{i,j}( concat(x, a_1, …, a_N) ),   j ∈ {1, 2}
```

**F3. Целевое значение критика (clipped double-Q + сглаживание target-политики).**
```
y_i = r_i + γ (1 − d) · min_{k=1,2} Q'_{i,k}( x', μ'_1(o'_1) + ε_1, …, μ'_N(o'_N) + ε_N )
ε_j ~ clip( N(0, σ_target), −c, c ),   σ_target = 0.2, c = 0.5
```

**F4. Сглаживание target-политики (ко всем действиям агентов в цели критика).**
```
a'_j = clip( μ'_j(o'_j) + ε_j, low, high ),   ε_j ~ clip( N(0, σ_target), −c, c )
```
по статье MATD3: «adding clipped Gaussian noise ε = clip(N(0, σ), −c, c) to the actions of all
agents in the critic update: a'_j = μ'_{θ'_j}(o'_j) + ε».

**F5. Текущие оценки обоих критиков.**
```
Q_{i,1}(x, A), Q_{i,2}(x, A),   A = (a_1, …, a_N) из буфера
```

**F6. Потери обоих критиков (MSE по мини-батчу из буфера).**
```
L(φ_{i,1}) = (1/S) Σ_b ( Q_{i,1}(x^b, A^b) − y_i^b )²
L(φ_{i,2}) = (1/S) Σ_b ( Q_{i,2}(x^b, A^b) − y_i^b )²
L_total = L(φ_{i,1}) + L(φ_{i,2}),   ‖∇_φ L_total‖ ≤ grad_clip = 0.5
```

**F7. Задержанное обновление политики (delayed policy update).**
```
t ← t + 1                         (число шагов обновления критика)
каждый шаг t:       обновить φ_{i,1}, φ_{i,2} по F6
при t mod d == 0:   обновить θ_i по F8 и target-сети по F9 (d = policy_delay = 2)
```

**F8. Потеря политики агента i (используется только первый критик).**
```
a_i = μ_i(o_i),   A^{(i)} = (a_1, …, a_{i−1}, μ_i(o_i), a_{i+1}, …, a_N)
J(θ_i) = −(1/S) Σ_b Q_{i,1}(x^b, A^{(i),b}) + c_reg · (1/S) Σ_b ‖raw_i(o_i^b)‖²
c_reg = 10⁻³
```

**F9. Мягкое обновление target-сетей (при t mod d == 0).**
```
θ' ← τ θ + (1 − τ) θ',   φ' ← τ φ + (1 − τ) φ'
τ = 0.01 в MATD3 (в статье Ackermann et al. τ подбирается по сетке 0.005; 0.01 — значение MADDPG;
в TD3 Fujimoto et al. τ = 0.005)
```

**F10. Буфер, периодичность обновления, мини-батч.**
```
𝒟 — кольцевой буфер ёмкостью 10⁶ переходов (x, o, a, r, x', o', d).
Обновление после каждых 100 шагов среды при заполненном буфере (≥ batch_size · горизонт эпизода).
Мини-батч S = 1000 (лучшее значение из сетки MATD3 b ∈ {256, 1000}; в статье для Ant — b = 100).
```

**F11. Исследование (шум действия).**
```
a_i = μ_i(o_i) + ε_expl,   ε_expl ~ N(0, σ_expl²), σ_expl = 0.1 (TD3: N(0, 0.1))
```
Действие обрезается к границам среды [low, high].

## 4. Соответствие формул и кода (таблица)

| Формула | Где в коде (файл `auv_marl/td3.py`) |
|---|---|
| V1. Q_i(x, A) — пара централизованных критиков | `TwinCentralizedCritic.__init__`: `in_dim = state_dim + n_agents * act_dim` — 95, `self.q1 = mlp(in_dim, hidden, 1, activation)` — 96, `self.q2 = mlp(in_dim, hidden, 1, activation)` — 97; `forward`: `x = torch.cat([state, joint_action], dim=-1)` — 101, `return self.q1(x), self.q2(x)` — 102; создание критиков — 180–181, target-критиков — 182–183 |
| V2. V_i(x) = Q_{i,1}(x, μ_1(o_1), …, μ_N(o_N)) | отдельной сети нет; первый критик в градиенте политики: `q1_policy, _ = critic(state, joint_mod)` — 265 |
| V3. y_i = r_i + γ(1 − d) min_{k=1,2} Q'_{i,k}(x', A'), δ_{i,j} | `MATD3.update`: `q1_next, q2_next = critic_tgt(next_state, joint_next)` — 244; `q_next_min = torch.min(q1_next, q2_next)` — 245; `y = rewards[:, i] + self.cfg.gamma * (1.0 - dones) * q_next_min` — 246; `q1_now, q2_now = critic(state, joint_now)` — 247 |
| V4. Преимущество через ∇_{a_i} Q_{i,1} | `MATD3.update`: `own_action = actor(obs[:, i])` — 261; подстановка в слот агента `joint_mod[:, start:start + own_action.shape[-1]] = own_action` — 264; `q1_policy, _ = critic(state, joint_mod)` — 265; `actor_loss = -q1_policy.mean() + self.cfg.actor_reg * p_reg` — 267 |
| V5. Мотивация (переоценка MADDPG) | шапка файла (строки 13–15) и docstring `TwinCentralizedCritic`; реализована min-целью в строке 245 |
| V6. Мягкое обновление target-сетей (раз в d) | `MATD3.update` внутри условия `if self.critic_updates % self.cfg.policy_delay == 0` — 256: цикл по target-политикам — 273, `soft_update(a_t, a, self.cfg.tau)` — 274; цикл по target-критикам — 275, `soft_update(c_t, c, self.cfg.tau)` — 276; сама функция — `auv_marl/core.py`, `soft_update` строки 142–146; начальная копия `hard_update` — 184–187 |
| F1. μ_i(o_i) = low + (high − low)(tanh(MLP) + 1)/2 | `DeterministicActor.forward`: `raw = torch.tanh(self.body(obs))` — 85; `return self.act_low + (raw + 1.0) * 0.5 * (self.act_high - self.act_low)` — 86; тело MLP `self.body = mlp(...)` — 75; `DeterministicActor.raw` — 79–81 (возврат `return self.body(obs)` — 81) |
| F2. Совместные действия A, A' и глобальное состояние x | `MATD3.joint_actions` — 222–227 (текущие действия: `torch.stack(..., dim=1)` — 227); `MATD3.update`: `joint_now = actions.reshape(...)` — 234; `next_actions = self.target_actions(next_obs, smoothed=True)` — 235; `joint_next = next_actions.reshape(...)` — 236; буфер `JointReplayBuffer.add`: `self.state[i] = state` — 136, `self.next_state[i] = next_state` — 140 |
| F3. Цель критика y_i с минимумом по двум критикам | `MATD3.update`: `q1_next, q2_next = critic_tgt(next_state, joint_next)` — 244; `q_next_min = torch.min(q1_next, q2_next)` — 245; `y = rewards[:, i] + self.cfg.gamma * (1.0 - dones) * q_next_min` — 246 |
| F4. Сглаживание target-политики | `MATD3.target_actions` (строки 209–220): `acts = [self.actors_target[...](next_obs[:, i]) ...]` — 211, `out = torch.stack(acts, dim=1)` — 212; `noise = self.cfg.target_noise * torch.randn_like(out)` — 214; `noise = noise.clamp(-self.cfg.noise_clip, self.cfg.noise_clip)` — 215; `out = out + noise` — 216; обрезка к границам `out = torch.max(torch.min(out, high), low)` — 219 |
| F5. Текущие оценки Q_{i,1}, Q_{i,2} | `MATD3.update`: `q1_now, q2_now = critic(state, joint_now)` — 247 |
| F6. Потери критиков MSE, клип градиента, шаг Adam | `MATD3.update`: `critic_loss_1 = (q1_now - y).pow(2).mean()` — 248; `critic_loss_2 = (q2_now - y).pow(2).mean()` — 249; `critic_loss = critic_loss_1 + critic_loss_2` — 250; `critic_loss.backward()` — 252; `nn.utils.clip_grad_norm_(critic.parameters(), self.cfg.grad_clip)` — 253; `self.opt_critics[net].step()` — 254; оптимизаторы Adam lr=1e-3: `self.opt_critics = [torch.optim.Adam(...)]` — 189 (политик — 188) |
| F7. Задержанные обновления политики | `MATD3.__init__`: `self.critic_updates = 0` — 174; `MATD3.update`: `self.critic_updates += 1` — 233; условие `if self.critic_updates % self.cfg.policy_delay == 0` — 256; шаг политики и target-сетей — 257–276 |
| F8. Потеря политики (только первый критик) + L2-регуляризация | `MATD3.update`: `own_action = actor(obs[:, i])` — 261; `joint_mod = joint_now.clone()` — 262; `start = i * own_action.shape[-1]` — 263; подстановка — 264; `q1_policy, _ = critic(state, joint_mod)` — 265; `p_reg = actor.raw(obs[:, i]).pow(2).mean()` — 266; `actor_loss = -q1_policy.mean() + self.cfg.actor_reg * p_reg` — 267; `actor_loss.backward()` — 269; `clip_grad_norm_(actor.parameters(), self.cfg.grad_clip)` — 270; `self.opt_actors[net].step()` — 271 |
| F9. Мягкое обновление target-сетей при t mod d == 0 | `soft_update(a_t, a, self.cfg.tau)` — 274; `soft_update(c_t, c, self.cfg.tau)` — 276 |
| F10. Буфер, периодичность обновлений, мини-батч | `JointReplayBuffer.__init__` — 113–128; `add` — 130–143 (`self.dones[i, 0] = float(done)` — 141); `sample` — 145–154; `train_td3`: `buffer = JointReplayBuffer(...)` — 295; `horizon = env.max_steps ...` — 299; `warmup = ... cfg.batch_size * horizon` — 300; условие обновления `if len(buffer) >= warmup and total_steps % cfg.update_every == 0` — 313; `controller.update(buffer.sample(cfg.batch_size))` — 314 |
| F11. Шум исследования и обрезка к границам | `MATD3.act`: `if noise_std > 0.0` — 202; `actions = actions + rng.normal(0.0, noise_std, ...)` — 204; `return np.clip(actions, low, high)` — 207; вызов в цикле обучения `actions = controller.act(obs, noise_std=cfg.exploration_noise, rng=rng)` — 305 |
| Гиперпараметры по умолчанию | `TD3Config` (строки 43–62): γ=0.95 (46), τ=0.01 (47), lr_actor=1e-2 (48), lr_critic=1e-2 (49), batch_size=1000 (50), buffer_size=1e6 (51), hidden=(64,64) (52), activation="relu" (53), exploration_noise=0.1 (54), target_noise=0.2 (55), noise_clip=0.5 (56), policy_delay=2 (57), update_every=100 (58), warmup_steps=None (59), grad_clip=0.5 (60), actor_reg=1e-3 (61), share_networks=True (62) |

## 5. Гиперпараметры по умолчанию (MATD3 Ackermann et al., 2019; TD3 Fujimoto et al., 2018)

В статье MATD3 гиперпараметры выбираются сеткой по learn rate α ∈ {0.01, 0.003, 0.001}, mini-batch b ∈ {256, 1000}
и policy update frequency d ∈ {1, 2, 3}; лучшие значения: **α = 0.01, b = 1000, d = 2** (раздел 5.1).
Остальные значения взяты из MADDPG Lowe et al. (2017: γ = 0.95, τ = 0.01, Adam, буфер 10⁶) и TD3 Fujimoto et al., 2018.

| Параметр | Значение | Источник / константа |
|---|---|---|
| γ (дисконт) | 0.95 | MATD3 наследует значения MADDPG (статья: γ = 0.95 в таблице экспериментов); `TD3Config.gamma` (46), `--gamma` |
| τ (мягкое обновление) | 0.01 | MATD3: τ = 0.01 (таблица статьи; сетка τ ∈ {0.005, 0.01} для Ant, лучшее 0.01); TD3: 0.005; `TD3Config.tau` (47), `--tau` |
| η_actor (политика, Adam) | 0.01 | MATD3: лучшее α = 0.01 из сетки; TD3: 1e-3; `lr_actor` (48), `--lr-actor` |
| η_critic (критик, Adam) | 0.01 | MATD3: лучшее α = 0.01; TD3: 1e-3; `lr_critic` (49), `--lr-critic` |
| batch size S | 1000 | MATD3: лучшее b = 1000 из сетки; TD3: 100; Ant: b=100; `batch_size` (50), `--batch-size` |
| ёмкость буфера 𝒟 | 10⁶ переходов | MADDPG/MATD3 (таблица: 10⁶); `buffer_size` (51), `--buffer-size` |
| Скрытые слои MLP | 64 × 64, ReLU | MATD3: «two hidden layers with 64 units each», ReLU; Ant: 400×300; `hidden` (52), `activation` (53), `--hidden` |
| Шум исследования σ_expl | 0.1 | TD3: N(0, 0.1); в статье MATD3 формула a_i ~ μ_i(o_i) + ε без числового значения; в репозитории 0.1 как у TD3; `exploration_noise` (54), `--exploration-noise` |
| Шум сглаживания target-политики σ_target | 0.2 | TD3: ε ~ N(0, 0.2); MATD3: ε = clip(N(0, σ), −c, c); `target_noise` (55), `--target-noise` |
| Клип шума сглаживания c | 0.5 | TD3/MATD3: c = 0.5; `noise_clip` (56), `--noise-clip` |
| Задержка обновления политики d | 2 | MATD3: лучшее d = 2 из сетки {1, 2, 3}; TD3: policy_freq = 2; `policy_delay` (57), `--policy-delay` |
| Период обновлений | каждые 100 шагов среды | MADDPG/MATD3: обновление раз в 100 шагов (как MADDPG); `update_every` (58), `--update-every` |
| Порог заполненности буфера | batch_size · max_episode_len | MADDPG `max_replay_buffer_len`; `warmup_steps` (59), `--warmup-steps` |
| Клип нормы градиента | 0.5 | MADDPG `grad_norm_clipping = 0.5`; `grad_clip` (60), `--grad-clip` |
| L2-регуляризация выхода политики | 10⁻³ | MADDPG `p_reg * 1e-3`; `actor_reg` (61), `--actor-reg` |
| Parameter sharing | вкл. (одна сеть на однородных AUV) | в статье MATD3 сети обучаются на агента (одна политика и пара критиков на каждого); для однородной команды AUV в репозитории по умолчанию общие сети; `share_networks` (62), `--no-share-networks` |

## 6. Замечания о реализации для AUV

- Среда: Webots или MATLAB (`WebotsEnv`, `MatlabEnv` в `auv_marl/core.py`); дымовой тест — `MockAUVEnv`.
- Глобальное состояние x = concat(o_1, …, o_N) (`train_td3`: `obs.reshape(-1)`), как в MADDPG.
- Политика μ_i(o_i) масштабируется линейно из tanh ∈ (−1, 1) в физические границы [low, high]; шум исследования и сглаживание target-политики добавляются к действиям в физических единицах и обрезаются к [low, high] (F4, F11).
- Награда команды: однородная команда AUV получает общую награду (r_1 = … = r_N = r); раздельные сети (`--no-share-networks`) поддерживают индивидуальные r_i.
- Двойной критик реализован как пара MLP (`self.q1`, `self.q2`) внутри одного модуля `TwinCentralizedCritic` и обучается одним оптимизатором суммой потерь (F6); в градиенте политики участвует только первый критик Q_{i,1} (F8).
- Задержка обновления политики считается по глобальному счётчику `critic_updates` (t mod d == 0), а не отдельно по каждому агенту: при одном шаге `update` обновляются критики всех агентов, а при `t mod d == 0` — политики и target-сети всех агентов (F7, F9).
- Отличие от MADDPG (`auv_marl/maddpg.py`): один критик на агента вместо пары, цель без минимума по двум критикам, политика и target-сети обновляются каждый шаг критика вместо задержки d, цель критика использует чистые target-действия без шума сглаживания.
- Замечание статьи MATD3 (раздел 5.1, «Target Policy Smoothing»): в проведённых экспериментах авторы не обнаружили значимого преимущества сглаживания target-политики для MATD3 (в отличие от TD3), но сохранили его в алгоритме как регуляризацию; в репозитории оно включено по умолчанию (`target_noise=0.2`, `noise_clip=0.5`) и может быть уменьшено через `--target-noise 0`. Задержка политики d=2 в статье даёт меньшую дисперсию результатов и более высокую итоговую награду в кооперативных задачах.


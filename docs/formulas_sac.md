# SAC (Soft Actor-Critic) — формулы и соответствие коду

Модуль: `auv_marl/sac.py` · Запуск: `python -m auv_marl.sac --env mock --episodes 50`
Источник формул: Haarnoja T. et al. «Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor» (ICML 2018) и «Soft Actor-Critic Algorithms and Applications» (arXiv:1812.05905).

## 1. Постановка для команды AUV

N агентов (AUV) с общей параметризованной политикой π_θ(aᵢ|sᵢ) и общим буфером переходов команды 𝒟.
Агент i исполняет действие aᵢ по своему наблюдению sᵢ; обучаемые сети общие для всех агентов
(parameter sharing), градиенты усредняются по мини-батчу переходов всех агентов.
MDP максимальной энтропии: цель — максимизировать 𝔼[Σₜ γᵗ (rₜ + α H(π(·|sₜ)))].

Обозначения: s, a — наблюдение и действие одного перехода; s' — следующее наблюдение;
r — награда; d ∈ {0,1} — флаг завершения эпизода; γ — дисконт; τ — коэффициент мягкого обновления;
Q_φ1, Q_φ2 — два critic'а; Q_tgt — их target-копии (φ̄); π_θ — политика; α — коэффициент энтропии;
H̄ — целевая энтропия; η — скорость обучения.

## 2. Функции ценности и преимущества

**V1. Функция ценности состояния V_soft(s).**
```
V_soft(s) = 𝔼_{a ~ π_θ(·|s)} [ Q_soft(s, a) − α log π_θ(a|s) ]
```
Оптимальный вид (soft Bellman equation):
```
V*(s) = α log ∫ exp( Q*(s, a) / α ) da
```

**V2. Функция ценности действия Q_soft(s, a).**
```
Q_soft(s, a) = r(s, a) + γ · 𝔼_{s' ~ P(·|s,a)} [ V_soft(s') ]
             = r(s, a) + γ · 𝔼_{s' ~ P(·|s,a), a' ~ π_θ(·|s')} [ Q_soft(s', a') − α log π_θ(a'|s') ]
```
Целевое значение critic'а (soft Bellman backup) — выборочная оценка правой части:
```
y = r + γ (1 − d) · 𝔼_{a' ~ π_θ(·|s')} [ min_i Q_φ̄i(s', a') − α log π_θ(a'|s') ]
```
При d = 1 имеем y = r, что соответствует граничному условию Q_soft(s, a) = r(s, a).

**V3. Функция преимущества (soft advantage function).**
```
A_soft(s, a) = Q_soft(s, a) − V_soft(s)
             = Q_soft(s, a) − 𝔼_{a' ~ π_θ(·|s)} [ Q_soft(s, a') − α log π_θ(a'|s) ]
```

Цель политики SAC в терминах преимущества:
```
J_π(θ) = 𝔼_{s ~ 𝒟} [ α log π_θ(a'|s) − Q_soft(s, a') ]
       = 𝔼_{s ~ 𝒟} [ −( Q_soft(s, a') − V_soft(s) ) ] + const   при фиксированном V_soft(s)
       = − 𝔼_{s ~ 𝒟} [ A_soft(s, a') ]
```
В коде отдельные сети V_soft и A_soft не строятся: роль V_soft выполняет soft Bellman backup
(цель critic'а содержит энтропийное слагаемое −α log π), а роль A_soft — функция потерь политики
`loss = (α log π_θ(a'|s) − min_i Q_φi(s, a'))`, отличающаяся от −A_soft лишь константой V_soft(s).

## 3. Формулы алгоритма

**F1. Гауссова политика с tanh-сжатием.**
```
μ(s), log σ(s) = MLP_θ(s)          (log σ ∈ [log σ_min, log σ_max])
ε ~ N(0, I),   a_pre = μ(s) + σ(s) ⊙ ε        (reparameterization trick)
a = tanh(a_pre)
```

**F2. Логарифм вероятности с поправкой Якобиана tanh.**
```
log π_θ(a|s) = Σᵢ [ log N(εᵢ; 0, 1) − log(1 − tanh²(a_preᵢ) + 10⁻⁶) ]
              = Σᵢ [ log N(εᵢ; 0, 1) − log(1 − aᵢ² + 10⁻⁶) ]
```

**F3. Клиппированная double-Q оценка (clipped double-Q trick).**
```
Q_min(s, a) = min( Q_φ1(s, a), Q_φ2(s, a) )
```

**F4. Целевое значение для critic'а (soft Bellman backup).**
```
a' ~ π_θ(·|s'),   log π_θ(a'|s')
y = r + γ (1 − d) · ( min( Q_φ̄1(s', a'), Q_φ̄2(s', a') ) − α log π_θ(a'|s') )
```

**F5. Функция потерь critic'ов (TD-ошибка / MSE).**
```
δ_Q(s, a) = Q_φi(s, a) − y            (TD-ошибка)
J_Q(φ₁, φ₂) = ½ · 𝔼_{(s,a,r,s',d) ~ 𝒟} [ (Q_φ1(s,a) − y)² + (Q_φ2(s,a) − y)² ]
```

**F6. Мягкое обновление target-критиков (Polyak averaging).**
```
φ̄ⱼ ← τ φⱼ + (1 − τ) φ̄ⱼ,   j = 1, 2,   τ ≪ 1
```

**F7. Функция потерь политики.**
```
a' = tanh(μ_θ(s) + σ_θ(s) ⊙ ε),  ε ~ N(0, I)
J_π(θ) = 𝔼_{s ~ 𝒟} [ α · log π_θ(a'|s) − Q_min(s, a') ]
```

**F8. Обновление политики (градиент).**
```
∇_θ J_π(θ) = ∇_θ 𝔼[ α log π_θ(a'|s) − Q_φ1(s, a') ]     (через reparameterization)
θ ← θ − η ∇_θ J_π(θ)
```

**F9. Обновление critic'ов.**
```
φⱼ ← φⱼ − η ∇_φⱼ J_Q(φ₁, φ₂)
```

**F10. Целевая энтропия (автоматическая настройка α).**
```
H̄ = −dim(A) · scale        (по умолчанию scale = 1: H̄ = −|A|)
```

**F11. Функция потерь для коэффициента α (через log α).**
```
J_α = 𝔼_{s ~ 𝒟} [ −α · ( log π_θ(a'|s) + H̄ ) ],   α = exp(log α)
log α ← log α − η ∇_{log α} J_α
```

**F12. Масштабирование действия из tanh-выхода в границы среды AUV.**
```
a_env = b + S ⊙ a,   S = (high − low)/2,   b = (high + low)/2
```

## 4. Соответствие формул и кода (таблица)

| Формула | Где в коде (файл `auv_marl/sac.py`) |
|---|---|
| V1. V_soft(s) = E_a[Q_soft(s,a) − α log π(a|s)] | отдельной сети V нет; роль V_soft выполняет soft Bellman backup F4 (строка 191: энтропийное слагаемое `- self.alpha() * logp_next`); `V*(s)` — оптимальный вид, в коде не вычисляется |
| V2. Q_soft(s,a) = r + γ E[V_soft(s')]; цель y | `TwinCritic` оценивает Q_soft через Q_φ1, Q_φ2 (строки 147–150); цель y — `SACAgent.update_critic`, строка 191 (`y = rew + self.cfg.gamma * (1.0 - done) * (q_tgt - self.alpha() * logp_next)`) |
| V3. A_soft(s,a) = Q_soft(s,a) − V_soft(s) | в коде отдельно не вычисляется; −A_soft с точностью до константы V_soft(s) реализует функция потерь политики F7 (строка 205) |
| F1. μ, log σ из MLP; ε ~ N(0,I); a_pre = μ + σ⊙ε; a = tanh(a_pre) | `GaussianPolicy.forward` (строки 113–118), `GaussianPolicy.sample` (строки 120–129: `eps = normal.rsample()` — строка 124, `a_pre = mu + std * eps` — 125, `action = torch.tanh(a_pre)` — 126) |
| F2. log π с поправкой Якобиана | `GaussianPolicy.sample`: `log_prob = normal.log_prob(eps) - torch.log(1.0 - action.pow(2) + 1e-6)` — строка 127 |
| F3. Q_min = min(Q_φ1, Q_φ2) | `TwinCritic.min_q` (строки 152–155, `return torch.min(q1, q2)` — 155) |
| F4. y = r + γ(1−d)(min Q_tgt(s',a') − α log π(a'|s')) | `SACAgent.update_critic` (строки 184–198: `a_next, logp_next = self.policy.sample(next_obs)` — 189, `q_tgt = self.critic_target.min_q(...)` — 190, строка 191) |
| F5. J_Q = ½ E[(Q1−y)²+(Q2−y)²] | `SACAgent.update_critic`: `loss = ((q1 - y).pow(2) + (q2 - y).pow(2)).mean() * 0.5` — строка 193 |
| F6. Мягкое обновление φ̄ ← τφ + (1−τ)φ̄ | `core.soft_update` (вызов в `update_critic`, строка 197); сама реализация — `auv_marl/core.py`, функция `soft_update` |
| F7. J_π(θ) = E[α log π(a'|s) − Q_min(s,a')] | `SACAgent.update_actor` (строки 200–209: `act, logp = self.policy.sample(obs)` — 203, `q_min = self.critic.min_q(obs, act)` — 204, `loss = (self.alpha().detach() * logp - q_min).mean()` — 205) |
| F8. Градиент и шаг обновления θ | `SACAgent.update_actor`: `loss.backward()` — строка 207, `self.opt_policy.step()` — строка 208 |
| F9. Обновление критиков φ1, φ2 | `SACAgent.update_critic`: `loss.backward()` — 195, `self.opt_critic.step()` — 196 |
| F10. H̄ = −scale · dim(A) | `SACAgent.__init__`: `self.target_entropy = -cfg.target_entropy_scale * act_dim` — строка 178; значение по умолчанию `target_entropy_scale = 1.0` — `SACConfig` (строка 45) |
| F11. J_α = −E[α(logπ + H̄)], шаг по log α | `SACAgent.update_alpha` (строки 211–220: `loss = -(self.log_alpha * (logp + self.target_entropy)).mean()` — 216, `loss.backward()` — 218, `self.opt_alpha.step()` — 219); α = exp(log α) в `SACAgent.alpha` (строка 182) |
| F12. Масштабирование действия в границы среды | `GaussianPolicy.scale` (строки 131–133); буферы `act_scale`, `act_bias` задаются в `GaussianPolicy.__init__` (строки 110–111); вызов в `SACAgent.act` (строка 231) |

## 5. Гиперпараметры по умолчанию (Haarnoja et al., 2018)

| Параметр | Значение | Константа/флаг |
|---|---|---|
| γ (дисконт) | 0.99 | `SACConfig.gamma`, `--gamma` |
| η (скорость обучения) | 3·10⁻⁴ (Adam) | `SACConfig.lr`, `--lr` |
| τ (мягкое обновление) | 0.005 | `SACConfig.tau`, `--tau` |
| Размер мини-батча | 256 | `SACConfig.batch_size`, `--batch-size` |
| Скрытые слои | [256, 256] | `SACConfig.hidden`, `--hidden` |
| Ёмкость буфера | 10⁵ переходов | `SACConfig.buffer_size`, `--buffer-size` |
| H̄ / множитель | −|A| (scale = 1.0) | `SACConfig.target_entropy_scale`, `--target-entropy-scale` |
| Обновлений на шаг среды | 1 | `SACConfig.updates_per_step`, `--updates-per-step` |

## 6. Замечания о реализации для AUV

- Среда: Webots или MATLAB (адаптеры `WebotsEnv`, `MatlabEnv` в `auv_marl/core.py`); для дымового теста без симуляторов используется `MockAUVEnv`.
- Наблюдения и действия одного агента: `s_i ∈ ℝ^{obs_dim}`, `a_i ∈ ℝ^{action_dim}`; действие политики ограничено `(−1, 1)` через tanh и линейно масштабируется в границы среды (F12).
- Общий буфер `ReplayBuffer` хранит переходы всех N агентов шага команды единым пулом (`buffer.add` раскладывает шаг на N строк), что соответствует централизованному обучению с исполнением по наблюдениям агентов (CTDE).
- Стохастическая политика: исполняемое действие в среде — выборка `a = tanh(μ + σ⊙ε)`; детерминированное действие для оценки политики — `tanh(μ)` (`SACAgent.act`).

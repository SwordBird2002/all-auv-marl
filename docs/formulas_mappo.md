# MAPPO (Multi-Agent PPO) — формулы и соответствие коду

Модуль: `auv_marl/mappo.py` · Запуск: `python -m auv_marl.mappo --env mock --episodes 50`
Источник формул: Yu C., Velu A., Vinitsky E., Gao J., Wang Y., Bayen A., Wu Y. «The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games» (NeurIPS 2022 Datasets & Benchmarks, arXiv:2103.01955); официальная реализация `marlbenchmark/on-policy`.

## 1. Постановка для команды AUV

DEC-POMDP с общей наградой команды: ⟨𝒮, 𝒜, O, R, P, N, γ⟩.
N однородных AUV; агент i наблюдает o_i = O(s, i) (локальное наблюдение), исполняет действие
a_i ~ π_θ(a_i | o_i) (децентрализованное исполнение); обучение централизованное (CTDE):
критик V_φ видит глобальное состояние s (конкатенацию наблюдений всех AUV) — только на обучении.
Цель: максимизировать J(θ) = 𝔼[ Σ_t γ^t R(s_t, A_t) ], A_t = (a_t^1, …, a_t^N).

Обозначения: o_i — локальное наблюдение агента i; s — глобальное состояние;
a_i — действие агента i; π_θ_old — политика на момент сбора rollout; π_θ — текущая политика;
V_φ(s) — централизованная функция ценности; γ — дисконт; λ — параметр GAE; ε — клиппирование;
σ — коэффициент энтропии; d_t ∈ {0,1} — флаг завершения эпизода после шага t;
r_t — награда команды (общая для всех агентов).

## 2. Функции ценности и преимущества

**V1. Функция ценности состояния (централизованная, MAPPO).**
```
V_φ(s) = 𝔼_{π_θ, P} [ Σ_{l≥0} γ^l R(s_{t+l}, A_{t+l}) | s_t = s ]
```
Оптимальное уравнение Беллмана:
```
V*(s) = 𝔼_{A ~ π_θ(·|o)} [ R(s, A) + γ · 𝔼_{s' ~ P(·|s, A)} [ V*(s') ] ]
```

**V2. Функция ценности действия Q-функция (определяется для вывода преимущества).**
```
Q_φ(s, A) = 𝔼 [ R(s, A) + γ · V_φ(s') | s, A ]
```
В MAPPO отдельная сеть Q_φ не обучается: Q-оценка заменяется одношаговой TD-ошибкой δ_t в GAE.

**V3. Функция преимущества A_t (GAE с централизованной V_φ).**
```
δ_t = R_t + γ (1 − d_t) V_φ(s_{t+1}) − V_φ(s_t)                  (TD-ошибка)
Â_t = Σ_{l=0}^{T−t} (γλ)^l δ_{t+l}                                (Generalized Advantage Estimation)
```
Рекурсивная форма, реализованная в коде:
```
Â_t = δ_t + γ λ (1 − d_t) Â_{t+1},   Â_T = δ_T
```
Цель ценности критика (reward-to-go, используемая в value-loss):
```
R̂_t = Â_t + V_φ(s_t)
```

**V4. Нормировка преимуществ по батчу.**
```
Â_t ← (Â_t − mean Â) / (std Â + 10⁻⁵)
```

**V5. Нормировка цели ценности (ValueNorm).**
```
mean_deb = running_mean / max(debiasing_term, ε)
var_deb  = max(running_mean_sq/debiasing_term − mean_deb², 10⁻²)
target_norm = (R̂ − mean_deb) / sqrt(var_deb)
running_mean ← β · running_mean + (1 − β) · batch_mean(R̂)
V_denorm(s) = V_φ(s) · sqrt(var_deb) + mean_deb       (для GAE)
```

## 3. Формулы алгоритма

**F1. Отношение правдоподобия (importance ratio).**
```
r_i(θ) = π_θ(a_i | o_i) / π_θ_old(a_i | o_i) = exp( log π_θ(a_i|o_i) − log π_θ_old(a_i|o_i) )
```

**F2. Клиппированная суррогатная цель политики (PPO-Clip).**
```
L_i^CLIP(θ) = 𝔼_t [ min( r_i(θ) Â_i, clip(r_i(θ), 1−ε, 1+ε) Â_i ) ]
L(θ) = (1/(B·N)) Σ_i Σ_k min( r_{θ,i}^{(k)} A_i^{(k)}, clip(r_{θ,i}^{(k)}, 1−ε, 1+ε) A_i^{(k)} )
       + σ · (1/(B·N)) Σ_i Σ_k S[π_θ(o_i^{(k)})]
```
где S[π_θ(o)] = H(π_θ(·|o)) — энтропия политики.

**F3. Диагональная гауссова политика актора.**
```
μ_θ(o) = MLP_θ(o);  σ = exp(log σ),  log σ — обучаемый вектор, ограничен [-20, 2], не зависит от состояния
π_θ(a|o) = N(a; μ_θ(o), diag(σ²))
log π_θ(a|o) = Σ_j log N(a_j; μ_j(o), σ_j²)
H(π_θ(·|o)) = Σ_j ½ log(2πe σ_j²)
```
Действие исполняется без tanh-сжатия; ограничение границами среды выполняет адаптер среды.

**F4. Функция потерь критика с клиппированными значениями (value-clipping).**
```
V_φ_clip(s_t) = V_φ_old(s_t) + clip( V_φ(s_t) − V_φ_old(s_t), −ε, +ε )
L_V(φ) = 𝔼_t [ max( (V_φ(s_t) − R̂_t)², (V_φ_clip(s_t) − R̂_t)² ) ]
```
При включённой нормировке R̂ заменяется на target_norm (V5).

**F5. Итоговые функции потерь обновления.**
```
L_actor = 𝔼[ −min(r_i Â_i, clip(r_i,1−ε,1+ε) Â_i) ] − σ · 𝔼[ H(π_θ(·|o)) ]
L_critic = c_v · L_V(φ)        (c_v = 1 в официальном коде MAPPO)
```

**F6. Обновления параметров (Adam, ограничение нормы градиента).**
```
θ ← θ − η_a ∇_θ L_actor,  ‖∇_θ L_actor‖ ≤ max_grad_norm
φ ← φ − η_c ∇_φ L_critic, ‖∇_φ L_critic‖ ≤ max_grad_norm
```

**F7. Сбор rollout и число эпох обновления.**
```
Для каждого rollout длины T:  π_θ_old ← π_θ;
повторять 10–15 эпох: перемешать (T·N) строк батча и обновить θ, φ (F5–F6), обычно на одном мини-батче
```

## 4. Соответствие формул и кода (таблица)

| Формула | Где в коде (файл `auv_marl/mappo.py`) |
|---|---|
| V1. V_φ(s) — централизованная ценность состояния | `Critic` (строки 174–185: `forward` → `return self.body(state)` — строка 185); `MAPPOAgent.init_critic` (строка 292); сборка состояния `MAPPOAgent.global_state` (строки 298–300); оценка в rollout `MAPPOAgent.collect` (строки 303–308) |
| V2. Q_φ(s, A) (заменяется TD-ошибкой) | отдельной сети нет; Q-оценка входит в δ_t в `RolloutBuffer.compute_gae` (строка 239) |
| V3. δ_t, Â_t (GAE), R̂_t = Â_t + V(s_t) | `RolloutBuffer.compute_gae` (строки 226–244): `delta = float(self.rewards[t, i, 0]) + gamma * v_next * mask_next - v_cur` — 239; `gae = delta + gamma * gae_lambda * mask_next * gae` — 240; `self.advantages[t, i, 0] = gae` — 241; `self.returns[t, i, 0] = gae + v_cur` — 242 |
| V4. Нормировка преимуществ | `RolloutBuffer.normalize_advantages` (строки 246–251): `self.advantages[: self.step] = ((self.advantages[: self.step] - mean) / (std + 1e-5))` — 251 |
| V5. ValueNorm (нормировка цели ценности) | `ValueNorm` (строки 63–105): `running_mean_var` — 81–87 (`debiased_var = (...).clamp(min=1e-2)` — 85); `update` — 89–96 (`self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))` — 95); `normalize` — 99–102; `denormalize` — 104–106; подпитка в `compute_gae` (244) и `update` (330); денормализация для GAE — 236–237 |
| F1. r_i(θ) = exp(log π_θ − log π_old) | `MAPPOAgent.update`: `ratio = torch.exp(logp - old_logp)` — строка 319; старые log π пишутся в `RolloutBuffer.insert` (строка 220) |
| F2. L_clip(θ) + энтропийный бонус σH | `MAPPOAgent.update`: `surr1 = ratio * adv` — 320, `surr2 = torch.clamp(ratio, 1.0 - clip_param, 1.0 + clip_param) * adv` — 321, `policy_loss = -torch.min(surr1, surr2).mean()` — 322, `actor_loss = policy_loss - entropy_coef * entropy.mean()` — 323 |
| F3. Гауссова политика актора (μ(o), обучаемый log σ, log π, H) | `Actor.distribution` (строки 152–157): `mu = self.body(obs)` — 154, `log_std = self.log_std.clamp(-20.0, 2.0)` — 155, `std = log_std.exp().expand_as(mu)` — 156, `return Normal(mu, std)` — 157; `self.log_std = nn.Parameter(torch.zeros(act_dim))` — 148; `Actor.act` (159–164): выборка/режим — 162, `log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)` — 163; `Actor.evaluate` (166–171): `log_prob` — 169, `entropy = dist.entropy().sum(dim=-1)` — 170 |
| F4. Клиппированная value-loss | `MAPPOAgent.update` (строки 328–342): `values = self.critic(state)` — 328; `clipped = old_values + (values - old_values).clamp(-clip_param, clip_param)` — 333 и 337; `err_orig`/`err_clip` — 332–334 и 336–338; `loss_orig`/`loss_clip` — 339–340; `value_loss = torch.max(loss_orig, loss_clip)` — 341; `critic_loss = value_loss_coef * value_loss` — 342 |
| F5. Итоговые функции потерь | `MAPPOAgent.update`: `actor_loss` — строка 323, `critic_loss` — строка 342 |
| F6. Обновление θ и φ (Adam + clip_grad_norm) | актор: `opt_actor.zero_grad()`/`actor_loss.backward()` — 324–325, `nn.utils.clip_grad_norm_(self.actor.parameters(), max_grad_norm)` — 326, `opt_actor.step()` — 327; критик: `opt_critic.zero_grad()`/`critic_loss.backward()` — 343–344, `clip_grad_norm_` — 345, `opt_critic.step()` — 346 |
| F7. Rollout и эпохи обновления | `train_mappo` (строки 356–409): сбор rollout — 371–385, `buffer.compute_gae(...)` — 386, `buffer.normalize_advantages()` — 388, `for _ in range(cfg.ppo_epochs)` — 389, перемешивание и мини-батчи — 390–391, `stats = actor.update(mini)` — 395 |
| Инициализация сетей (ортогональная; gain выхода актора 0.01, критика 1.0; LayerNorm входа) | `_build_mlp` (строки 114–136): `nn.init.orthogonal_(linear.weight, gain=gain_hidden)` — 126, `nn.init.orthogonal_(out_layer.weight, gain=out_gain)` — 133; `Actor.__init__` передаёт `out_gain=cfg.actor_gain` — 147; `Critic.__init__` передаёт `out_gain=1.0` — 181; LayerNorm на входе — 119–120 |

## 5. Гиперпараметры по умолчанию (статья MAPPO + официальный код `onpolicy/config.py`)

| Параметр | Значение | Константа/флаг |
|---|---|---|
| γ (дисконт) | 0.99 | `MAPPOConfig.gamma`, `--gamma` |
| λ (GAE) | 0.95 | `MAPPOConfig.gae_lambda`, `--gae-lambda` |
| η_a (актор, Adam) | 5·10⁻⁴, eps=1e-5 | `MAPPOConfig.lr`, `--lr` |
| η_c (критик, Adam) | 5·10⁻⁴, eps=1e-5 | `MAPPOConfig.critic_lr`, `--critic-lr` |
| ε (клиппирование политики и ценности) | 0.2 (статья: держать < 0.2) | `MAPPOConfig.clip_param`, `--clip-param` |
| Эпохи обновления | 10–15 (статья: 10 сложные, 15 простые) | `MAPPOConfig.ppo_epochs`, `--ppo-epochs` |
| Мини-батчи | 1 (не разбивать) | `MAPPOConfig.num_mini_batches`, `--num-mini-batches` |
| σ (энтропийный коэффициент) | 0.01 | `MAPPOConfig.entropy_coef`, `--entropy-coef` |
| c_v (коэффициент value-loss) | 1.0 (в статье для отдельных задач 0.5) | `MAPPOConfig.value_loss_coef`, `--value-loss-coef` |
| Ограничение нормы градиента | 10.0 | `MAPPOConfig.max_grad_norm`, `--max-grad-norm` |
| Скрытые слои | 64 (в официальном коде 64×2) | `MAPPOConfig.hidden`, `--hidden` |
| Gain выходного слоя актора | 0.01 | `MAPPOConfig.actor_gain` |
| Ортогональная инициализация | вкл. | `MAPPOConfig.use_orthogonal` |
| Нормировка цели ценности (ValueNorm) | вкл. | `MAPPOConfig.use_value_norm` |
| LayerNorm на входе (feature norm) | вкл. | `MAPPOConfig.use_feature_norm` |
| Клиппированная value-loss | вкл. | `MAPPOConfig.use_clipped_value_loss` |
| Длина rollout | горизонт эпизода среды (`--steps-per-update`) | `train_mappo(..., steps_per_update)` |

## 6. Замечания о реализации для AUV

- Среда: Webots или MATLAB (`WebotsEnv`, `MatlabEnv` в `auv_marl/core.py`); дымовой тест — `MockAUVEnv`.
- Глобальное состояние: s_t = concat(o_1^t, …, o_N^t) (`MAPPOAgent.global_state`), как в MAPPO для MPE (централизованный критик на конкатенации наблюдений).
- Наблюдения и действия одного агента: o_i ∈ ℝ^{obs_dim}, a_i ∈ ℝ^{action_dim}; актор общий для однородных AUV (parameter sharing), логика CTDE: критик по глобальному состоянию используется только при обучении.
- Адаптер среды масштабирует/ограничивает действия в границах [low, high] (`WebotsEnv.step`, `MatlabEnv.step`); политика MAPPO — гауссова без tanh-сжатия.
- Размерность глобального состояния (N·obs_dim) задаётся критику в `MAPPOAgent.init_critic`; в Webots/MATLAB глобальное состояние можно расширить до наблюдаемого вектора состояния среды.

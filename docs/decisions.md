# liebe 约定与决策记录

本文件是所有数学约定的单一真值源。改动任何一条之前先改这里，再改代码和 `proofs/`。

## 工具链
- Rust nightly + edition 2024，尽量使用最新语言特性。nightly 在 `rust-toolchain.toml` 里固定到具体日期（目前是 `nightly-2026-12-30`），这样 CI 缓存才能命中，构建也可复现；升级时有意识地改日期，并跑一遍全套检查。不稳定 feature 必须用 cargo feature 单独门控，并在下面的表里登记。
- 性能：热路径无分支、`#[inline]`、固定大小数组；M1 写标量代码，SIMD 用 nightly `core::simd`（feature `simd`）。

| 不稳定 feature | 用途 | 门控 |
| :--- | :--- | :--- |
| `portable_simd` | Motor 乘法、三明治积、批处理内核 | cargo feature `simd` |

## 批处理（`liebe_core::batch`，feature `alloc`）
- 结构数组（SoA）存储：每个坐标一列。内核只写一次，对 `Lanes` 泛型：整块走一个寄存器宽的 `Simd`（有 AVX 时 256 位，否则 128 位），尾部走标量本身。关闭 `simd` 时 API 和结果都不变。
- 循环按 `as_chunks` 切块，并在循环前断言各列等长，消除全部边界检查。这样即使不开 `simd`，LLVM 也会自动向量化大多数内核。
- AVX-512 也只用 256 位：在 Zen 5 上实测 512 位并不更快；在 Intel 服务器核心上 512 位运算会降频，LLVM 在那里默认也优先用 256 位。
- 内核用 `EXPLICIT_LANES` 选择执行方式。短的无分支内核交给 LLVM 自动向量化，它会自选宽度并展开，结果更快；带逐 lane 选择和超越函数调用的内核（`log`），或列数超出 LLVM 运行时别名检查预算的内核（`transform_each`，11 列），走显式 `Simd`。数据见 `docs/benchmarks-batch.md`。
- 逐元素内核（`rotate_each`、`*`、`exp`、`log`、`transform_each`）与标量类型**逐位一致**：求值顺序照抄 `linalg`/`series`；`mul_add` 只在标量路径也融合时才融合；超越函数逐 lane 调用 `Scalar`。测试用 `==` 断言，包括 `target-cpu=native`。
- 单个旋转或 Motor 作用于整批时先转成矩阵，误差相对输入量级在几个 ulp 内。
- 外部交错数据只经 `from_aos`/`to_aos` 进出，按普通 `&[S]` 读取，不要求对齐。
- `batch` 里的系数函数是 `series` 的逐 lane 副本，二者由逐位一致测试绑定；以后 `series` 若改成对 `Lanes` 泛型，可以合并成一份。

## 存储与基底
| 类型 | 存储 | 说明 |
| :--- | :--- | :--- |
| `Plane` | `[e0, e1, e2, e3]` | `ax+by+cz+d=0 ↔ d e0 + a e1 + b e2 + c e3` |
| `Line` | `d=[e23,e31,e12]`, `m=[e01,e02,e03]` | 简单二向量，`d·m=0` |
| `Point` | `[e032, e013, e021, e123]` = `(x,y,z,w)` | `w=0` 为理想点 |
| `Motor` | `p1=[s,e23,e31,e12]`, `p2=[e0123,e01,e02,e03]` | 四元数 `(w,x,y,z)=(s,-e23,-e31,-e12)` |
| `So3` | 四元数 `[w,x,y,z]`（Hamilton，主动） | `R(q)v = q v q*` |
| `Se3` | 归一化 `Motor` | |
| `Sim3` | `(So3, t: [S;3], s: S)`，`s>0` | 作用 `p ↦ sRp + t` |
| Python `sim3` | `[..., 8] = [w, x, y, z, tx, ty, tz, s]` | NumPy/PyTorch 批量布局 |
| 矩阵 | 行主序 `[[S; C]; R]`，`m[row][col]` | |
| `Rot6D` | `[a1; a2]`，`R` 的前两列 | Gram–Schmidt |
| `Rot9D` | 行主序 3×3 | SVD 投影到 SO(3) |

## 李群
- 切向量顺序：平移、旋转、对数尺度。`so3: ω`，`se3: [v; ω]`，`sim3: [v; ω; σ]`。
- 右扰动：`x ⊞ δ = x·exp(δ)`，`x ⊟ y = log(y⁻¹x)`。
- 伴随：`g·exp(ξ)·g⁻¹ = exp(Ad_g ξ)`。SE(3)：`Ad = [[R, [t]×R], [0, R]]`。
- `J_r(ξ) = J_l(−ξ)`，`exp(ξ+δ) ≈ exp(ξ)·exp(J_r(ξ)δ)`。
- `se3 ↔ PGA`：`ξ=[v;ω] ↔ B = −½(v·e0i + ω·e_jk)`，`M = exp(B)`。
- `log` 主值：旋转角 `θ ∈ [0, π]`，`θ = 2·atan2(‖u‖, w)`。仅当严格 `w < 0` 时取 `−q`；`w == 0` 时按 `(x, y, z)` 字典序取第一个非零分量为正。
- `J_l⁻¹` 定义域 `θ < 2π − ε`，禁止对 `ω` 模 2π 折叠。

## 数值阈值（`Scalar`）
| 常量 | f64 | f32 | 用途 |
| :--- | :--- | :--- | :--- |
| `SMALL_EPS_LOW` | 1e-4 | 1e-2 | 无抵消的系数（`sin θ/θ`），级数只为避开 `0/0` |
| `SMALL_EPS_HIGH` | 1e-1 | 5e-1 | 有抵消的系数（`(θ − sin θ)/θ³`、`γ(θ)`、Barfoot `Q`），级数展开到 `O(θ⁶)` |
| `STUDY_TOL` | 1e-11 | 1e-5 | Motor Study 残差 |

`Sim3` 的 `W(σ, θ)` 系数是二元函数，不用上面的单变量阈值：在单位圆 `|σ + iθ| < 1` 内用 `φ(z) = (eᶻ − 1)/z` 的幂级数（f64 取 20 项，f32 取 12 项），圆外用闭式。若在 `SMALL_EPS_*` 处切换，`C` 在原点附近会有约 `ε/|z|²` 的相对误差。

`Sim3` 的左雅可比 `J_l(ζ) = Σ ad_ζⁿ/(n + 1)! = [[W, Q, c], [0, J, 0], [0, 0, 1]]` 不写系数函数，而用缩放平方：先把 `ζ` 减半，直到 `|σ + iθ| ≤ ½`，用 Horner 求 `φ(ad)` 的 Taylor 级数（f64 取 14 项，f32 取 8 项），再用精确恒等式 `J_l(2ζ) = ½ (I + Ad(exp ζ)) J_l(ζ)` 倍增回去，同时把 `exp(ζ/2ᵏ)` 逐次平方。原因是 `Q` 和 `c` 的闭式是 `exp` 在节点 `0, σ, σ ± iθ` 上的差商：在单位圆外，`θ → 0`（`σ ± iθ` 重合）和 `σ → 0`（`0` 与 `σ` 重合）两个方向都会抵消，单位圆级数加闭式的做法覆盖不了 `|σ| < 1、θ ≥ 1` 这一块。倍增没有这种抵消，也不引入新的分支。`J_l⁻¹ = [[W⁻¹, −W⁻¹ Q J⁻¹, −W⁻¹ c], [0, J⁻¹, 0], [0, 0, 1]]`，`W⁻¹` 用 Cramer 法则，`J⁻¹` 用 SO(3) 闭式。

`SE(3)` 左雅可比里 Barfoot `Q(v, ω)` 的 `c₃`、`c₄`（`θ⁴`、`θ⁵` 分母）同理：闭式的相对误差约 `ε/θ⁴`，在 `θ = 0.1` 处只剩约 10 位有效数字。所以在 `θ < 1` 内用阶乘幂级数 `c₃ = Σ (−θ²)ⁿ/(2n+4)!`、`c₄ = Σ (n+1)(−θ²)ⁿ/(2n+5)!`（取 8 项，`θ = 1` 处已到机器精度），圆外用闭式（误差不超过约 `80ε`）。

所有对 `θ` 的分支都集中在 `liebe_core::series`，调用处不写 `if theta < eps`。

`1 − cos θ` 一律写成 `½ sinc²(θ/2)`（等价于 `2 sin²(θ/2)/θ²`），不会抵消。

审计报告建议 `θ²/θ³` 级用 `1e-4`，这对 `θ − sin θ` 不够：闭式的相对误差约为 `6ε/θ²`，在 `θ = 1e-4` 时只剩 7 位有效数字。按截断误差与舍入误差平衡，f64 取 `0.1`（误差约 1e-13），f32 取 `0.5`。

## 反射
奇 versor `R`：`X' = R X̂ R⁻¹ = (−1)^k R X R⁻¹`（`X̂` 为 grade involution）。平面、点取负号，直线取正号。

## Lean 已证明的结论（`proofs/`）
以下几条与设计文档原稿不同，或是原稿没写到的，代码以这里为准：
- 反射后的点权重为 `−w`，反射之后不能假设 `w > 0`。
- 反射保持 meet，但 join 会变号：`f(P ∨ Q) = −(f P ∨ f Q)`。这一条目前只有数值验证，尚未证明。
- `M M̃ = n₁² + 2β e0123`，伪标量系数是 `2β`，不是 `β`。两条约束和闭式归一化本身是对的。
- `R[t]× Rᵀ = [Rt]×` 需要 `det R = +1`，只有 `RᵀR = I` 不够。一般形式是 `[cof(R) t]×`。
- Sim(3) 伴随（作用在 `[v; ω; σ]` 上）：`Ad = [[sR, [t]×R, −t], [0, R, 0], [0, 0, 1]]`。
- 平移提取：`t = −2⟨M R̃⟩_{e0i}`，其中 `R` 是 Motor 的转子部分。

## Lean oracle（`proofs/fixtures`）
Lean oracle 生成的 fixtures 是权威结果，Rust 必须逐条回放通过：`lake exe oracle` 在有理数上直接求值已证明的定义，`crates/liebe-core/tests/oracle.rs` 等测试读入逐条对拍，CI 会检查 fixtures 没有过期。改公式、重构或上 SIMD 时，Lean 和 Rust 两边都要过。容差以"最大精确分量的 ulp"为单位，小二进制有理数输入上的多项式公式要求 0 ulp，即逐位一致。

## M1 范围（审计 §6.1 裁剪后）
- 交付：PGA（Plane/Line/Point/Motor、meet/join、三明治积、反射、Study 归一化）；`So3`/`Se3` 全套（含 `J_l`、`J_r` 及其逆）；`Sim3` 群运算、exp/log、`Ad`、⊞/⊟；`Rot6D`/`Rot9D` 及 VJP；`frames` 模块（静态 frame，`alloc` 下有 `FrameTree`）；Lean 4 Tier 1；proptest 数值矩阵；criterion 基准。
- 推迟：非均匀样条、jerk 正则、Triggs、QR 回退、Schur 补、Shonan/SE-Sync（Post-1.0 独立 crate）。

## Crate 划分

crate 不多也不少，每条边界都要有真实的理由：运行环境变了（无分配器 / `alloc` / `std`），或者引入了重依赖。其余一律是模块。

| Crate | 边界 | 内容 |
| :--- | :--- | :--- |
| `liebe-core` | `no_std`、无分配器、零依赖 | 代数、李群、`series`、`rot`、`frames`、`batch` |
| `liebe` | `no_std` + `alloc` | 根部重导出 `liebe-core`，加 `spline`、`kinematics` |
| `liebe-solve` | `std`，可选 `faer` | LM、稀疏求解、`fit`、`ik` |
| `bindings/liebe-py` | PyO3 | Python 绑定 |

新方向默认放进已有 crate 的模块；只有出现上表之外的新边界，才新开 crate。

## 代码审美

一句话：**代码要读起来像它实现的那条公式，而不是像在给编译器打补丁。**

### 1. 代码即公式
- 变量名跟随文档符号：`theta`、`omega`、`xi`、`sigma`、`rho`，而不是 `a1`、`tmp`、`val`。
- 一个函数对应一条公式。doc comment 写出公式本身与出处（`§3.4`），读者不必跳出文件就能核对。
- 用解构代替下标：`let [w, x, y, z] = q;` 优于 `q[0] * q[1]`。

### 2. 让类型承担不变量
- 不变量写进类型，不写进注释：`Se3` 一定满足 Study 条件，`Line` 一定 `d·m = 0`，`Sim3` 一定 `s > 0`。
- 构造即校验，内部只信任已构造的值；不可信输入只从 `try_from_*` 进入。
- 模块之间不传裸 `[f64; 8]`。

### 3. 一个概念，一个名字
- 群乘法就是 `*`；作用就是 `g * x`；逆就是 `.inverse()`。不同时提供 `compose`、`mul`、`then` 三个同义词，除非它们读起来真的不同（`t_ab.then(t_bc)` 表达阅读顺序，这是有意的例外）。
- 运算符只在含义无歧义时重载：`*` 几何积与群乘法，`^` 外积（meet），`&` 回归积（join），`!` 对偶，`-` 取反。反转用 `.reverse()`。

### 4. 分支只出现在数学需要的地方
- 级数切换集中在少数命名良好的标量函数里（如 `sinc`、`one_minus_cos_over_sq`），调用处读起来是一条连续的公式，看不到 `if theta < eps`。
- 热路径无分支、无分配、无 panic。

### 5. 克制
- 宏只用来消除真正机械的重复（`f32`/`f64`），不用宏藏逻辑。
- 不写防御式噪音：不 `clone` 满天飞、不无理由 `unwrap`、不随手 `as`。
- 注释说"为什么"，不复述"做了什么"。长推导放 `docs/` 和 `proofs/`，不放进代码。
- 能删的就删：没有调用方的参数、只用一次的抽象、"以后可能用到"的配置。

### 6. 快和美不冲突
- 零成本抽象：`#[inline]`、定长数组、`#[repr(transparent)]` newtype，编译后与手写展开一致。
- 需要 SIMD 的写在独立 kernel 里，对外 API 不变；先写对、写美，基准证明是热点后再优化。

### 7. 测试也要好看
- proptest 策略命名成名词（`any_rotation()`、`near_pi_rotation()`），断言用 `assert_close!` 这类表达意图的宏。
- 一个测试只证明一条性质，测试名就是那条性质：`exp_log_roundtrip_near_pi`。

### 反例与正例

```rust
// 丑：下标、魔数、分支散落、读不出公式
let t = (w[0]*w[0]+w[1]*w[1]+w[2]*w[2]).sqrt();
let a = if t < 1e-6 { 1.0 - t*t/6.0 } else { t.sin()/t };

// 美：一眼看出是 Rodrigues 公式 R = I + (sin θ/θ)[ω]× + ((1−cos θ)/θ²)[ω]×²
let theta = omega.norm();
let k = omega.skew();
let r = Mat3::identity() + sinc(theta) * k + one_minus_cos_over_sq(theta) * (k * k);
```

## 提交规范

采用 [Conventional Commits 1.0](https://www.conventionalcommits.org/)：

```
type(scope): summary

body

footer
```

- **type**：`feat`、`fix`、`perf`、`refactor`、`test`、`docs`、`build`、`ci`、`chore`。
- **scope**：受影响的 crate 或模块，如 `core`、`so3`、`pga`、`frames`、`spline`、`optim`、`py`、`proofs`。
- **summary**：祈使句、英文小写开头、不加句号、不超过 72 个字符。
- **body**：必须写。空一行后说明做了什么、为什么这样做，以及关键的设计取舍、数值结论和测试覆盖。每行不超过 72 个字符，可以用列表。
- **footer**：破坏性改动写 `BREAKING CHANGE: ...`；最后一行固定是 `Co-Authored-By`。
- **合并提交**：标题写 `merge(scope): summary`，body 列出这次合进来的内容，例如新的公开 API、测试数量、推迟的事项。

示例：

```
feat(spline): add cumulative cubic B-splines on Lie groups

Evaluate pose, body velocity and acceleration of a uniform cumulative
cubic B-spline over any `G: LieGroup<DOF>`, following design §5.2.

- Cache Ω_k = log(T_k⁻¹ T_{k+1}) at construction, so evaluation costs
  three `exp` calls and no `log` or allocation.
- `linearize(t)` returns the four control-point Jacobians under right
  perturbation; checked against central differences.
- Out-of-range `t` panics in debug builds and clamps in release builds.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
```

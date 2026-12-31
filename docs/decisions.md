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
- `series` 和四元数公式在标量与 `batch` 路径上共享 `Lanes` 实现。标量路径只计算选中的分支，SIMD 路径逐 lane 选择，测试要求逐位相等。无 `std` 时两条路径都用普通乘加。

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

CGA `R(4,1)`（`liebe_core::cga`，feature `cga`）用零基 `{e1, e2, e3, e0, ei}`：`ei = e∞`，`e0 · ei = −1`，`e0² = ei² = 0`，`I = e1 e2 e3 e0 ei`，`I² = −1`。每个存储分量是其生成元词的外积（`e0i = e0 ∧ ei = e0 ei + 1`）。所有对象都以 IPNS 形式存储：`^` 求交，`&` 经 OPNS 外积求"过这些点"。

| CGA 类型 | 存储 | 说明 |
| :--- | :--- | :--- |
| 1 阶（`cga::Point`、`Sphere`、`Plane`） | `[e1, e2, e3, e0, ei]` | 点 `w(x + ½‖x‖² ei + e0)`；球 `c + ½(‖c‖² − r²) ei + e0`；平面 `n − d ei`（`n·x + d = 0`，`e0 = 0`） |
| 2 阶（`Circle`、`Line`） | `[e23, e31, e12, e1i, e2i, e3i, e01, e02, e03, e0i]` | 直线只有前 6 个分量，正是 PGA 的 Plücker `(d, m)` |
| 3 阶（`PointPair`） | `[e123, e23i, e31i, e12i, e023, e031, e012, e10i, e20i, e30i]` | |
| 4 阶（`DualSphere`） | `[e0123, e123i, e230i, e310i, e120i]` | 球/平面的 OPNS 形式 |
| 偶（`Versor`、`cga::Motor`、`Similarity`） | `[s; 2 阶; 4 阶]` | 刚体部分与 PGA motor 逐分量相同：`e123i ↔ e0123`，`[e1i, e2i, e3i] ↔ [e01, e02, e03]` |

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

### 非 series 阈值

下面这些阈值判断的是几何退化或数值精度，不是 `θ` 的级数切换，所以不放进 `series`。每条都在代码旁注明理由：

| 位置 | 阈值 | 理由 |
| :--- | :--- | :--- |
| `Rot6D`（`rot/mod.rs`） | `a₁ = 0` 精确判断；`‖u₂‖ ≤ ε‖a₂‖` | 先除以 `‖v‖₁` 再求模，任何尺度下都精确；`a₂ ∥ a₁` 用相对判断，所以整个映射与输入尺度无关。退化分支的梯度为零 |
| `Svd3`（`rot/svd.rs`） | `σᵢ ≤ ε σ₁` 视为零奇异值；Jacobi 旋转在 `|⟨a_p, a_q⟩| ≤ ε‖a_p‖‖a_q‖` 时停止 | 单边 Jacobi 的精度本身就是 `ε σ₁`；零奇异方向补成右手系 |
| IK-Geo 子问题（`kinematics/analytic`） | `√ε`；长度对 `1 + ‖p‖` 比较，角度直接比较 | 输入来自正运动学，自带 `O(ε)` 舍入，`√ε` 留出足够余量；长度阈值在原点附近是绝对的，远处是相对的 |
| 轴的平行与相交（`kinematics/analytic/arm.rs`） | 平行：`sin θ ≤ √ε`；相交点可信：`sin θ > ε^{1/4}` | 相交点误差约 `ε/sin²θ`，`sin θ = ε^{1/4}` 时正好是 `√ε`。夹角落在两者之间的轴既不算平行也不算可靠相交，解析求解器会拒绝这种接近退化的臂型 |
| 配准与弦均值（`align`） | `σ₂ ≤ √ε σ₁` 视为退化 | 秩低于 2 时，绕主方向的旋转误差约为 `ε σ₁/σ₂`；超过 `√ε` 就直接报 `Degenerate`，不去猜 |
| 群均值（`align::mean`） | 默认 `64ε`，相对 `1 + max ‖xᵢ ⊟ x‖`；`‖δ‖ ≤ √ε` 之后不再下降就视为舍入下限 | 不动点迭代是线性收敛，平移分量随数据的尺度变化，所以容差也按数据尺度取 |
| DLS IK 默认容差（`kinematics/ik.rs`） | `max(1e-9, 16ε)`；平移相对 `max(1, ‖t*‖)`，步长相对 `max(1, ‖q‖)` | f64 保持 `1e-9`，f32 至少几个 ulp，任何长度单位下都能达到 |
| 线段最近点（`kinematics/proximity.rs`） | 退化为点：`‖d‖² ≤ ε·L²`；平行：`sin²∠ ≤ ε`；核心相交：`‖c_b − c_a‖ ≤ ε·L`，`L = max(1, 各端点模长)` | 相对于整体尺度判断，任何长度单位下都一样；平行时最近点对不唯一，取 `s = 0`；核心相交时法向不唯一，取一个固定的垂直方向，保证结果确定 |

`Se3::try_from_motor` 要求两个 Study 残差的绝对值都不超过 `STUDY_TOL`，并要求平移分量有限。它保留输入的符号与表示。

## 反射
奇 versor `R`：`X' = R X̂ R⁻¹ = (−1)^k R X R⁻¹`（`X̂` 为 grade involution）。平面、点取负号，直线取正号。

## Lean 已证明的结论（`proofs/`）
以下几条与设计文档原稿不同，或是原稿没写到的，代码以这里为准：
- 反射后的点权重为 `−w`，反射之后不能假设 `w > 0`。
- 反射保持 meet，但 join 会变号：`f(P ∨ Q) = −(f P ∨ f Q)`（`reflect_join_points`）。任意平面上的点反射都已证明（`reflect_point_general`）。
- `M M̃ = n₁² + 2β e0123`，伪标量系数是 `2β`，不是 `β`。两条约束和闭式归一化本身是对的。
- `R[t]× Rᵀ = [Rt]×` 需要 `det R = +1`，只有 `RᵀR = I` 不够。一般形式是 `[cof(R) t]×`。
- Sim(3) 伴随（作用在 `[v; ω; σ]` 上）：`Ad = [[sR, [t]×R, −t], [0, R, 0], [0, 0, 1]]`。
- 平移提取：`t = −2⟨M R̃⟩_{e0i}`，其中 `R` 是 Motor 的转子部分。

## Lean oracle（`proofs/fixtures`）
Lean oracle 生成的 fixtures 是权威结果，Rust 必须逐条回放通过：`lake exe oracle` 在有理数上直接求值已证明的定义，`crates/liebe-core/tests/oracle.rs` 等测试读入逐条对拍，CI 会检查 fixtures 没有过期。改公式、重构或上 SIMD 时，Lean 和 Rust 两边都要过。容差以"最大精确分量的 ulp"为单位，小二进制有理数输入上的多项式公式要求 0 ulp，即逐位一致。超越函数系数（`series_full`、`sim3_w`、`motor_exp`）对拍的是真值，容差由 fixture 给出的 `series.rs` 截断误差和条件数 `κ` 决定（`8κ + 4` ulp）。三个群的 `J_l`/`J_l⁻¹`/`J_r`/`J_r⁻¹` 对拍 `Σ ad_ζⁿ/(n + 1)!`，容差为 `8 + 8κ` ulp。半圈 `w = 0` 的 log 方向和接近 π 的 exp/log 也在对拍之列。所有类别在 f32 下也会回放（`tests/oracle_f32.rs`）。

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

## 发版

- 版本号遵循 SemVer，1.0 之前 minor 升级可以包含破坏性改动。所有 crate 共用 `[workspace.package] version`；Python 包的版本由 maturin 从 Cargo 版本读取（`pyproject.toml` 里是 `dynamic = ["version"]`），不需要单独改。
- 每次合并都在 `CHANGELOG.md` 的 `[Unreleased]` 下按 Added / Changed / Fixed 记一条，写给库的使用者看。
- 发版时：
  1. 把 `[Unreleased]` 的内容移到新的 `## [X.Y.Z] - YYYY-MM-DD` 小节，更新底部的 compare 链接；
  2. 改 `workspace.package.version`，提交 `chore(release): vX.Y.Z`；
  3. 打附注 tag `vX.Y.Z`，tag 信息就用 CHANGELOG 里该版本的小节，然后推送提交和 tag。

## API 决定（2026-12 全库审查）

审查报告提出的取舍，最终定为下面这些，代码以此为准：

**trait 与类型**
- `Manifold` 下沉到 `liebe-core`，`LieGroup<DOF>: Manifold`，`⊞/⊟` 只有一个来源。
- 维度保持 `const DOF` 泛型参数（关联常量需要不稳定的 `generic_const_exprs`）。
- 单位元统一为关联常量 `const IDENTITY`，`fn identity()` 去掉。
- 群的构造统一为 `new(rotation, translation[, scale])`，另有 `from_rotation`、`from_translation`。参数类型各不相同，顺序写错会编译报错。
- 不可信输入只走 `try_*` 构造（返回 `Option`），例如 `Sim3::try_new`、`So3::try_from_quaternion`、`Se3::try_from_motor`（使用 `STUDY_TOL`）、`Line::try_from_plucker`。
- PGA 类型的存储字段私有，通过 `from_array`/`to_array` 访问，存储顺序写在文档里。`Screw` 的字段同样私有。
- 所有值类型都加 `#[must_use]`；会构造出非法对象的 `Default`（`Motor`、`Point`、`Plane`）去掉。
- `PartialEq` 比较的是表示，不是几何：`q` 与 `−q` 不相等。需要几何比较时用 `angle_to` / `distance`。

**命名**
- 转矩阵统一为 `to_matrix()`，并补齐 `from_matrix`。
- 小伴随叫 `ad`，大伴随作用叫 `transport`。`Motor` 取四元数的方法叫 `quaternion()`。
- 参数 struct 的字段采用"名词_量"的顺序，例如 `translation_tolerance`。
- 求解器的根导出带前缀：`LmOptions`、`LmSummary`、`LmTermination`。
- 报告类型统一提供 `converged()` 方法，误差类型叫 `GoalResidual`，结构错误叫 `StructureError`，并实现 `Error`。
- `frames` 里不再提供 `Point`、`Vec3` 等别名，统一写 `In<F, X>`，避免和根类型撞名。

**构建方式与 id**
- 声明式的规格用按值的链式 builder（`IkProblem`、`Goal`）；图结构用 `&mut add_*`（`Problem`、fitter、`Tree`、`FrameTree`）。
- `JointId`、`FrameId` 都是不透明的 newtype，通过 `index()` 取下标。`Tree::add` 改为返回 `Result`。

**去重**
- `series` 对 `Lanes` 泛型，batch 复用同一份系数和四元数公式。
- 数值差分 Jacobian 只保留一个公开实现。
- `liebe-solve` 只依赖 `liebe`。
- Python 批处理走 `liebe_core::batch`。
- 删除 `tools/`（CI 校验的生成器是 `proofs/gen/pga.py` 与 `proofs/gen/cga.py`）。

**CGA**：CGA 类型只经 `cga::` 路径访问，根导出保留给 PGA；两种表示间只有显式 `From` 转换。`pga::Point → cga::Point` 是 `TryFrom`（理想点没有共形嵌入），平面、直线、motor 是 `From`。

**frames 与其余模块打通**
- 类型参数改为 `Transform<Dst, Src, G>`，和 `ᴰˢᵗT_Src` 的记号、`world_from_rig` 的命名读起来同一个方向：`world_from_rig: Transform<World, Rig>`。
- `Transform<Dst, Src, G>` 实现 `Manifold`，右扰动的切向量位于 `Src` 系，所以可以直接作为优化变量。spline、kinematics 和 `liebe-solve` 的公开入口接受带坐标系的类型，坐标系从输入传到输出，调用方不再需要 `.into_inner()` 拆箱。
- 区分速度旋量和力旋量：`Twist<F>` 和 `Wrench<F>` 是两个不同的类型。twist 用 `Ad` 变换，wrench 用余伴随 `Ad⁻ᵀ` 变换；`twist·wrench` 得到功率（标量）；`Jᵀ` 把末端 wrench 映射为关节力矩。两者混用会编译报错。
- 为了省去冗余的 `DOF` 参数，提供别名 `So3Spline<S>`、`Se3Spline<S>`、`Sim3Spline<S>`。`CubicSpline<G, DOF>` 本身保留。

**Python 覆盖面**：API 改造完成后，补上 spline、kinematics（含解析 IK）、`liebe-solve` 的 IK 和 fit，以及运行时的 `FrameTree`。编译期坐标系在 Python 里没有对应物，不绑定。

**Python 输入策略**：与 Rust 类型保持一致。`so3` 会归一化，`sim3` 拒绝非法尺度，`pga` 的 motor 按原样使用。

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

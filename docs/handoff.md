# liebe 交接文档

写给接手 liebe、要把剩余工作全部做完的人或模型。请**从头到尾读完再动手**。

写于 2026-12-31，对应 `main` 的 `9c4f141` 之后。文中的数字（测试数、性能）都是当时实测的；以后一律以 CI 和 `docs/benchmarks*.md` 为准。

---

## 0. 读者须知（最重要的一节）

这个仓库最看重的两件事：**数值正确**和**代码好看**。功能多一点少一点都可以商量，这两条不行。

### 0.1 绝对禁止

下面任何一条做了，这次改动就不能合并：

1. **不准为了让测试通过而放宽容差、删测试、给测试加 `#[ignore]`、或者跳过某个检查。** 测试失败说明代码有问题，或者测试本身的数学写错了。找出是哪一种，在提交信息里写清楚理由。
2. **不准加 `#[allow(...)]` 来压掉 clippy 警告。** 唯一的例外是 workspace 级别已经允许的那几条（见根目录 `Cargo.toml` 的 `[workspace.lints]`）。
3. **不准在调用处写 `if theta < 1e-6`、`if x.abs() < EPS` 这类针对角度或范数的分支。** 所有这类分支都必须放进 `liebe_core::series`（见 §4.4）。
4. **不准在模块之间传递裸数组**（`[S; 4]`、`[S; 6]`、`[S; 8]`）来表示四元数、twist 或 motor。用对应的类型：`So3`、`Vector<S, 6>`、`Motor` 等。
5. **不准用 `max`、`min`、`clamp` 或 `unwrap_or` 吞掉 NaN。** NaN 必须如实传下去。
6. **不准新增 crate。** 新功能一律做成现有三个 crate 里的模块或 feature（理由见 `decisions.md` 的"Crate 划分"）。
7. **不准引入新的依赖。** 确实需要时，先在提交信息里说明理由，做成可选依赖，并用 `=x.y.z` 锁定确切版本。
8. **不准改写已推送的历史**，包括 `git push --force` 和对已推送提交做 rebase。
9. **不准把 `git merge`、`git commit -a`、`git push` 写在同一条命令里。**（§6.1 有原因）
10. **不准提交 `*.proptest-regressions`、`__pycache__`、`.venv`、`target/`。**

### 0.2 拿不准时怎么办

- **先查 `docs/decisions.md`。** 它是唯一的真值源，存储布局、扰动方向、阈值、命名、API 决定都在里面。
- **再看邻近的代码怎么写**，照着写。仓库里已经有大量好例子（§4.6 列了几个）。
- **还是拿不准，就不要发明。** 把问题写进提交信息或 `docs/handoff.md` 末尾的"待决问题"，只做确定的那部分。
- **公式不确定时，先写测试，再写代码**：用中心差分或独立实现去验证你的公式。

### 0.3 工作节奏

- **一次只做一件事。** 一个提交只解决一个问题，提交前跑完 §3 的全部门禁。
- **每次提交前，按 §4.8 的审美自查清单逐条过一遍自己的 diff。**
- **每改一个公开 API**，同步改它的文档、CHANGELOG、Python 绑定（如果有）和示例。

---

## 1. 五分钟上手

```bash
git clone git@github.com:lucky9-cyou/liebe.git && cd liebe
source /workspace/yanglin/.toolchain-env.sh     # Rust nightly + Lean(elan)，带 USTC 镜像
cargo test --workspace --all-features           # 记录通过数，必须全绿
cargo run -p liebe --example rotations          # 另有 pga_geometry / frames / spline / similarity
```

开工前**按顺序**读：

1. [`decisions.md`](decisions.md)：全读。特别是"代码审美"、"API 决定"、"数值阈值"、"Lean 已证明的结论"、"提交规范"和"发版"几节。
2. [`guide.md`](guide.md)：坐标约定、扰动方向、PGA 基底。
3. [`roadmap.md`](roadmap.md)：已完成的、规划中的。
4. `CHANGELOG.md` 的 `[Unreleased]` 一节。
5. 本文档。

[`design.md`](design.md) 和 [`design-audit.md`](design-audit.md) 是早期设计稿，**里面的 API 草图已经过时**，只用来理解设计动机。和代码冲突时，以 `decisions.md` 与 rustdoc 为准。

### 1.1 环境

- **工具链**：每开一个新 shell，都先 `source /workspace/yanglin/.toolchain-env.sh`。
  - 如果不设这些环境变量就跑 cargo，rustup 会往 `~/.rustup` 下载一个残缺的工具链（已经发生过两次）。
  - 在不能 `source` 的地方，逐个导出：`export RUSTUP_HOME=/workspace/yanglin/.rustup CARGO_HOME=/workspace/yanglin/.cargo PATH=/workspace/yanglin/.cargo/bin:$PATH`。
- **Rust**：`rust-toolchain.toml` 固定了 `nightly-2026-12-30`。**不要擅自升级。** 需要升级时按 `decisions.md` 的说明，单独做一个提交。
- **Lean**：在 `proofs/` 目录下 `lake build`。冷启动全量构建约 10 分钟，主要耗在 CGA 结合律的证明（`Cga/Assoc.lean`）上；增量构建很快。`lake exe oracle` 重新生成 fixture，需要几十秒。
- **Python**：系统自带的 Python 3.10 缺少 `ensurepip`，要用 `/workspace/yanglin/conda/bin/python3 -m venv <dir>` 建 venv。完整步骤见 `bindings/liebe-py/README.md`。

---

## 2. 项目现状

| Crate | 环境边界 | 内容 |
| :--- | :--- | :--- |
| `liebe-core` | no_std、不需要分配器、零依赖（libm 可选） | `pga`（R(3,0,1)：Plane/Line/Point/Motor/Bivector）、`so3`/`se3`/`sim3`（exp/log、左右雅可比及其逆、Ad、ad）、`series`（全部 θ 分支）、`rot`（Rot6D/Rot9D、3×3 SVD）、`frames`（编译期坐标系；`FrameTree` 需要 `alloc`）、`batch`（SoA，`simd` 可选）、`align`（Kabsch/Umeyama、Karcher 均值）、`linalg`、`scalar`、`lie` |
| `liebe` | no_std + alloc；根部重新导出 `liebe_core::*` | `spline`（累积三次李群 B 样条、`SplitSe3Spline`）、`kinematics`（PoE 链和树、DLS IK、`analytic` 解析 IK：SP1–SP6、UR 系、球形腕）、`dynamics`（LGVI/RK-MK4/CG3 刚体积分器；`multibody`：RNEA/CRBA/ABA/质心动量） |
| `liebe-solve` | std；`faer`、`parry` 可选 | `manifold`、`problem`、`lm`（LM、鲁棒核）、`sparse`/`faer_cholesky`、`fit`（SplineFitter、IMU）、`ik`（优化 IK、限位、解析初值、避障 `Goal::separation`、`General6R` 通用 6R 全部逆解）、`homotopy`（同伦延拓）、`global`（chordal、Shonan 加证书）、`parry`（外部碰撞库适配器） |
| `bindings/liebe-py` | PyO3 abi3 | `liebe.so3`/`se3`/`sim3`/`rot`/`pga`，以及 `liebe.torch` 的 autograd |
| `proofs/` | Lean 4，无 Mathlib、无项目公理 | Tier 1 代数、Tier 2 导数、`lake exe oracle` 生成有理数 fixture，由 Rust 逐条对拍（f64 和 f32 都有） |

所有开发分支都已合并进 `main`，包括 CGA（`liebe_core::cga`，受 `cga` feature 控制，默认开启）。

---

## 3. 质量门禁

每次提交前，下面的**全部**都必须通过。CI 有 4 个 job：rust、features、python、proofs，本地可以逐项复现：

```bash
source /workspace/yanglin/.toolchain-env.sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-features
cargo test -p liebe-solve                                               # 不开 faer
cargo test -p liebe-solve --no-default-features                         # 串行多起点与同伦路径
cargo build -p liebe-core --no-default-features --features libm
cargo build -p liebe      --no-default-features --features libm
cargo bench --workspace --no-run
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps
for e in rotations pga_geometry frames spline similarity differential_ik seven_srs inekf; do
    cargo run -q -p liebe --example "$e" >/dev/null || exit 1
done
(cd proofs && lake build && lake env lean CheckAxioms.lean && lake exe oracle)
git diff --exit-code -- proofs/fixtures
test -z "$(git status --porcelain -- proofs/fixtures)"
# 与 CI 同步检查每个精度、每个接口的对拍覆盖和容差前提
replay=$(mktemp)
LIEBE_ORACLE_COVERAGE=1 cargo test --workspace --all-features -- --show-output > "$replay"
python3 -B proofs/check_replay.py < "$replay"
python3 -B -m unittest discover -s proofs < "$replay"
# Python（venv 路径换成你自己的）：
VIRTUAL_ENV=$V $V/bin/maturin build --release -m bindings/liebe-py/Cargo.toml -o /tmp/dist
$V/bin/pip install --force-reinstall --no-deps /tmp/dist/*.whl
LIEBE_REQUIRE_TORCH=1 $V/bin/python -m pytest -q bindings/liebe-py/tests
```

**测试数只能涨，不能掉。** 每次改动前后都记一下：

```bash
cargo test --workspace --all-features 2>&1 | grep "test result" | awk '{s+=$4; f+=$6} END {print s" passed, "f" failed"}'
```

数量变少了，一定要查清原因。之前有 9 个测试被一个过时的 `#![cfg(feature = "optim")]` 悄悄跳过，没有任何报错。

如果 clippy 报 `missing_const_for_fn`，执行 `cargo clippy --fix --allow-dirty --allow-staged --workspace --all-targets --all-features`，循环到没有改动为止，然后**看一眼 diff**，确认它只加了 `const`。

---

## 4. 代码审美（务必逐条照做）

总原则：**代码要读起来像它实现的那条公式，而不是像在给编译器打补丁。** 下面把它拆成可以照着执行、可以逐条检查的规则。

### 4.1 命名

- **变量名跟着数学符号走**：`theta`、`omega`、`xi`（twist）、`zeta`（Sim3 的 twist）、`sigma`（对数尺度）、`rho`（逆深度）、`q`（四元数或关节角，看上下文）、`t`（平移）、`s`（尺度）、`k`（反对称矩阵 `[ω]×`）。
- **禁止** `tmp`、`val`、`a1`、`res2`、`data`、`x_new2` 这种名字。实在没有对应的数学符号，就用描述它是什么的名词：`axis`、`half_angle`、`increment`。
- **坐标变换按"目标_from_源"命名**：`world_from_camera`、`camera_from_hand`。乘法读起来像链条：`world_from_hand = world_from_camera * camera_from_hand`。
- **一个概念只有一个名字**（`decisions.md` 规则 3）。全库规范名见下表。新代码只能用规范名，碰到不规范的旧名字要按 §5 改掉。

| 概念 | 规范写法 | 不要写成 |
| :--- | :--- | :--- |
| 群乘法 / 复合 | `a * b` | `compose`、`mul`、`then`（`Transform::then` 表示阅读顺序，是有意保留的例外） |
| 作用到几何对象 | `g * x` | `act`、`apply`、`transform`、`transported` |
| 逆 | `.inverse()` | `inv`、`invert` |
| 单位元 | `Type::IDENTITY` | `identity()`、`Default::default()` |
| 构造（可信输入） | `Type::new(...)` | `from_parts`、`from_rotation_translation`、`make` |
| 构造（不可信输入） | `Type::try_new(...)`、`Type::try_from_xxx(...)` 返回 `Option` 或 `Result` | 在 `new` 里只写 `debug_assert` |
| 转矩阵 | `.to_matrix()`、`Type::from_matrix(&m)` | `matrix()`、`as_matrix()` |
| 取四元数 | `.quaternion()` | `rotation()`（`rotation()` 返回的是 `So3`） |
| 大伴随作用 `Ad_g ξ` | `.transport(...)` 或 `.adjoint() * xi` | `ad(...)` |
| 小伴随 `ad_ξ` | `LieAlgebra::ad(xi)` | |
| 归一化（返回新值） | `.normalized()` | `normalize()`（Python 里的 `normalize` 是例外） |
| 参数结构体字段 | "名词_量"，例如 `translation_tolerance`、`rotation_damping` | `tolerance_translation`、`damping_rotation` |
| 报告是否收敛 | 方法 `.converged()` | 公开字段 `converged: bool` |
| 误差或残差类型 | `XxxResidual` | `XxxError`（`Error` 后缀留给真正的错误类型） |
| 错误类型 | `XxxError`，实现 `Display` 和 `core::error::Error` | 没有实现 `Error` 的 enum |

### 4.2 类型承担不变量

- **不变量写进类型，不要写进注释**：`So3` 一定是单位四元数，`Se3` 一定满足 Study 条件，`Line` 一定满足 `d·m = 0`，`Sim3` 一定有 `s > 0`。
- **存储字段一律私有。** 对外提供 `from_array` / `to_array`，并在文档里写清存储顺序。原因：`Plane` 的存储是 `[d, a, b, c]`，而 `Plane::new(a, b, c, d)` 的参数顺序不同，字段公开的话，直接写 `Plane([a, b, c, d])` 会悄悄算错。
- **没有合法零值的类型不实现 `Default`**：`Motor`、`Point`、`Plane` 的全零值不是合法对象。
- **值类型都加 `#[must_use]`**，写在类型上，不要逐个函数加。
- **构造时就校验**：不可信输入只能经 `try_*` 进入。`new` 可以用 `debug_assert` 检查前提，但必须在文档的 `# Panics` 一节写明"release 下不检查"。

### 4.3 函数和公式

- **一个函数对应一条公式。** doc comment 第一行写出公式本身，必要时注明出处（`design.md §3.4`、论文名）。
- **用解构代替下标**：写 `let [w, x, y, z] = q;`，不要写 `q[0] * q[1]`。
- **用运算符写公式**：`Mat3::identity() + sinc(theta) * k + c * (k * k)`，不要手写 for 循环。`linalg` 已经提供了 `Vector`/`Matrix` 的运算符、`dot`、`cross`、`skew`、`outer`、`transpose`、`block`、`set_block`。
- **热路径不分配内存、不 panic、尽量不分支。** 需要缓冲区就提供 `_into(&mut buf)` 版本。

### 4.4 数值分支只放在 `series` 里

- 所有对 θ（或 σ、范数）的分段都写成 `series.rs` 里一个命名清楚的函数，调用处读起来是一条连续的公式。
- 新增级数系数的完整流程：
  1. 在 `series.rs` 写函数。级数用 `horner`，阈值用 `S::SMALL_EPS_LOW` 还是 `S::SMALL_EPS_HIGH`，要看有没有抵消（见 `decisions.md` 的阈值表）。
  2. 写单元测试：在切换点两侧连续（相对误差 1e-12），并且和闭式一致。
  3. 在 `proofs/LiebeProofs/Diff/Series.lean` 加精确的有理系数，用 `lake exe oracle` 生成对拍用例。
- 实在不属于 θ 分支的阈值（比如 SVD 的秩判定），登记到 `decisions.md` 的"非 series 阈值"表里，在代码注释里写一行理由。

### 4.5 克制

- **不写防御式噪音**：不要到处 `clone()`、无理由 `unwrap()`、随手 `as`。`Copy` 类型直接传值。
- **注释只解释"为什么"，不复述"做了什么"。** 长推导放进 `docs/` 或 `proofs/`。
- **宏只用来消除真正机械的重复**（比如 f32/f64 两份实现），不要用宏藏逻辑。
- **删掉没用的东西**：没人调用的参数、只用一次的抽象、"以后可能用到"的配置。
- **不留兼容垫片**：现在是 0.x 的私有库，改名就直接改，不要留 `#[deprecated]` 的旧别名。

### 4.6 仓库里的好例子（照着这个风格写）

`crates/liebe-core/src/so3.rs`，exp 和 log 各三行，读起来就是公式：

```rust
fn exp(omega: Vec3<S>) -> Self {
    let (sinc_half, cos_half) = sinc_cos(S::HALF * omega.norm());
    let [x, y, z] = (omega * (S::HALF * sinc_half)).0;
    Self { q: [cos_half, x, y, z] }
}

fn log(&self) -> Vec3<S> {
    let [w, x, y, z] = self.canonical();
    let u = Vector([x, y, z]);
    u * (S::TWO * atan2_over_y(u.norm(), w))
}
```

旋转作用在向量上，doc comment 就是公式，实现和公式一一对应：

```rust
/// `R v = v + w t + u × t` with `t = 2 u × v`.
impl<S: Scalar> Mul<Vec3<S>> for So3<S> {
    type Output = Vec3<S>;

    #[inline]
    fn mul(self, v: Vec3<S>) -> Vec3<S> {
        let ([w, ..], u) = (self.q, self.axis_part());
        let t = u.cross(&v) * S::TWO;
        v + t * w + u.cross(&t)
    }
}
```

另外推荐看：
- `series.rs`：所有分支集中在一处，每个函数都有 doc comment 写明公式。
- `liebe-core/src/align/`：错误类型怎么写、文档怎么写。
- `liebe/src/dynamics/lgvi.rs`：数值方法的 doc comment 怎么交代"为什么这样做"。

### 4.7 反例和改法

```rust
// ✗ 下标、魔数、调用处分支，读不出是哪条公式
let t = (w[0]*w[0]+w[1]*w[1]+w[2]*w[2]).sqrt();
let a = if t < 1e-6 { 1.0 - t*t/6.0 } else { t.sin()/t };
// ✓ 一眼看出是 Rodrigues 公式
let theta = omega.norm();
let k = omega.skew();
let r = Mat3::identity() + sinc(theta) * k + one_minus_cos_over_sq(theta) * (k * k);

// ✗ 跨模块传裸数组，读者不知道顺序
pub fn from_twist(xi: [S; 6]) -> Self
// ✓ 用类型，顺序写在文档里（[v; ω]）
pub fn from_twist(xi: Vector<S, 6>) -> Self

// ✗ 吞掉 NaN：一旦有 NaN，结果就是"没有误差"
let worst = errors.iter().fold(0.0, |m, &e| m.max(e));
// ✓ 让 NaN 传播出来
let worst = errors.iter().fold(S::ZERO, |m, &e| if e.is_nan() || e > m { e } else { m });

// ✗ 注释复述代码
// multiply q by p
let r = q * p;
// ✓ 注释说为什么
// Right perturbation: the increment lives in the body frame (decisions.md).
let r = q * So3::exp(delta);

// ✗ 同一个意思两个名字
pub fn compose(&self, other: &Self) -> Self { *self * *other }
// ✓ 只有 `*`，把 compose 删掉
```

### 4.8 每次提交前的审美自查清单

把自己的 `git diff` 从头读一遍，逐条回答。只要有一条回答"否"，就先改好再提交。

1. 每个新增的公开函数、类型、字段，都有 doc comment 吗？第一行写的是公式或者一句话定义吗？
2. 会 panic 的函数有 `# Panics`，返回错误的函数有 `# Errors` 吗？
3. 变量名是数学符号或有意义的名词吗？有没有 `tmp`、`val`、`a1`？
4. 有没有在调用处对 θ 或范数做分支？有的话，挪进 `series`。
5. 有没有跨模块传裸数组？
6. 有没有 `max`、`min`、`clamp` 会吞掉 NaN？
7. 有没有新的公开字段？有没有会构造出非法对象的 `Default`？
8. 新名字都在 §4.1 的规范表里吗？有没有和已有 API 同义的新函数？
9. 有没有多余的 `clone`、`unwrap`、`as`？
10. 注释是在解释"为什么"吗？
11. 新代码和它旁边的代码风格一致吗？字段顺序、参数顺序、`#[inline]` 的用法有没有照抄邻居？
12. 每个新功能都有测试吗？测试名就是它证明的那条性质吗（例如 `exp_log_roundtrip_near_pi`）？
13. 公式有没有用独立方法验证过（中心差分、独立实现，或者 oracle）？
14. CHANGELOG 加条目了吗？Python 绑定和文档同步改了吗？

### 4.9 测试怎么写

- proptest 的策略用名词命名：`any_rotation()`、`near_pi_rotation()`、`stress_angle()`（这几个在 `tests/common/mod.rs` 里）。
- 断言用 `assert_close!(a, b, tol)`。容差要有依据，写成"几个 ulp 乘以数量级"，并在注释里说明来源。
- 一个测试只证明一条性质。
- 修 bug 必须带回归测试，而且要确认它在旧代码上会失败（先改回旧代码跑一次）。
- proptest 找到反例后，把那个输入写成一个具名测试，再删掉 `.proptest-regressions` 文件。

---

## 5. 剩余工作：按顺序做

### 5.0 开工前

2. 跑一遍 §3，记下基线测试数。
3. 新建一个分支，例如 `git switch -c api-round`。整个 API 改造期间**不要穿插其他功能**。

### 5.1 API 改造：阶段 1（只动 liebe-core，一次做完）

每一小步都做成一个提交，每个提交都要通过 §3。**改名之前先 `grep -rn` 确认旧名字确实存在；如果找不到，跳过这一步并在提交信息里注明。**

| 步骤 | 旧 | 新 | 位置 |
| :--- | :--- | :--- | :--- |
| 1 | liebe-solve 的 `Manifold` | 挪到 `liebe_core::manifold`，并改为 `LieGroup<DOF>: Manifold<Tangent = Vector<S, DOF>>`；`⊞`/`⊟` 只保留这一处定义；删掉 `fit/group.rs` 里的 `Real` 别名 | `liebe-core/src/lie.rs`、`liebe-solve/src/manifold.rs`、`fit/group.rs` |
| 2 | `LieGroup::identity()` 和各类型的 `fn identity()` | 关联常量 `const IDENTITY: Self` | `lie.rs`、`so3.rs`、`se3.rs`、`sim3.rs`、`pga/mod.rs`、`frames/transform.rs` |
| 3 | `Se3::from_rotation_translation(r, t)` | `Se3::new(r, t)`，另加 `Se3::from_rotation(r)` 和 `Se3::from_translation(t)`；`Sim3` 同理 | `se3.rs`、`sim3.rs` |
| 4 | `Motor::from_rotation_translation(q: [S; 4], t)` | `Motor::new(rotation: So3<S>, translation: Vec3<S>)` | `pga/motor.rs` |
| 5 | `Motor::rotation() -> [S; 4]` | `Motor::quaternion() -> [S; 4]` | `pga/motor.rs` |
| 6 | `Bivector::from_twist([S; 6])` 和 `twist() -> [S; 6]` | 改为接收和返回 `Vector<S, 6>` | `pga/mod.rs` |
| 7 | `Line::from_plucker` | `Line::try_from_plucker` | `pga/mod.rs` |
| 8 | `Point::direction(x, y, z)` | `Point::ideal(x, y, z)` | `pga/mod.rs` |
| 9 | `Motor::canonical(self)`、`align_hemisphere(self, &r)` | 都改成 `&self` | `pga/motor.rs` |
| 10 | 缺少 `try_*` | 新增 `Sim3::try_new`、`So3::try_from_quaternion`、`Se3::try_from_motor`（用 `STUDY_TOL` 判定） | `sim3.rs`、`so3.rs`、`se3.rs` |
| 11 | PGA 的公开字段，以及 `Motor`、`Point`、`Plane` 的 `Default` | 字段私有，加 `from_array`/`to_array`，删掉 `Default` | `pga/mod.rs`（`batch` 和 Python 绑定改走 `from_array`） |
| 12 | `So3::matrix()`、`Se3::matrix()` | `to_matrix()`；补上 `Se3::from_matrix` 和 `Sim3::to_matrix` | `so3.rs`、`se3.rs`、`sim3.rs` |
| 13 | `Sim3::project_se3()` | `Sim3::rigid_part()` | `sim3.rs` |
| 14 | 值类型缺 `#[must_use]` | 给 `Plane`、`Line`、`Point`、`Motor`、`Bivector`、`Se3`、`Sim3`、`Vec3Batch`、`So3Batch`、`MotorBatch` 加上 | 各类型定义处 |
| 15 | `batch/algebra.rs` 复制了一份 series 系数 | 让 `series` 对 `Lanes` 泛型（`Lanes` 挪到不受 feature 门控的 `lanes.rs`，并加 `select_with`，标量路径只计算选中的那一支），然后删掉复制的那份。**batch 的逐比特测试和 oracle 必须仍然通过** | `series.rs`、`batch/` |
| 16 | 数值差分 Jacobian 写了大约 12 份 | 保留一个公开的 `central_difference`，测试都改用它 | 新建 `liebe-core/src/numeric.rs`，各 `tests/` |
| 17 | 无用的 `Scalar::tan`/`sinh`/`cosh`、`Matrix::trace`、`DynTransform::try_then` | 删掉 | `scalar.rs`、`linalg.rs`、`frames/dynamic.rs` |
| 18 | 缺 `Rot6D`/`Rot9D` 的根导出 | 在 `lib.rs` 加 `pub use rot::{Rot6D, Rot9D};` | `liebe-core/src/lib.rs` |

**阶段 1 完成的标志**：整个 workspace 能编译、测试全绿、测试数不比基线少、oracle 全部通过、Python 测试全部通过。

### 5.2 API 改造：阶段 2（可以按 crate 分开做）

**frames（最重要，做之前先读 `decisions.md` 的"frames 与其余模块打通"）**
- `Transform<Src, Dst, G>` 改成 `Transform<Dst, Src, G>`。所有用到的地方、文档和示例都要跟着改，`compile_fail` 测试也要改，并确认它们依然会编译失败。
- 去掉 `frames` 里和根类型撞名的别名 `Point`、`Plane`、`Line`、`Vec3`（`frames/in_frame.rs:26-32`），统一写成 `In<F, X>`。
- 新增 `Twist<F>` 和 `Wrench<F>` 两个类型：twist 用 `Ad` 变换，wrench 用余伴随 `Ad⁻ᵀ` 变换；提供 `power(twist, wrench) -> S`；混用要能编译报错，并写 `compile_fail` 测试。`frames::Twist<F, D>` 这个别名去掉，`Transform::ad` 改名为 `transport`。
- `liebe::dynamics` 里的 `Wrench`（扭矩在机体系、力在世界系）改名为 `ExternalLoad`，避免和 frames 的 `Wrench` 撞名。`multibody` 里的 `Spatial` 换成新的 `Twist`/`Wrench`。
- `Transform<Dst, Src, G>` 实现 `Manifold`（右扰动，切向量在 `Src` 系）。spline、kinematics 和 `liebe-solve` 的公开入口接受带坐标系的类型。
- 增加别名 `So3Spline<S>`、`Se3Spline<S>`、`Sim3Spline<S>`。

**liebe（spline 和 kinematics）**

| 旧 | 新 |
| :--- | :--- |
| `CubicSpline::on(knots, points)` 和 `SplitSe3Spline::on` | `::new(knots, points)` |
| `Linearization.jacobians` | `pose_jacobians` |
| `MotionLinearization.velocity` / `.acceleration` | `velocity_jacobians` / `acceleration_jacobians` |
| `SplitLinearization.rotation` | `rotation_jacobians` |
| `SplitSample.velocity` / `.acceleration` | `linear_velocity` / `linear_acceleration` |
| `SplitSample::proper_acceleration` | `specific_force` |
| `SplitSe3Spline::rotation()` | `attitude()` |
| `Knot { segment, u }` | `SegmentTime { segment, u }` |
| `Knots::count()` | `point_count()`，另加 `segment_count()` |
| `Chain::tree()` | `to_tree()` |
| `Tree::add(...)`（父节点不存在时 panic） | 返回 `Result<JointId, TreeError>` |
| `JointId(pub usize)` | 不透明类型，用 `.index()` 取下标 |
| `IkOptions.damping_translation` 等 | `translation_damping`、`rotation_damping`、`translation_tolerance`、`rotation_tolerance`、`step_tolerance` |
| `IkReport.converged` 字段 | `converged()` 方法 |
| `analytic::Structure` | `StructureError`，实现 `Display` 和 `Error` |
| `Screw` 的公开字段 | 私有字段，加 `twist()` 访问器；`Screw::transported(&g)` 改成 `g * screw` |

另外，`Tree` 新增 `kinematics(link, q)`，`SplitSegment` 抽成公共类型。这样 `liebe-solve/src/ik/factors.rs` 和 `fit/factors.rs` 里重复的计算就可以删掉。

**liebe-solve**

| 旧 | 新 |
| :--- | :--- |
| 依赖 `liebe-core` 和 `liebe` 两个 crate | 只依赖 `liebe`，代码里的 `liebe_core::` 全部换成 `liebe::` |
| 根导出 `Options`、`Summary`、`Termination` | `LmOptions`、`LmSummary`、`LmTermination` |
| `ik` 里的 `pub use crate::{Loss, Options}` | 删掉 |
| `Problem::sparsity()` | `pattern()` |
| 只有部分后端有 `factorizations()` | 改成 `LinearSolver` trait 的方法，`DenseLdlt` 也实现 |
| `GoalError`（现在含 `translation`、`rotation`、`distance` 三个字段） | `GoalResidual`，字段不变 |
| `IkProblem::target(...)` | `pose(...)`，另加 `From<&Tree>` |
| `PositiveScalar::get()` / `S2::get()` | `value()` / `direction()` |
| 根导出 `fit::*` 但不导出 `ik::*`，两边不一致 | 都只在各自模块下访问，删掉根导出 |

**Python**（跟着 Rust 的新名字改，**不新增模块**）

| 旧 | 新 |
| :--- | :--- |
| `rot.matrix_to_rot6d` | `rot.rot6d_from_matrix` |
| `pga.transform_point` / `transform_plane` / `transform_line` | `pga.act_point` / `act_plane` / `act_line` |
| `sim3.from_parts`、`se3.from_parts`、`pga.from_rotation_translation` | `sim3.new`、`se3.new`、`pga.motor_new`（三处保持一致） |
| `torch.so3_exp` / `so3_log`（输入输出是矩阵） | `so3_exp_matrix` / `so3_log_matrix` |

`.pyi` stub、README 和测试同步改。批处理 kernel 改为调用 `liebe_core::batch`。

**文档**
- 公开函数补齐 `# Panics` 和 `# Errors`（`cargo clippy -- -W clippy::missing_panics_doc -W clippy::missing_errors_doc` 能列出大部分）。
- 给核心类型写可运行的 doc 示例：`So3`、`Se3`、`Sim3`、`Motor`、`Plane`/`Line`/`Point`、`Rot6D`/`Rot9D`、`CubicSpline`、`FrameTree`、`Tree`、`Multibody`、`Problem`。
- 每个 crate 的根文档写清 feature 列表，并启用 `#![cfg_attr(docsrs, feature(doc_auto_cfg))]`。
- `design.md` 顶部加一句"API 草图已过时，以 rustdoc 和 decisions.md 为准"。
- README 的示例代码改成 doctest，方法是在 `lib.rs` 里 `#![doc = include_str!("../../README.md")]` 或单独建一个测试文件。
- `scalar.rs` 关于阈值的文档按 `decisions.md` 的阈值表重写。原来写的"θ¹..θ³ / θ⁴..θ⁵"是错的。
- 把"右不变残差"的说法改成"右 ⊟ 残差 `log(T*⁻¹T)`，即机体系误差"。位置：`ik/mod.rs`、`fit/group.rs`、`fit/factors.rs`。

### 5.3 API 改造：阶段 3（收尾）

- 删掉 `tools/`，并改掉 `pga/mod.rs` 里指向它的文档。CI 校验的生成器是 `proofs/gen/pga.py`。
- 测试辅助代码去重：
  - `ur5()`、`arm7()` 抽到共享的 `robots.rs`，用 `#[path]` 引入；
  - `spline_so3.rs` 和 `spline_se3.rs` 合并成一个对 `G` 泛型的测试；
  - 差分测试从 `liebe/tests` 挪到 `liebe-core/tests`，nalgebra 和 glam 只锁一个版本，放进 `[workspace.dependencies]`。
- 清掉 `libm` 的 unused dependency 警告（`#[cfg(all(feature = "std", feature = "libm"))] use libm as _;`）。
- CHANGELOG 的 `Changed` 一节整理出完整的破坏性改动列表，每条写成"旧 → 新"。

### 5.4 发版 `v0.1.0`

按 `decisions.md` 的"发版"一节操作：
1. 把 `CHANGELOG.md` 的 `[Unreleased]` 内容挪进 `## [0.1.0] - <日期>`，更新底部的对比链接。
2. 把 `Cargo.toml` 的 `workspace.package.version` 改成 `0.1.0`。
3. 提交 `chore(release): v0.1.0`，body 写一段版本摘要。
4. `git tag -a v0.1.0`，tag 信息用 CHANGELOG 里 0.1.0 那一节的内容。
5. `git push && git push origin v0.1.0`。

### 5.5 之后：已知短板

都写在文档里了，按需要做：

| 项 | 思路 |
| :--- | :--- |
| `batch::transform_each` 不开 `simd` 时比标量循环慢 3–7 倍 | 按列分块，或者默认就走 lanes 实现 |
| batch 的 `exp`/`log` 没有提速 | 需要向量化的 sin/cos/atan2 多项式。要么和标量版本逐比特一致，要么明确放宽契约并写进文档 |
| `target-cpu=native` 下部分 f64 雅可比变慢约 2 倍 | 原因未明，看 `benchmarks.md` 的分析 |
| `SparseLdlt` 没有降填充排序 | 大规模问题用 faer |
| SE-Sync | 需要 `LinearSolver` 支持"分解一次、求解多次" |
| Shonan 在大图上 | 截断 CG 缺预条件子 |
| SP5/SP6 只有子问题 | 整臂求解器还没做 |
| `se3::left_jacobian_linearizes_exp` 在 `PROPTEST_CASES≥3000` 时会因为拒绝太多用例而中止 | 改用直接生成合法样本的策略 |

### 5.6 v0.1.0 之后的 IK 和估计功能（负责人已同意，按 ①→⑪ 的顺序做；③④ 的规格见下文，执行时排在 ⑦、⑨ 的位置）

每一项都按 §3 的门禁和 §4 的审美要求来做。新类型遵守 §4.1 的命名规范；数学上拿不准时，先写测试。

**① 部分自由度目标**（`liebe_solve::ik`，最便宜，先做）
- 新增 `Goal::axis(link, point, axis)`：锁住位置，并让连杆上的某条轴对齐到给定方向，绕该轴自由转动。残差 5 维：位置 3 维，方向 2 维，方向误差取 `axis_link × axis_target` 在垂直平面上的两个分量。
- 新增 `Goal::look_at(link, axis, target_point)`：2 维，让连杆的某条轴指向目标点。
- 新增 `Goal::on_line(...)`、`Goal::on_plane(...)`：点到直线、点到平面的距离，可以直接用 PGA 的 `Line`/`Plane` 表示目标。
- 测试：每个 factor 的 Jacobian 都和中心差分对比（用 `check::max_jacobian_error`）；在 7 轴臂上收敛；锁住的方向误差小于 1e-9，放开的那个自由度确实可以自由变化。

**② 相对位姿目标**（`liebe_solve::ik`）
- 新增 `Goal::relative(link_a, link_b, a_from_b)`：两个连杆之间的相对 SE(3)，残差是 `log((a_from_b)⁻¹ · T_a⁻¹ T_b)`。用于双臂端同一个物体。
- 测试：双 7 轴臂共用一棵树，左右手相对位姿锁住的同时，箱子跟随一个目标位姿；Jacobian 和中心差分对比。

**③ 微分 IK 的规格**（执行顺序见 ⑦；`liebe::kinematics::differential`，no_std，不分配内存）
- 先写一个定长 dense 的凸 QP：`min ½ xᵀHx + gᵀx  s.t.  lb ≤ x ≤ ub, A x ≤ b`，用 active-set 方法，`n ≤ 40`，放在 `kinematics/differential/qp.rs`。测试：和暴力枚举有效集的结果对比；做退化情形（约束冗余、H 半正定）的测试。
- 任务接口：`Task` trait，提供残差 `e(q)` 和 `J(q)`，与 ① 里的目标共用数学定义。每个控制步求解 `min Σ wᵢ‖Jᵢ q̇ − kᵢ eᵢ‖² + λ‖q̇‖²`，约束包括速度上下限，以及把关节限位转成的速度约束 `(q_min − q)/dt ≤ q̇ ≤ (q_max − q)/dt`（可选 CBF 增益）。
- 返回 `q̇` 和一个报告（是否有约束被激活、各任务的误差）。
- 测试：跟踪一条连续的 SE(3) 轨迹，关节速度始终不超限；穿过奇异位形时 q̇ 有界；在关节限位附近减速但不越界；逐帧积分后的轨迹没有跳变。基准：7 轴臂、3 个任务，单步耗时应远低于 2 ms，在提交信息里记录实测数字。

**④ 7 轴臂角解析解的规格**（执行顺序见 ⑨；`liebe::kinematics::analytic`）
- `SevenSrs::new(&Chain<S, 7>) -> Result<Self, StructureError>`：检测 SRS 构型（关节 1–3 的轴交于一点，4 是肘关节，5–7 的轴交于一点）。`solve(&target, psi) -> Solutions<[S; 7], 8>`，其中 `psi` 是臂角。另外提供 `feasible_psi(&target, limits)`，返回满足关节限位的臂角区间。
- Franka 这类带偏置的臂：`SevenOffset::solve(&target, q7)`，以 q7 为参数（He & Liu 2021）。如果推导复杂，可以只做 SRS，但要在文档里写明不支持哪些构型。
- 测试：任取 q，正运动学得到位姿，再用 q 对应的臂角反解，解集里必须包含原来的 q；每组解都能复现位姿到 1e-12；和 `ik::General6R`、优化 IK 交叉验证。

**⑤ 并行多起点**（`liebe_solve::ik`，成本低）
- 把 `IkProblem` 内部的 `Rc` 换成 `Arc`，确保它满足 `Send + Sync`（加上编译期断言 `fn assert_send<T: Send>() {}`）。
- `solve_multistart` 在 `std` 下用 rayon 并行求解各个起点；挑选最优解的规则保持不变，包括 NaN 不能胜出。
- 测试：并行和串行求解的结果逐比特一致。基准：在 UR5（±3 rad 限位）上，16 个起点和 64 个起点各自的耗时，写进提交信息。

**⑥ 增广拉格朗日（ALM）等式硬约束**（`liebe_solve`）
- 新增 `Constraint` trait，接口和 `Factor` 相同，但语义是"残差必须为 0"。`Problem::add_constraint(...)`。
- 新增 `AugmentedLagrangian { inner: LevenbergMarquardt, options }`：外层循环把约束 `c(x)` 写成 `λᵀc + (μ/2)‖c‖²` 并入目标，交给 LM 求解。每轮按标准规则更新：`λ ← λ + μc`；如果 ‖c‖ 下降不够，`μ ← 10μ`。终止条件是 ‖c‖∞ 小于容差，并且内层 LM 已收敛。返回报告，包含约束违反量和外层迭代次数。
- 用它改写双臂搬运：用协作任务空间（CTS）写法，绝对任务是箱子位姿，相对任务 `Goal::relative` 作为硬约束。
- 测试：硬约束收敛到 1e-10，软约束版本做不到；在一个已知解析解的约束问题（例如球面上的最小二乘）上和闭式解对比。

**⑦ 微分 IK**：内容同上文的 ③（原编号）。

**⑧ 分层 QP**（`liebe::kinematics::differential`，在 ⑦ 之后）
- `solve_hierarchy(levels: &[Level])`：从第 1 层开始逐层求 QP，每解完一层，就把它的任务残差最优值作为等式约束加到后续各层。等式约束统一用零空间投影或者 active-set 处理，选一种，并在注释里说明理由。
- 测试：低优先级任务不能影响高优先级任务的最优值（逐层对比单独求解高优先级的结果）；人形或双臂例子，安全约束 > 闭环 > 末端任务 > 姿态舒适项。

**⑨ 7 轴臂角解析解**：内容同上文的 ④（原编号）。

**⑩ 并联闭链**（在 ⑥ 之后）：闭环约束写成 ⑥ 的 `Constraint`；运动学、IK、约束投影后的 Jacobian 都基于它；最后再做带约束的动力学。见 `roadmap.md`。

**⑪ SE₂(3) 与 Invariant EKF**
- 先在 `liebe-core` 新增 `Se23<S>`（扩展位姿：姿态 R、速度 v、位置 p）：实现 `LieGroup<9>`、`LieJacobian<9>`、`LieAlgebra<9>`。按 §4.4 的流程加 series 系数和 oracle 对拍，复用 SO3 的系数（右下块和 SE3 的 Q 类似，`v` 和 `p` 两列共享同一个 J_l）。
- 然后在 `liebe` 新增 `estimation` 模块（no_std、定长）：IMU 预测加上腿式运动学或位置观测的 InEKF（Hartley 2020）。
- 测试：`Se23` 的全套群测试（照抄 `tests/se3.rs` 的结构）；滤波器在仿真轨迹上的 NEES 一致性，并和普通 EKF 对比；误差动力学与状态无关，用数值验证。

`roadmap.md` 里"规划"一节的条目（serde/互转、URDF、手眼标定、闭链等）**要等负责人确认后再做**。

---

### 5.7 最后一步：打磨文档和 README

**等 §5.1 到 §5.6 全部完成后再做。** 太早做的话，API 一改，文档就过时了。

**① 文档统一过一遍**
- 逐个检查 `docs/` 下的文件，跟最终代码对齐：
  - `guide.md`：概念指南。所有类型名、方法名都要和最终 API 一致；每节至少配一个可运行的小例子，例子本身写成 doctest，或者放进 `examples/`。
  - `decisions.md`：删掉已经过时的条目（比如"API 决定"里已经落地的部分可以改写成现行规范），保持它是唯一的真值源。
  - `roadmap.md`：只保留真正还没做的条目，做完的移到"已完成"。
  - `design.md`、`design-audit.md`：顶部加历史文档说明，正文不改。
  - `benchmarks*.md`：在最终代码上重新跑一遍，更新数字，并注明机器和 rustc 版本。
- 每个 crate 的根文档（`lib.rs` 里的 `//!`）都要有：一句话定位、feature 表、一个可运行的完整示例、指向各模块的导航。
- `cargo doc --workspace --all-features --no-deps --open` 打开看一遍。每个公开项都有文档；首页能看懂这个库是干什么的；没有断链（`RUSTDOCFLAGS="-D warnings"` 能通过）。
- Python 侧：`bindings/liebe-py/README.md` 和 `.pyi` stub 跟最终 API 对齐，所有示例都能直接运行。

**② 写一份 fancy 的 README**（全部工作的最后一件事）

目标：访客 30 秒内看懂 liebe 是什么、为什么值得用，3 分钟内跑起第一个例子。要求：
- **开头**：项目名、一句话定位（例如 "Singularity-free 3D spatial computing in Rust: Lie groups, PGA/CGA, kinematics, dynamics — formally checked"），一行徽章（CI 状态、License、Rust nightly 版本、no_std）。
- **一张图**：用 SVG 或 Mermaid 画三个 crate 的分层和各自的模块。SVG 放在 `docs/assets/`，用相对路径引用，确保在 GitHub 上能直接显示。
- **亮点**，每条一句话、配一个数字，数字必须是实测的，并标明出处：
  - 无奇点：exp/log 在 0、π 和恰好等于 π 处都精确；
  - 编译期坐标系安全：乘错坐标系会编译失败，附一个 `compile_fail` 的小例子；
  - 形式化验证：Lean 证明加 oracle 逐条对拍；
  - 求解能力：IK 全家桶（解析解、优化、通用 6R 全部解、微分 IK），带证书的 Shonan；
  - 性能：和 nalgebra、glam 的对比表，数字取自 `docs/benchmarks.md`。
- **快速上手**：15 到 25 行的代码示例，涵盖 frames、PGA、spline、IK。这段代码必须是 doctest，用 `#![doc = include_str!("../../README.md")]` 引入，或者放进一个单独的测试文件，保证它永远能编译、能跑。
- **能力矩阵**：按模块列出功能和状态，状态用 ✅ / 🚧 表示。
- **安装与 feature 表**：Rust 端 `cargo add` 的写法和 feature 说明（`std`、`alloc`、`libm`、`simd`、`cga`、`faer`、`parry`）；Python 端 maturin 的安装步骤；Lean 端怎么验证。
- **正确性说明**：用一小节讲验证的层次（见 §9），这是 liebe 和同类库最大的区别。
- **结尾**：文档链接、贡献说明（指向 `decisions.md` 和本文档）、License。

**审美要求**：README 本身也要克制。不堆砌形容词，不写"blazingly fast"这类没有数字支撑的话；每一句话都要么有数字，要么有代码，要么有链接。写完后照着它从零操作一遍：clone、跑示例、装 Python 包，每一步都要真的能走通。

## 6. 合并和提交

### 6.1 合并流程

只适用于合并别人的分支：

1. `git merge --no-ff --no-commit <branch>`
2. `git diff --name-only --diff-filter=U` 查看冲突。`CHANGELOG.md` 两边的条目都保留；`docs/roadmap.md` 以更新的规划为准。
3. 依次执行 `cargo clippy --fix …`（循环到没有改动）、`cargo fmt --all`，然后跑完 §3 的全部门禁。
4. 用 `grep -rn '^<<<<<<<\|^>>>>>>>' .` 确认没有残留的冲突标记。
5. `git status` 确认所有改动都已暂存（曾经出现过提交信息说修了某个问题，但对应文件根本没提交的情况）。
6. `git commit`，提交信息按 §6.2 写，**单独执行**。
7. `git push`，**单独执行**。

为什么要拆开执行：有一次合并冲突没被发现，紧跟着的 `git commit -am` 把带冲突标记的文件提交并推送了，事后只能再补一个修复提交。

### 6.2 提交信息

Conventional Commits 格式，**body 必填**：

```
type(scope): summary（祈使语气，小写开头，不加句号，不超过 72 字符）

做了什么，为什么这样做。关键取舍、数值结论（误差、性能前后对比）、
测试覆盖。每行不超过 72 字符，可以用列表。
```

- type 可选：`feat`、`fix`、`perf`、`refactor`、`test`、`docs`、`build`、`ci`、`chore`。
- scope 示例：`core`、`so3`、`se3`、`sim3`、`pga`、`series`、`rot`、`frames`、`batch`、`align`、`spline`、`kinematics`、`dynamics`、`solve`、`fit`、`ik`、`global`、`py`、`proofs`、`oracle`。
- `perf` 提交必须附带改动前后的性能数字；`fix` 提交必须说明回归测试是什么。
- 每个提交都要在 `CHANGELOG.md` 的 `[Unreleased]` 里加一条，写给库的使用者看。

---

## 7. 数值上踩过的坑

做到相关代码时，先读这一节。

- **抵消**：`θ − sin θ` 在 θ = 1e-4 时，闭式只剩 7 位有效数字。阈值是按截断误差和舍入误差平衡算出来的，见 `decisions.md` 的阈值表。不要随意改。
- **两变量奇点**：Sim3 的 `W(σ, θ)` 和 `J_l` 不能用单变量阈值处理。前者用单位圆级数，后者用 scaling and squaring。
- **双倍覆盖**：q 和 −q、M 和 −M 表示同一个变换。`log` 只在 `w < 0` 时翻转符号，`w == 0` 时按 `(x, y, z)` 的字典序决定。`PartialEq` 比较的是表示本身。
- **溢出**：用 Cramer 法求 `det W`、SVD 里的 `α·β`，都要先做缩放。
- **可复现**：`Scalar::sin_cos` 标了 `#[inline(never)]`，不要去掉。原因是 LLVM 在有的调用点会把 sin/cos 合并成 `sincos`，有的不会，两者结果最多差 1 ulp。
- **LM 判停**：在最优点附近，舍入误差会让每一步都被拒绝。只有"接受一步之后的第一次拒绝"可以判定为收敛，否则 Jacobian 写错的情况也会被误判成收敛。
- **f32**：所有默认容差都要按标量类型分别给，f64 的默认值在 f32 下根本达不到。
- **反射**：PGA 里反射后的点权重是 `−w`；反射保持 meet，但 join 会变号。Lean 已经证明了这两点。

---

## 8. 怎么推得更快

- **按文件归属拆任务**，不要按功能拆：同一时间一个文件只能有一个人改。新功能尽量放在新文件里。
- **必须串行的只有改 core 的 trait 这类全局重构**（§5.1），其余都可以并行。
- **减少合并冲突**（建议先做）：CHANGELOG 改成碎片文件，每个分支往 `changelog.d/<名字>.md` 写自己的条目，发版时用脚本拼起来。roadmap 的状态只由负责合并的人更新。
- **编译提速**：
  - 装 `sccache`，多个 worktree 之间共享编译缓存；
  - 用 `cargo nextest` 并行跑测试；
  - 长时间的测试加 `#[ignore]`，放到定时 CI 里跑。
- **先审查后修复**：全库审查分四个维度（API 一致性、重复与死代码、文档、数值边界）。审查只出清单，不改代码；修复按文件分区派出去。

## 9. 怎么推得更好

验证分层，新功能至少做到第 1、2 层，核心公式要做到第 5 层：

1. proptest，覆盖分支附近的刁钻角度（`stress_angle()`）；
2. 和中心差分对比；
3. 和独立参考实现对比（Padé 矩阵指数、长级数、Horn 方法、拉格朗日方程）；
4. 和 nalgebra / glam 做差分测试；
5. Lean oracle 精确对拍（`proofs/Oracle.lean`）；
6. 变异检查：故意改坏一个系数，确认测试会失败，然后改回来。

性能方面：先写对、写好看，再用 criterion 证明它是热点，最后才优化。每个 `perf` 提交都要附带改动前后的数字，对比基线是 nalgebra 和 glam。

---

## 10. 文件速查

| 想做什么 | 看哪里 |
| :--- | :--- |
| 改约定、阈值或 API 规范 | `docs/decisions.md`（先改这里） |
| 查公式依据 | `docs/design.md` 的对应章节、`proofs/LiebeProofs/*.lean` |
| 加 Lean 对拍 | `proofs/Oracle.lean`、`proofs/fixtures/`、`crates/liebe-core/tests/{oracle,oracle_f32}.rs`、`tests/common/oracle.rs` |
| 加级数系数 | `crates/liebe-core/src/series.rs`，以及 `proofs/LiebeProofs/Diff/Series.lean` |
| 测试辅助函数 | `crates/liebe-core/tests/common/mod.rs` |
| 性能数据 | `docs/benchmarks.md`、`docs/benchmarks-batch.md`、`crates/*/benches/` |
| CI | `.github/workflows/ci.yml` |
| Python | `bindings/liebe-py/`（README 里有建 venv 的步骤） |

## 待决问题

有拿不准的问题，追加到这里，附上日期和上下文，交给负责人决定。

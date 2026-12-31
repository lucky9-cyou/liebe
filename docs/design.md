# `liebe` 技术设计文档：通用 3D 空间计算、射影几何代数与流形优化库

> **项目名**：`liebe`（Lie + Liebe）
> **目标生态**：Rust (`no_std` 核心 + `std` 高层模块) + Python (PyO3 / PyTorch 零拷贝互操作)  
> **设计原则**：数学结构统一、编译期安全、零奇点数值稳定、核心无运行时开销

---

## 1. 定位、差异化边界与 Non-Goals

### 1.1 核心定位
`liebe` 是一个面向机器人学、计算机视觉、具身智能、空间计算与科学仿真的**通用 3D 几何与李群流形基础设施库**。它将五个在现有生态中割裂的领域统一在一致的代数与类型体系下：
1. **射影几何代数（3D PGA $\mathbb{R}_{3,0,1}$）**：以平面为基本元素，统一表示点、线（Plücker 坐标）、面、刚体运动（Motor）及交（Meet）/并（Join）/反射/投影运算。
2. **李群与李代数（$\mathrm{SO}(3), \mathrm{SE}(3), \mathrm{Sim}(3)$）**：全定义域无奇点 $\exp/\log$、解析左/右雅可比及其逆、连续时间 $C^2$ 累积李群 B 样条。
3. **编译期坐标系安全**：零成本幻影类型约束，防止世界系/机体系/传感器系混算。
4. **流形非线性优化与旋量运动学**：通用 `Manifold` 抽象（$\boxplus/\boxminus$）、解耦稀疏求解器的 GN/LM 优化器、指数积（PoE）正逆运动学。
5. **可微 ML 旋转表示与 PyTorch 桥接**：`Rot6D` / `Rot9D` 解析前向/反向投影，支持 DLPack / NumPy 零拷贝与自定义 `torch.autograd.Function`。

### 1.2 生态对比与差异化边界

| 维度 | `nalgebra` | `glam` | `klein` (C++) | `sophus` / `sophus-rs` | `factrs` | **`liebe`** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 核心抽象 | 通用线性代数 | SIMD 游戏向量 | 3D PGA 刚体 | 李群 $\mathrm{SO/SE/Sim}$ | 因子图 SLAM | **PGA + 李群 + 样条 + 流形优化统一** |
| 点/线/面统一几何 | 仅欧氏向量 | 仅向量 | 原生 $\mathbb{R}_{3,0,1}$ | 无 | 无 | **原生 $\mathbb{R}_{3,0,1}$ + 无缝李群映射** |
| $\mathrm{Sim}(3)$ & 解析雅可比 | 无 | 无 | 无（刚体限定） | 支持 | 有限 | **完整（含 $\theta\to 0/\pi$、$\sigma\to 0$ 分支）** |
| 编译期 Frame 安全 | 无 | 无 | 无 | 无 | 键索引 | **零成本泛型 + `DynFrame` 逃生舱** |
| 连续时间李群 B 样条 | 无 | 无 | 无 | 无 | 无 | **原生 $C^2$ 累积样条 + 控制点雅可比** |
| ML 旋转 (`Rot6D/9D`) + PyTorch | 无 | 无 | 无 | 无 | 无 | **一等公民（解析 VJP + DLPack）** |
| `no_std` 支持 | 部分 | 支持 | N/A | 部分 | 否 | **Core / Frames / Spline / Kinematics 全支持** |

### 1.3 明确的 Non-Goals
- **不做通用稠密/稀疏线性代数库**：不重复造 BLAS/LAPACK 或稀疏分解轮子；固定小维度矩阵（$\le 7\times 7$）内置特化，大规模线性系统通过 `LinearSolver` trait 委派给 `faer` 等后端。
- **不做网格/碰撞/物理引擎**：不提供三角网格拓扑、CSG 布尔、BVH 宽相碰撞或刚体接触动力学。
- **不做通用自动微分框架**：不构建动态计算图；提供闭式解析雅可比与 PyTorch `autograd` 桥接。
- **不做端到端 SLAM 系统**：不内置回环检测、词袋模型或前端特征提取，仅提供底层流形与优化原语。

---

## 2. Workspace 与模块分层

采用 4 层自底向上无环依赖的 Cargo Workspace，各层可独立引入：

```text
liebe/
├── crates/
│   ├── liebe-core        # Layer 1: PGA R_{3,0,1}, SO(3)/SE(3)/Sim(3), exp/log, Jacobians, Rot6D/9D
│   ├── liebe-frames      # Layer 2: 编译期坐标系类型系统 + DynFrame 运行时逃生舱
│   ├── liebe-spline      # Layer 3: SO(3)/SE(3)/Sim(3) 累积三次 B 样条求值与解析雅可比（拟合在 liebe-optim）
│   ├── liebe-optim       # Layer 4a: Manifold trait, GN/LM 优化器, 鲁棒核, faer 稀疏后端
│   ├── liebe-kinematics  # Layer 4b: 旋量理论, PoE 正运动学, 几何雅可比, DLS 逆运动学
│   └── liebe              # Facade crate: 统一重导出与特性组合
├── proofs/                # Lean 4 形式化公式核对层 (lake build 独立 CI 门禁，不影响 Rust 编译)
│   ├── LiebeProofs/Pga.lean       # R_{3,0,1} 基底乘法、对偶、三明治积外同态、Motor Study 归一化
│   ├── LiebeProofs/LieSim3.lean   # SO(3)/SE(3)/Sim(3) 群公理、伴随同态、Sim(3) 作用律
│   └── LiebeProofs/Diff.lean      # B 样条 C^2/速度加速度/控制点雅可比与 Rot9D Sylvester 变分
└── bindings/
    └── liebe-py          # PyO3 + maturin Python 扩展 (NumPy / DLPack / PyTorch)
```

| Crate | `no_std` | `alloc` 需求 | 关键 Feature Flags |
| :--- | :--- | :--- | :--- |
| `liebe-core` | 是 | 无 | `std`（默认关闭时需 `libm`）, `f32`, `f64`, `simd`, `serde`, `bytemuck` |
| `liebe-frames` | 是 | 无（`dyn-frame` 需 `alloc`） | `dyn-frame`（启用 `FrameId` 与运行时转换图 `FrameTree`）, `serde` |
| `liebe-spline` | 是 | 需 `alloc` | `std`（只做求值与雅可比，严格只依赖 Layer 1–2；拟合 `SplineFitter` 位于 `liebe-optim`） |
| `liebe-optim` | 否（默认 `std`） | 需 `alloc` | `faer-backend`（默认）, `rayon`（并行雅可比装配）, `global-init`（Chordal + Shonan 升维全局初始化） |
| `liebe-kinematics` | 是 | 需 `alloc` | `std`, `optim-ik`（接入流形 LM 求解带约束 IK） |

工具链：Rust nightly + edition 2024，尽量使用最新语言特性；不稳定 feature 必须单独门控并在 `docs/decisions.md` 登记。

标量抽象：`pub trait Scalar: Copy + PartialOrd + 'static` 仅对 `f32` / `f64` 密封实现（sealed trait），内置**按公式阶次分级**的编译期阈值常量（见 §3.4），以及 `STUDY_TOL`；避免浮点泛型带来的代码膨胀与精度失控。

---

## 3. Layer 1：数学内核（3D PGA $\mathbb{R}_{3,0,1}$ + 李群）

### 3.1 Plane-Based 3D PGA $\mathbb{R}_{3,0,1}$ 规范
- **度规签名**：4 个生成元满足 $e_0^2 = 0,\; e_1^2 = e_2^2 = e_3^2 = +1,\; e_i e_j = -e_j e_i\ (i \neq j)$。
- **规范基底顺序与几何语义**（16 维多向量按 grade 分组）：
  - **Grade 0（标量）**：$1$
  - **Grade 1（平面）**：$(e_0, e_1, e_2, e_3)$。平面 $ax+by+cz+d=0 \leftrightarrow d e_0 + a e_1 + b e_2 + c e_3$；无穷远平面为 $e_0$。
  - **Grade 2（直线/Plücker 二向量）**：欧氏方向部 $(e_{23}, e_{31}, e_{12})$ 与理想力矩部 $(e_{01}, e_{02}, e_{03})$。其中 $e_{31} = -e_{13}$，满足 $e_{23}^2 = e_{31}^2 = e_{12}^2 = -1,\; e_{0i}^2 = 0$。
  - **Grade 3（点/三向量）**：$(e_{032}, e_{013}, e_{021}, e_{123})$。齐次点 $(x,y,z,w) \leftrightarrow w e_{123} + x e_{032} + y e_{013} + z e_{021}$；$w=0$ 为无穷远点（纯方向）。
  - **Grade 4（伪标量）**：$I = e_{0123}$，满足 $I^2 = 0$。
- **Poincaré 对偶（Hodge 补）**：因 $I$ 不可逆，定义右补 $x^\star$ 满足基底等式 $x \wedge x^\star = e_{0123}$：
  $$e_0^\star = e_{123},\quad e_1^\star = e_{032},\quad e_2^\star = e_{013},\quad e_3^\star = e_{021},\quad e_{01}^\star = e_{23},\quad e_{02}^\star = e_{31},\quad e_{03}^\star = e_{12}$$
  逆对偶 $x^{-\star} = (-1)^{k(4-k)} x^\star$（偶阶为 $+x^\star$，奇阶为 $-x^\star$）。
- **核心乘积**：
  - **外积 / 交（Meet）**：$a \wedge b$（两平面交于直线，线面交于点）。
  - **回归积 / 并（Join）**：$a \vee b := (a^{-\star} \wedge b^{-\star})^\star$（两点连线，点线定面）。
  - **反转（Reversion）**：$\tilde{a}$ 按 grade 0..4 乘以符号 $(+, +, -, -, +)$。
  - **三明治积（Motor 主动变换）**：对任意元素 $X \in \{\text{Plane}, \text{Line}, \text{Point}\}$ 统一为 $X' = M X \tilde{M}$（偶 versor 无 grade 奇偶符号翻转）。奇 versor（反射平面或 Flector）使用 grade involution $\hat{X} = (-1)^k X$：$X' = R \hat{X} R^{-1} = (-1)^k R X R^{-1}$——平面/点取负号，**直线取正号**，保持外同态 $(R\cdot a)\wedge(R\cdot b) = R\cdot(a\wedge b)$。非单位反射面 $R^{-1} = R / R^2$；一般 Flector（grade 1+3）$F^{-1} = \tilde{F}/(F\tilde{F}) \neq F$。
  - **直线与旋量的类型边界**：`Line` 是简单二向量，强制 Plücker/Klein 约束 $d\cdot m = 0$；一般二向量（$d\cdot m \neq 0$，如螺旋副）用独立类型 `Bivector`/`Screw` 表示。
  - **$\mathfrak{se}(3)$ 与 PGA 二向量的双射**：$\xi = [v;\ \omega] \leftrightarrow B = -\tfrac{1}{2}(v_x e_{01} + v_y e_{02} + v_z e_{03} + \omega_x e_{23} + \omega_y e_{31} + \omega_z e_{12})$，$M = \exp(B)$。

### 3.2 Motor 布局、Study 条件与双倍覆盖
- **8 分量 SIMD 布局**（偶子代数 $\mathbb{R}^+_{3,0,1}$）：
  ```rust
  #[repr(C)] // M1 不做过对齐；SIMD 阶段对齐下沉到 S::Lane4（f32: align(16), f64: align(32)）
  pub struct Motor<S: Scalar> {
      /// Euclidean rotor lane: [s, e23, e31, e12] (quaternion (w, i, j, k) = (s, -e23, -e31, -e12))
      pub p1: [S; 4],
      /// Ideal / dual lane:    [e0123, e01, e02, e03]
      pub p2: [S; 4],
  }
  ```
- **Study 条件（流形约束）**：有效刚体 Motor 必须满足 $M\tilde{M} = 1$，展开为两条代数约束：
  $$\begin{cases} n_1^2 := s^2 + e_{23}^2 + e_{31}^2 + e_{12}^2 = 1 & (\text{Grade 0 单位模长}) \\ \beta := s\,e_{0123} - e_{23}\,e_{01} - e_{31}\,e_{02} - e_{12}\,e_{03} = 0 & (\text{Grade 4 伪纯量正交约束}) \end{cases}$$
- **闭式流形归一化（无三角函数）**：因 $e_{0123}^2=0$，$(M\tilde{M})^{-1/2} = n_1^{-1}(1 - (\beta / n_1^2) e_{0123})$ 精确成立。设 $r = n_1^{-1},\; \alpha = \beta r^2$，则
  $$p_1' = r\,p_1,\qquad p_2' = r\big(p_2 - \alpha\,[s,\; -e_{23},\; -e_{31},\; -e_{12}]\big)$$
  单次 `rsqrt` + FMA 即可同时消除数值漂移导致的尺度偏移与非零 $e_{0123}$ 残差。
- **双倍覆盖 $M \sim -M$ 处理**：$M$ 与 $-M$ 表示同一刚体位姿。约定：
  - `log()` 与测地距离强制规范到正半球：仅当严格 $s < 0$ 时取 $-M$；仅在精确 $s = 0$ 时按 $e_{23}, e_{31}, e_{12}$ 字典序取首个非零分量为正（不使用 $|s|<\epsilon$ 区间，避免产出 $\theta > \pi$）；`f32` 若用硬件 `rsqrt` 必须补 1 步 Newton–Raphson；
  - 提供 `Motor::align_hemisphere(self, reference: Self) -> Self`（当 $\langle p_1, p_1^{\text{ref}} \rangle < 0$ 时取 $-M$），保证插值、样条控制点与滤波序列沿最短测地路径连续。

### 3.3 $\mathrm{Sim}(3)$ 与刚体 PGA 的边界与协同
- **边界决策**：不在 $\mathbb{R}_{3,0,1}$ 中强行塞入非等距缩放，也不为此引入 32 维共形几何代数 $\mathbb{R}_{4,1}$。
- **协同表示**：`Sim3<S>` 定义为半直积 $(\mathbb{R}_{>0} \times \mathrm{SO}(3)) \ltimes \mathbb{R}^3$，内部以 `(rotor: Rotor<S>, translation: [S; 3], scale: S)`（保证 $s > 0$，李代数切空间用对数尺度 $\sigma = \ln s$）存储：
  - 刚体变换优先使用 `Motor<S>`（兼具 PGA 几何操作与 $\mathrm{SE}(3)$ 李群语义，提供 `type SE3<S> = Motor<S>` 或零成本 newtype）；
  - `From<SE3<S>> for Sim3<S>` 嵌入（$s=1$）需从 Motor 提取平移 $t = 2 p_2 \tilde{p}_1$（约 24 FLOPs，**不是零开销**）；`Sim3::project_se3()` 剥离尺度退回刚体。
  - **作用顺序（不可交换）**：$T(X) = M \circ S_s(X)$，**先缩放、后施刚体 Motor**，即 $p \mapsto sRp + t$。缩放部分：点 $(sx, sy, sz, w)$；平面 $(s d, a, b, c)$；直线方向 $d$ 不变、力矩 $m \mapsto s m$（螺距同步缩放 $s$ 倍）；然后再套 $M(\cdot)\tilde{M}$。
  - **有效尺度域**：`f64` 支持 $s \in [10^{-6}, 10^{6}]$；`f32` 仅保证 $s \in [10^{-3}, 10^{3}]$。

### 3.4 无奇点 $\exp/\log$ 与左/右雅可比
统一李代数切向量顺序：**平移在前、旋转在后、尺度在末**，即 $\mathfrak{so}(3): \omega \in \mathbb{R}^3$，$\mathfrak{se}(3): \xi = [v;\ \omega] \in \mathbb{R}^6$，$\mathfrak{sim}(3): \zeta = [v;\ \omega;\ \sigma] \in \mathbb{R}^7$。

```rust
pub trait LieGroup: Sized + Copy {
    type Scalar: Scalar;
    type Tangent;          // [S; 3] | [S; 6] | [S; 7]
    type AdjointMatrix;    // [[S; D]; D]
    const DOF: usize;

    fn identity() -> Self;
    fn compose(&self, rhs: &Self) -> Self;
    fn inverse(&self) -> Self;
    fn exp(xi: &Self::Tangent) -> Self;
    fn log(&self) -> Self::Tangent;
    fn adjoint(&self) -> Self::AdjointMatrix;
    fn left_jacobian(xi: &Self::Tangent) -> Self::AdjointMatrix;
    fn left_jacobian_inv(xi: &Self::Tangent) -> Self::AdjointMatrix;
    fn right_jacobian(xi: &Self::Tangent) -> Self::AdjointMatrix;     // = J_l(-xi)
    fn right_jacobian_inv(xi: &Self::Tangent) -> Self::AdjointMatrix; // = J_l^{-1}(-xi)
}
```

- **$\theta \to 0$ 泰勒分支**：设 $\theta = \|\omega\|_2$。阈值**按公式阶次分级**，并以实测相对误差曲线定稿（测试里固化）：
  - $\sin\theta/\theta$ 等 $\theta^1$ 级：`f64` $10^{-4}$ / `f32` $10^{-2}$；
  - $\frac{1-\cos\theta}{\theta^2}$、$\frac{\theta-\sin\theta}{\theta^3}$ 等 $\theta^2/\theta^3$ 级：`f64` $10^{-4}$ / `f32` $10^{-2}$，且 $1-\cos\theta$ 一律写成 $2\sin^2(\theta/2)$；
  - $\gamma(\theta)$ 与 Barfoot $Q(v,\omega)$（含 $\theta^5$ 分母）：`f64` $10^{-2}$ / `f32` $10^{-1}$，展开至 $O(\theta^6)$。
  - 使用偶次 Horner 泰勒展开替代 $0/0$ 比值：
    $$\frac{\sin\theta}{\theta} \approx 1 - \frac{\theta^2}{6} + \frac{\theta^4}{120},\quad \frac{1-\cos\theta}{\theta^2} \approx \frac{1}{2} - \frac{\theta^2}{24} + \frac{\theta^4}{720},\quad \frac{\theta-\sin\theta}{\theta^3} \approx \frac{1}{6} - \frac{\theta^2}{120} + \frac{\theta^4}{5040}$$
    $$J_l^{-1}(\omega) = I - \frac{1}{2}[\omega]_\times + \gamma(\theta)[\omega]_\times^2,\quad \gamma(\theta) = \frac{1}{\theta^2}\Big(1 - \frac{\theta}{2}\cot\frac{\theta}{2}\Big) \approx \frac{1}{12} + \frac{\theta^2}{720} + \frac{\theta^4}{30240}$$
- **$\theta \to \pi$ 稳定分支**：
  - `SO3::log` 永远经由单位转子/四元数 $(w, \mathbf{u})$（规范化 $w \ge 0$）计算 $\theta = 2\,\operatorname{atan2}(\|\mathbf{u}\|, w) \in [0, \pi]$，避免 $\arccos(w)$ 在 $w\to \pm 1$ 处的半精度损失；在 $\theta = \pi$ ($w=0$) 处 $\|\mathbf{u}\|=1$，轴向量 $\mathbf{u}/\|\mathbf{u}\|$ 保持满机器精度。若从旋转矩阵进入，先经 Shepperd 算法转四元数。
  - $J_l^{-1}(\omega)$ 在 $\theta \to \pi$ 时存在真实切空间奇点（$\cot(\theta/2)$ 仅在 $\theta \to 2\pi$ 发散；$\theta = \pi$ 处 $\gamma(\pi) = 1/\pi^2$ 光滑）。`left_jacobian_inv` 定义域为 $\|\omega\| < 2\pi - \varepsilon$，超域在 debug 下断言、文档明示。**禁止对 $\omega$ 做模 $2\pi$ 折叠**：$V(\omega)$ 不是 $2\pi$ 周期函数，折叠会改变 $\mathrm{SE}(3)$ 的平移分量与 $Q(v,\omega)$。
- **$\mathrm{SE}(3)$ 与 $\mathrm{Sim}(3)$ 雅可比**：
  - $\mathrm{SE}(3)$ 指数映射 $t = V(\omega) v$（$V(\omega) \equiv J_l^{\mathrm{SO}(3)}(\omega)$），对数映射 $v = V^{-1}(\omega) t$；$6\times 6$ 左雅可比为块上三角 $\begin{bmatrix} J_l(\omega) & Q(v,\omega) \\ 0 & J_l(\omega) \end{bmatrix}$，其中 $Q(v,\omega)$ 按 Barfoot 闭式五项和计算，小角用泰勒级数展开至 $O(\theta^4)$。
  - $\mathrm{Sim}(3)$ 指数映射 $t = W(\sigma,\omega) v$，在 $|\sigma| < \varepsilon$ 与 $\theta < \varepsilon$ 的四个象限分支中统一用双变量级数（M1 只交付 `Sim3` 的群运算、`exp/log`、`Ad` 与 $\boxplus/\boxminus$；$7\times 7$ 解析 $J_l/J_l^{-1}$ 推迟，先用数值方法验证再闭式化）（如 $\frac{e^\sigma - 1}{\sigma} \approx 1 + \frac{\sigma}{2} + \frac{\sigma^2}{6} + \frac{\sigma^3}{24}$）避免 $\sigma \to 0$ 除零。

### 3.5 ML 连续旋转接口（`Rot6D` / `Rot9D`）
针对神经网络回归 3D 旋转时的拓扑不连续问题，提供带解析 VJP（Vector-Jacobian Product）的投影算子：
- **`Rot6D`（Gram-Schmidt 正交化）**：输入 $A = [a_1, a_2] \in \mathbb{R}^{3\times 2}$：
  $$b_1 = \frac{a_1}{\|a_1\|},\quad u_2 = a_2 - (b_1^\top a_2) b_1,\quad b_2 = \frac{u_2}{\|u_2\|},\quad b_3 = b_1 \times b_2,\quad R = [b_1, b_2, b_3]$$
  **退化保护**：当 $\|a_1\| < \epsilon$ 取 $e_1$；当 $\|u_2\| < \epsilon$（共线）选取与 $b_1$ 最不平行的坐标轴构造正交基；VJP 中对分母采用 $\max(\|u\|, \epsilon)$ 钳位防 NaN 梯度。
- **`Rot9D`（SVD 极分解投影至 $\mathrm{SO}(3)$）**：输入 $M \in \mathbb{R}^{3\times 3}$，计算特化 $3\times 3$ SVD $M = U \Sigma V^\top$（$\sigma_1 \ge \sigma_2 \ge \sigma_3 \ge 0$），取 $d = \operatorname{sign}(\det(U V^\top)) \in \{+1, -1\}$，强制修正反射：
  $$R = U \operatorname{diag}(1, 1, d) V^\top \in \mathrm{SO}(3)$$
  **解析反向传播**：设上游梯度 $G = \partial \mathcal{L}/\partial R$，令 $S = R^\top M$（对称；$d=-1$ 时第三个特征值 $d\sigma_3 \le 0$，不是半正定），反对称残差 $K = \frac{1}{2}(R^\top G - G^\top R)$，在 $V$ 基下解 Sylvester 方程 $\tilde{\Sigma}\Omega + \Omega\tilde{\Sigma} = 2 V^\top K V$（其中 $\tilde{\Sigma}=\operatorname{diag}(\sigma_1,\sigma_2,d\sigma_3)$，分量 $\Omega_{ij} = \frac{2(V^\top K V)_{ij}}{\tilde{\sigma}_i + \tilde{\sigma}_j}$），最终 $\partial\mathcal{L}/\partial M = R V \Omega V^\top$；分母统一用连续钳位 $1/\max(\tilde{\sigma}_i + \tilde{\sigma}_j, \epsilon)$（不用分段 Tikhonov，避免 $\delta=\epsilon$ 处 2 倍阶跃），对角 $\Omega_{ii} \equiv 0$ 显式跳过；割迹 $\sigma_2=\sigma_3, d=-1$（如 $M=-I$）与 $M=0$ 处的零梯度死区在文档明示。$3\times 3$ SVD 必须直接作用于 $M$（单边/双边 Jacobi），**禁止**走 $M^\top M$ 特征分解（会让 $\sigma_3$ 精度减半）。

---

## 4. Layer 2：编译期坐标系安全（`liebe-frames`）

### 4.1 零成本静态坐标系类型系统
所有空间原语通过 `PhantomData<F>` 携带坐标系标签，标记为 `#[repr(transparent)]`，编译后内存布局与 `liebe-core` 裸类型完全一致，零运行时开销。

```rust
pub trait Frame: Copy + 'static {}

#[macro_export]
macro_rules! define_frame {
    ($($name:ident),* $(,)?) => { $(#[derive(Copy, Clone, Debug, Default)] pub struct $name; impl Frame for $name {})* };
}

#[repr(transparent)] pub struct Point<F: Frame, S: Scalar = f64>(core::Point<S>, PhantomData<F>);
#[repr(transparent)] pub struct Line<F: Frame, S: Scalar = f64>(core::Line<S>, PhantomData<F>);
#[repr(transparent)] pub struct Plane<F: Frame, S: Scalar = f64>(core::Plane<S>, PhantomData<F>);

/// 将坐标从源系 `Src` 变换到目标系 `Dst` 的主动映射: p_Dst = T_{Dst <- Src} * p_Src
#[repr(transparent)]
pub struct Transform<Src: Frame, Dst: Frame, G: LieGroup = SE3<f64>>(G, PhantomData<(Src, Dst)>);
```

- **显式主动语义约定**：`Transform<A, B, G>` 统一表示“把 `A` 系下的几何量表达到 `B` 系下”（等价于常见记号 ${}^B T_A$），彻底杜绝主动/被动混淆。
- **编译期代数约束**：
  - 变换作用：`Transform<Src, Dst, G> * Point<Src, S> -> Point<Dst, S>`（`Line` / `Plane` 同理；对 `Twist<Src>` 通过伴随矩阵 $\operatorname{Ad}_G$ 作用）；
  - 链式复合：`Transform<B, C, G> * Transform<A, B, G> -> Transform<A, C, G>`，并提供符合阅读顺序的 `t_ab.then(t_bc) -> Transform<A, C, G>`；
  - 求逆：`Transform<Src, Dst, G>::inverse() -> Transform<Dst, Src, G>`；
  - 异系加减/点乘/交并操作在编译期直接报错。

### 4.2 运行时动态 Frame 逃生舱（`dyn-frame`）
针对 URDF/TF 树、外部场景图或运行时动态增删传感器的场景，提供显式降级通道：
- 定义统一标记类型 `pub struct DynFrame;` 与轻量句柄 `pub struct FrameId(pub u32);`；
- 动态封装 `Framed<T> { pub frame: FrameId, pub value: T }` 与 `DynTransform<G> { pub src: FrameId, pub dst: FrameId, pub value: G }`；
- 运算返回 `Result<_, FrameMismatchError>`（检查 `tf.src == obj.frame` 与复合链 `lhs.src == rhs.dst`），同时提供 `FrameTree<G>` 支持 $O(\text{depth})$ 路径复合与缓存；
- 静动态互转：`point.into_dyn(id)` 无损降级，`framed.try_into_static::<World>(expected_id)` 经单次 ID 校验后恢复编译期零开销保障。

---

## 5. Layer 3：连续时间李群 B 样条（`liebe-spline`）

### 5.1 累积三次 $C^2$ 李群 B 样条定义
对 $G \in \{\mathrm{SO}(3), \mathrm{SE}(3), \mathrm{Sim}(3)\}$，给定均匀步长 $\Delta t$（非均匀版本通过 Cox–de Boor 递推生成段局部混合矩阵 $C_i$），第 $i$ 段 $t \in [t_i, t_{i+1})$ 归一化参数 $u = (t - t_i)/\Delta t \in [0, 1]$，依赖 4 个局部控制点 $T_i, T_{i+1}, T_{i+2}, T_{i+3} \in G$：
1. **相对切向量**：$\Omega_j = \log(T_{i+j-1}^{-1} T_{i+j}) \in \mathfrak{g}\ (j=1,2,3)$（若 $G$ 为双倍覆盖 Motor，预先执行半球对齐）；
2. **累积基函数**：$\tilde{\mathbf{B}}(u) = [\tilde{B}_0, \tilde{B}_1, \tilde{B}_2, \tilde{B}_3]^\top = C [1, u, u^2, u^3]^\top$，其中均匀三次累积矩阵为：
   $$C = \frac{1}{6}\begin{bmatrix} 6 & 0 & 0 & 0 \\ 5 & 3 & -3 & 1 \\ 1 & 3 & 3 & -2 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$
3. **位姿求值**：
   $$T(u) = T_i \cdot A_1(u) \cdot A_2(u) \cdot A_3(u),\qquad A_j(u) := \exp\big(\tilde{B}_j(u)\,\Omega_j\big)$$
- **$\mathrm{SE}(3)$ 耦合与解耦双模式**：默认提供**耦合 `Se3Spline`**（螺旋线插值，刚体几何紧凑）与**解耦 `SplitSe3Spline`（$\mathrm{SO}(3)$ 累积样条 $\times \mathbb{R}^3$ 经典 B 样条）**——后者在惯性导航/VIO 中避免线加速度与角速度虚假耦合，且线加速度求值退化为纯线性组合。

### 5.2 解析速度、加速度与控制点雅可比
因 $\Omega_j$ 与时间无关，$\frac{d}{dt}\exp(\tilde{B}_j\Omega_j) = A_j (\eta_j)^\wedge$ 精确成立，其中 $\eta_j = \frac{\dot{\tilde{B}}_j(u)}{\Delta t}\Omega_j,\; \dot{\eta}_j = \frac{\ddot{\tilde{B}}_j(u)}{\Delta t^2}\Omega_j$。机体系速度 $\xi_b = (T^{-1}\dot{T})^\vee$ 与加速度 $\dot{\xi}_b$ 通过 3 步伴随递推在 $O(1)$ 内精确求得（初值 $\xi^{(0)} = \dot{\xi}^{(0)} = 0$）：
$$\xi^{(j)} = \operatorname{Ad}_{A_j^{-1}}\xi^{(j-1)} + \eta_j,\qquad \dot{\xi}^{(j)} = \operatorname{Ad}_{A_j^{-1}}\dot{\xi}^{(j-1)} + \dot{\eta}_j + \operatorname{ad}_{\xi^{(j)}}\eta_j \quad (j=1,2,3)$$
- **控制点雅可比**：在右扰动约定 $T \mapsto T\exp(\delta)$ 下，令后缀伴随 $P_3 = I,\; P_2 = \operatorname{Ad}_{A_3^{-1}},\; P_1 = \operatorname{Ad}_{(A_2 A_3)^{-1}},\; P_0 = \operatorname{Ad}_{(A_1 A_2 A_3)^{-1}}$，并设 $D_j = \tilde{B}_j(u)\, P_j J_r(\tilde{B}_j\Omega_j)$，则对 4 个局部控制点扰动 $\delta_k$（$k=0..3$）的解析雅可比为：
  $$\frac{\partial T}{\partial \delta_0} = P_0 - D_1 J_l^{-1}(\Omega_1),\quad \frac{\partial T}{\partial \delta_j} = D_j J_r^{-1}(\Omega_j) - D_{j+1} J_l^{-1}(\Omega_{j+1})\ (j=1,2),\quad \frac{\partial T}{\partial \delta_3} = D_3 J_r^{-1}(\Omega_3)$$

### 5.3 异步轨迹拟合 API
```rust
pub struct SplineFitter<G: LieGroup> { /* knots, dt, observations, regularizers */ }
impl<G: LieGroup> SplineFitter<G> {
    pub fn add_pose_obs(&mut self, t: G::Scalar, pose: G, info_sqrt: Information<G>);
    pub fn add_velocity_obs(&mut self, t: G::Scalar, body_vel: G::Tangent, info_sqrt: Information<G>);
    pub fn add_accel_obs(&mut self, t: G::Scalar, body_acc: G::Tangent, info_sqrt: Information<G>); // 李代数 \dot{\xi}_b，不是 IMU 比力
    pub fn set_smoothness_weight(&mut self, accel_weight: G::Scalar); // 离散化 \int ||\dot{\xi}_b||^2 dt（jerk 项推迟）
    pub fn solve(&mut self, config: &LmConfig<G::Scalar>) -> Result<CubicLieSpline<G>, OptimError>;
}
```
- `SplineFitter` 位于 `liebe-optim`（Layer 4），不在 `liebe-spline`。
- `add_pose_obs` 采用右不变残差 $r = \log(T_{\text{obs}}^{-1} T(t))$，雅可比左乘 $J_r^{-1}(r)$，`info_sqrt` 定义在 $T(t)$ 的机体系切空间。
- **IMU 比力不等于 $\dot{\xi}_b$**：$\dot{\xi}_b$ 的线分量是 $R^\top\ddot{p} - \omega_b\times v_b$，而加速度计测 $R^\top(\ddot{p}-g)$。`SplitSe3Spline` 额外提供 `linear_accel_world()` 与 `proper_accel_body(gravity)`。
- M2 只做均匀 $\Delta t$；非均匀（Cox–de Boor）与端点 phantom knots 推迟。

由于三次 B 样条具备局部支集（每条观测仅关联连续 4 个控制点），其正规方程 $H = J^\top W J$ 天然呈严格块带状稀疏结构（带宽 $3 \times \mathrm{DOF}$），直接交由 Layer 4 稀疏 Cholesky 在 $O(N \cdot \mathrm{DOF}^3)$ 内求解。

---

## 6. Layer 4：流形优化器与旋量运动学（`liebe-optim` & `liebe-kinematics`）

### 6.1 通用流形与解耦非线性最小二乘优化器（`liebe-optim`）
- **核心 `Manifold` Trait**：
  ```rust
  pub trait Manifold: Clone {
      type Scalar: Scalar;
      const TANGENT_DIM: usize;
      /// 流形局部回缩 (Retraction): x \boxplus \delta \in M
      fn boxplus(&self, delta: &[Self::Scalar]) -> Self;
      /// 局部逆映射 (Inverse Retraction): x \boxminus y \in R^d，满足 y \boxplus (x \boxminus y) == x
      fn boxminus(&self, other: &Self, out: &mut [Self::Scalar]);
  }
  ```
  （修订：内层改为定长关联类型 `type Tangent: AsRef<[S]> + AsMut<[S]>`，仅在问题装配边界做切片视图并 `debug_assert_eq!` 长度；异构变量按类型分桶存储，不用 `Box<dyn Any>`。$S^2$ 局部基用 Frisvad/Duff 构造并处理 $x=-e_3$ 与对径点。逆深度用 `ProductManifold<S2, PositiveScalar>`，$\rho \boxplus \delta = \rho e^{\delta}$，重投影因子不进核心库。）
  内置实现：欧氏空间 `[S; N]`、$\mathrm{SO}(3)$、$\mathrm{SE}(3)$（右扰动 $T\exp(\delta)$）、$\mathrm{Sim}(3)$、单位球面 $S^2$（2 维切空间）、**逆深度路标 `InverseDepth`**（单位视线 $u \in S^2$ + 对数正逆深度 $\ln\rho$，其中 $\rho = 1/z > 0$，保证 $z > 0$ 且远景重投影误差近似线性，天然规避 $z \to 0$ 除零）以及泛型乘积流形 `ProductManifold<A, B>`。
- **全局可证明最优初始化（`global-init` 可选特性）**：针对位姿图 / 多窗旋转平均易陷入非凸局部极小或 $180^\circ$ 翻转的问题，提供两级初始化器（完全复用本库流形引擎与 `faer` 稀疏求解器，不引入重型外部通用 SDP 求解器）：
  - **Chordal Initialization**：求解放松后的线性最小二乘并通过 `Rot9D` 极分解投影回 $\mathrm{SO}(3)$，毫秒级消除大多数粗初值翻转；
  - **Shonan Rotation Averaging（Riemannian Staircase）**：将 $\mathrm{SO}(3)$ 旋转平均问题逐级升维至高维 Stiefel / $\mathrm{SO}(p)$（$p = 4, 5, \dots$）流形求解凸半定松弛（SDP），检验对偶证书矩阵最小特征值 $\lambda_{\min} \ge -\epsilon$ 验证全局最优性后再降维投影回 $\mathrm{SO}(3)$。
- **优化器架构**：
  - **问题建模**：`Factor` trait 计算残差 $r(x) \in \mathbb{R}^m$ 与各关联变量块的稀疏雅可比 $J_k \in \mathbb{R}^{m \times d_k}$；提供测试期自动中心差分雅可比校验器。
  - **算法引擎**：支持 Gauss-Newton (GN) 与 Levenberg-Marquardt (LM)，采用 Nielsen 平滑阻尼更新策略（按增益比 $\rho = \frac{F(x)-F(x\boxplus\delta)}{L(0)-L(\delta)}$ 自适应调整 $\lambda$，支持对角缩放 $H + \lambda \operatorname{diag}(H)$ 与状态回滚）。
  - **鲁棒核函数**：`Squared`、`Huber(k)`、`Cauchy(k)`、`Tukey(k)`、`GemanMcClure(k)`、`Welsch(k)`；默认 IRLS 重加权，（MVP 不做 Triggs 二阶校正；若以后加入，必须像 Ceres 一样钳位 $1 + 2s\rho''/\rho' \ge \epsilon > 0$，并在 CSC 中保留显式 0 结构元以维持符号分解缓存）。
  - **稀疏求解器解耦**：定义 `pub trait SparseLinearSolver<S: Scalar>`，接收上三角 CSC 格式 $H$ 与右端项 $-J^\top W r$。默认 `FaerSparseLdlt` 后端基于 `faer` 实现 **AMD 降填充排序 + 跨 LM 迭代复用符号分解（Symbolic Factorization Caching）**；当矩阵病态/半正定时增大 LM 阻尼（MVP 不做 QR 回退与 Schur 补，`Problem` 仅预留 `VarGroup` 标签）。`faer` 严格锁版本并完全隔离在 `SparseLinearSolver` 之后。

### 6.2 旋量运动学与几何雅可比（`liebe-kinematics`）
基于指数积公式（Product of Exponentials, PoE），摆脱 DH 参数奇异性与建系歧义：
- **旋量轴表示**：关节旋量 $\mathcal{S}_i = [v_i;\ \omega_i] \in \mathfrak{se}(3)$ 与 `liebe-core` 切向量顺序一致：
  - 转动副（Revolute）：$\|\omega_i\|=1,\; v_i = -\omega_i \times q_i$（直接同构于单位 PGA 直线 $L_i$）；
  - 移动副（Prismatic）：$\omega_i = 0,\; \|v_i\|=1$；
  - 螺旋副（Helical）：$v_i = -\omega_i \times q_i + h\omega_i$（螺距 $h$）。
- **正运动学与解析几何雅可比**：
  给定零位构型 $M \in \mathrm{SE}(3)$ 与关节角 $q \in \mathbb{R}^n$，空间系 PoE 为 $T(q) = \big(\prod_{i=1}^n \exp([\mathcal{S}_i] q_i)\big) M$。在一次前向扫描中同步累加前缀位姿 $T_{i-1} = \prod_{k=1}^{i-1}\exp([\mathcal{S}_k]q_k)$，直接输出空间几何雅可比 $J_s(q) \in \mathbb{R}^{6\times n}$ 与末端体雅可比 $J_b(q)$：
  $$J_{s,i}(q) = \operatorname{Ad}_{T_{i-1}} \mathcal{S}_i,\qquad J_b(q) = \operatorname{Ad}_{T(q)^{-1}} J_s(q)$$
- **逆运动学（IK）与奇异处理**：
  - 实时局部 IK：带选择性奇异值阻尼的阻尼最小二乘（DLS）$\Delta q = J_b^\top (J_b J_b^\top + \Lambda)^{-1} \log(T(q)^{-1} T_{\text{target}})$，$\Lambda = \operatorname{diag}(\lambda_v^2 I_3, \lambda_\omega^2 I_3)$ 按量纲分开阻尼；支持零空间二级任务投影 $(I - J_b^\dagger J_b)\dot{q}_0$；可操作度对 $n<6$ 用 $\sqrt{\det(J_b^\top J_b)}$ 或 $\sigma_{\min}$；
  - 带关节限位/多目标/碰撞势场 IK：通过 `optim-ik` 特性直接降级为 `liebe-optim` 流形 LM 问题求解。

---

## 7. 数值精度、SIMD 布局与 PyO3/PyTorch 互操作

### 7.1 数值精度与流形漂移治理
- **双精度分级策略**：
  - `f64` 为优化器、长时域样条拟合与深层运动学链的默认标量（$\text{STUDY\_TOL} = 10^{-11}$，小角阈值见 §3.4 分级表）；
  - `f32` 面向实时渲染、点云批处理与神经网络前向/反向推理（$\text{STUDY\_TOL} = 10^{-5}$）。
- **无分支热路径 + 显式重投影**：`Motor::compose` 等高频内核**不隐式**每次执行归一化，保持无分支流水线；在 `debug_assertions` 模式下断言 $|n_1 - 1| < \text{tol}$ 且 $|\beta| < \text{tol}$，并提供极低开销的 `Motor::renormalize()` 供迭代步末或每 $K$ 次复合后调用。
- **边界防御**：不可信外部输入（如原始 $3\times 3$ 矩阵、用户文件）一律经 `try_from_*` 校验或显式投影（`Rot9D` / Motor 归一化），拒绝将静默 `NaN` 传播至求解器内部。

### 7.2 SIMD 内存布局与批处理架构
- **单例 AoS 布局（`#[repr(C, align(16))]`）**：
  - （M3）`Point<f32>` / `Plane<f32>` 占 1 条 128-bit lane（`[f32; 4]`），`Line<f32>` 与 `Motor<f32>` 各占 2 条 lane。对齐通过 `S::Lane4` 关联类型下沉（`f32`: `align(16)`，`f64`: `align(32)`），不能在泛型结构体上写死 `align(16)`。M1 先写无分支标量代码，确认热点后再上 SIMD。
- **批处理 SoA 布局（`MotorBatch` / `PointBatch`）**：
  - 面向点云批量变换、万级位姿样条求值与 ML mini-batch（`[B, ...]`），内部采用 8-wide (`f32x8`) / 4-wide (`f64x4`) 列主序分块（AoSoA），经 `pulp` / `wide` 实现运行期 AVX2/FMA/NEON 自动分派与标量回退，消除跨 lane shuffle 开销。

### 7.3 PyO3 / NumPy / PyTorch 零拷贝互操作（`liebe-py`）
- **构建与分发**：基于 `PyO3` + `maturin` 生成 `abi3` 兼容 wheel，不静态链接 `libtorch` C++ ABI，彻底避免 PyTorch 版本锁定问题。
- **零拷贝内存桥接**：
  - **NumPy**：通过 `rust-numpy` 借用 C-contiguous `[..., 8]`（Motor）、`[..., 4]`（Point/Plane/Quat）、`[..., 6]`（Twist/Line）内存，FFI 入口一律按 `&[S]` 接收并用未对齐加载；**严禁**把外部缓冲区强转为过对齐结构体切片；非连续张量先 `.contiguous()`；
  - **PyTorch**：通过标准 **DLPack 协议**（`__dlpack__` / `torch.utils.dlpack`）实现 CPU 张量零拷贝互转；必须校验 `device_type == kDLCPU`，用 RAII 守卫保证 panic 时也调用 `deleter`。`gradcheck` 前须明确 `Motor` 在环境空间 $\mathbb{R}^8$ 上的 VJP 语义（含归一化投影的链式法则）。
- **GIL 释放与并行化**：所有批量算子（`compose_batch`, `exp_batch`, `log_batch`, `rot6d_to_mat`, `rot9d_to_mat`, `spline_eval_batch`, `optimize`）通过 `py.allow_threads` 释放 GIL，并按数据规模自动启用 `rayon` 多核并行。
- **PyTorch Autograd 桥接**：Python 薄封装层为 `exp` / `log` / `compose` / `rot6d` / `rot9d` / `spline_eval` 提供 `torch.autograd.Function` 子类，前向与反向均直接调用 Rust 解析雅可比 / VJP 内核，无需拆解为 Python 逐元素算子即可端到端反传梯度。

---

## 8. 双轨验证体系（Lean 4 公式核对 + 数值矩阵）与 M1–M4 路线图

采用 **“符号形式化 + 浮点数值化”双轨验证**：Lean 4 锁死数学公式本身 100% 无符号/代数错，Rust `proptest` + 差分测试锁死 IEEE-754 浮点实现与边界稳定性。

### 8.1 Track A：Lean 4 形式化公式核对层（`proofs/`）
以独立 `proofs/` Lean 4 工程作为公式单一真值源（`lake build` 为 CI 门禁，修改任何核心数学约定前必须先过定理证明）：

| 核对层级 | 覆盖公式清单 | Lean 4 证明策略与目标 |
| :--- | :--- | :--- |
| **Tier 1：纯代数恒等式**（`ring` / `field_simp` 全自动） | 3D PGA $\mathbb{R}_{3,0,1}$ 16 维几何积/外积/回归积；Poincaré 对偶 $x\wedge x^\star = e_{0123}$；奇/偶 versor 三明治积外同态；`Motor` Study 条件 $M\tilde{M}=1$ 与闭式归一化；`Sim(3)` 群作用结合律与外同态；`Rot6D` 正交性 $R^\top R=I, \det R=1$；三次累积 B 样条 $C^2$ 端点连续性 | 零外部重依赖即可快速证明，**从根源杜绝手推导写反负号、漏 grade 奇偶符号或弄反不可交换作用顺序** |
| **Tier 2：符号变分与公理化微分** | B 样条机体系速度/加速度伴随递推；4 控制点解析雅可比；`Rot9D` 反向传播 Sylvester 方程 $\tilde{\Sigma}\Omega+\Omega\tilde{\Sigma}=2V^\top K V$；$J_l(\omega)J_l^{-1}(\omega)=I$ 与伴随同态 $\operatorname{Ad}_{g_1 g_2}=\operatorname{Ad}_{g_1}\operatorname{Ad}_{g_2}$ | 引入最小公理化微分规则（如 $\frac{d}{dt}\exp(\alpha\Omega)=\exp(\alpha\Omega)(\dot\alpha\Omega)^\wedge$、$d(R^\top R)=0$），避免陷入重型实分析细节，纯符号锁死雅可比与 VJP 公式 |
| **可选演进：Verified Codegen** | 8 分量 `Motor` 乘法、三明治积与闭式归一化的展开表达式 | 在 Lean 4 中证明展开式等价于抽象 Clifford 乘积后导出 Rust 内核源码，消除几十项标量展开的手抄错误 |

> **边界声明**：不将 IEEE-754 浮点舍入、$\theta\to 0/\pi$ 泰勒截断误差界、$3\times 3$ SVD 迭代收敛或稀疏 LDLᵀ 数值分解强行塞入 Lean 4——此类数值属性由 Track B 高效覆盖。

### 8.2 Track B：数学不变量数值验证矩阵（`tests/`）
结合确定性极值用例与 `proptest` 属性测试，对每个浮点内核算子建立 CI 强制门禁：

| 验证维度 | 测试覆盖点与边界值 | 数学不变量 / 验收标准（`f64` / `f32`） |
| :--- | :--- | :--- |
| **$0^\circ$ 与小角切换区** | $\theta \in \{0, 10^{-12}, 10^{-7}, \varepsilon_{\text{small}} \pm 10^{-9}\}$ | 泰勒/解析分支在阈值处 $C^0/C^1$ 连续；$\|\exp(\log(g)) \boxminus g\| < 10^{-12}/10^{-5}$；$J_l J_l^{-1} = I$ |
| **$180^\circ$ 对径奇点区** | $\theta \in \{\pi - 10^{-7}, \pi - 10^{-12}, \pi\}$（随机轴 + 坐标轴） | 无 NaN；$\log$ 旋转轴单位精度无退化；双倍覆盖 $M$ 与 $-M$ 映射至相同测地距离 $\pi$ |
| **PGA 无穷远与退化几何** | 理想点 $w=0$、平行面交理想线、平行线并欧氏面、共面重合 | $a \vee b = (a^{-\star} \wedge b^{-\star})^\star$；外同态 $M(a\wedge b)\tilde{M} = (Ma\tilde{M})\wedge(Mb\tilde{M})$；$10^4$ 次复合重归一化后 Study 残差 $|\beta| < 10^{-11}$ |
| **$\mathrm{Sim}(3)$ 极限尺度** | $s \in \{10^{-6}, 1 \pm 10^{-9}, 1, 10^6\}$（$\sigma \to 0$ 及大尺度） | $W(\sigma,\omega)W^{-1}(\sigma,\omega) = I$；$\exp(\log(T)) = T$；与 `SE3` 在 $s=1$ 处逐位一致 |
| **解析雅可比与 VJP** | $J_l, J_r, Q$、样条 4 控制点雅可比、PoE $J_s/J_b$、`Rot6D/9D` VJP | 与中心差分 $\frac{f(x\boxplus\epsilon e_k)-f(x\boxminus\epsilon e_k)}{2\epsilon}$ 误差 $< 10^{-7}$；`Rot9D` 覆盖 $\det(UV^\top)=-1$ 与 $\sigma_2 \approx \sigma_3$ 退化；PyTorch `gradcheck` 全绿 |
| **群论与优化收敛性** | 结合律、伴随同态 $\operatorname{Ad}_{g_1 g_2}=\operatorname{Ad}_{g_1}\operatorname{Ad}_{g_2}$、位姿图/样条合成真值、逆深度远景（$z \in [10^{-2}, 10^4]$）与随机翻转初值 | $g\exp(\xi)g^{-1}=\exp(\operatorname{Ad}_g\xi)$；含 20% 离群值位姿图经 Huber/Cauchy LM 恢复真值误差达噪声下界；Shonan 升维求解对偶证书 $\lambda_{\min} \ge -10^{-6}$ 且收敛至全局最优 |

### 8.3 M1–M4 工程演进路线图
- **M1 — 数学内核、静态坐标系与 Lean 4 Tier 1 核对（Core, Frames & Proofs）**
  - 完成 `liebe-core`（3D PGA $\mathbb{R}_{3,0,1}$、$\mathrm{SO}(3)/\mathrm{SE}(3)/\mathrm{Sim}(3)$、无奇点 $\exp/\log$、左右雅可比、`Rot6D/9D`）与 `liebe-frames`（零成本静态坐标系 + `DynFrame` 逃生舱）；
  - 建立 `proofs/` Lean 4 Tier 1 形式化核对（`Pga.lean`, `LieSim3.lean`，CI 运行 `lake build`）、第 8.2 节数值不变量测试套件、`no_std` 编译门禁与 `criterion` 微基准（对比 `nalgebra` / `glam`）。
- **M2 — 流形优化、连续时间样条与 Lean 4 Tier 2 核对（Optim & Spline）**
  - 完成 `liebe-optim`（`Manifold` trait 含 `InverseDepth` 逆深度流形、GN/LM、6 种鲁棒核、Triggs 校正、`faer` 稀疏 LDLᵀ/QR 后端与符号分解缓存）；
  - 完成 `liebe-spline`（耦合 `Se3Spline` 与解耦 `SplitSe3Spline`、解析速度/加速度/控制点雅可比、异步多传感器拟合 API），并在 `proofs/LiebeProofs/Diff.lean` 完成样条雅可比与 `Rot9D` VJP 的形式化符号核对。
- **M3 — 旋量运动学、全局初始化与 SIMD 批处理（Kinematics, Global Init & Perf）**
  - 完成 `liebe-kinematics`（PoE 正运动学、空间/体几何雅可比、DLS/零空间/流形约束 IK）与 `liebe-optim` 的 `global-init`（Chordal + Shonan Rotation Averaging）；
  - 落地 SSE4.1/AVX2/NEON 单例与 AoSoA 批处理内核，完成嵌入式 ARM `no_std` 交叉编译验签。
- **M4 — Python/PyTorch 生态与 1.0 发布（Bindings & Release）**
  - 完成 `liebe-py`（PyO3 + NumPy/DLPack 零拷贝 + `rayon` 无 GIL 批处理 + `torch.autograd.Function` 与 `gradcheck` CI）；
  - 冻结公开 API、补全数学约定手册与端到端示例（视觉里程计样条拟合、机械臂 PoE IK、神经网络 `Rot9D` 姿态回归），联合发布至 crates.io 与 PyPI。

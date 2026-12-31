> 历史文档。文中的 API 草图已经过时，请以 rustdoc 和 [decisions.md](decisions.md) 为准。

# `liebe` 技术设计文档对抗性深度审计报告

> **审计对象**：[`design.md`](design.md)  
> **审计结论**：**有条件拒签（Major Revision Required）**。文档愿景清晰，PGA 右补对偶表、Motor Study 闭式归一化、Rot9D Sylvester VJP 及 B 样条控制点雅可比等核心公式经数值验算成立；但在**几何代数反射公式、$\mathrm{Sim}(3)$ 非交换作用、小角泰勒阈值灾难性抵消、Rust SIMD 对齐/零拷贝 UB、层间依赖倒置与 IMU 物理建模**上存在多处 P0/P1 级硬伤，按现稿开工必在 M1–M2 返工。

---

## 1. 独立数值验算摘要

| 验算项 | 结果 | 关键数值证据 |
| :--- | :---: | :--- |
| §3.1 Poincaré 右补对偶表 | ✅ 通过 | 全部基底满足 $x \wedge x^\star = +e_{0123}$ |
| §3.2 Motor Study 闭式归一化与主动变换 | ✅ 通过 | $e_{0123}$ 残差 $0.74 \to 6.94\times 10^{-17}$；$+90^\circ_z$ 与 $t=(2,3,4)$ 下 $MP\tilde{M}$ 与 `(w,i,j,k)=(s,-e23,-e31,-e12)` 一致 |
| §3.5 `Rot9D` Sylvester VJP | ✅ 通过 | $d=+1, -1$ 及重奇异值 $(1,1,1)$ 下与中心差分误差均 $<10^{-9}$ |
| §5.2 累积 B 样条速度/加速度与 4 点雅可比 | ✅ 通过 | 递推值与 4 控制点解析雅可比对中心差分误差均 $<3\times 10^{-10}$ |
| **§3.1 奇反射 versor 三明治积** | ❌ **失败** | 对 grade-2 直线（Line）数值误差 **`2.607`**，符号反转、外同态性崩塌 |
| **§3.3 `Sim(3)` 作用 PGA 几何元素** | ❌ **缺陷** | 漏写“先缩放后刚体 Motor”不可交换顺序，$t\neq 0$ 时若反序直接算错 |

---

## 2. P0 级硬伤（数学错误 / 未定义行为 / 架构死锁，必须先改后写代码）

### [P0-1] §3.1 奇反射三明治积公式错误，破坏外同态性
- **原文问题**：写死“奇反射 versor $R$ 为 $-R X R^{-1}$”。
- **根因与后果**：对 grade-1 平面和 grade-3 点取负号成立，但对 grade-2 直线（Line）必须取**正号**（实测数值误差 `2.607`）。丢失了外同态性 $(R\cdot a)\wedge(R\cdot b) \neq R\cdot(a\wedge b)$，导致反射后两平面交线与反射直线方向相反。
- **修复方案**：改用 grade 反转（grade involution）$\hat{X} = (-1)^k X$：任意奇 versor（反射平面或 Flector）统一为 $X' = R \hat{X} R^{-1} = (-1)^k R X R^{-1}$；并明确非单位反射面 $R^{-1} = R / R^2$，一般奇 Flector（grade 1+3）$F^{-1} = \tilde{F}/(F\tilde{F}) \neq F$。

### [P0-2] §3.4 & §7.1 小角泰勒阈值 $\varepsilon_{\text{small}}$ 设置过小，触发灾难性抵消
- **原文问题**：全库统一用 `f64`: $10^{-6}$、`f32`: $10^{-3}$ 切换泰勒分支，用于 $\frac{1-\cos\theta}{\theta^2}$、$\frac{\theta-\sin\theta}{\theta^3}$、$\gamma(\theta)$ 以及 Barfoot $Q(v,\omega)$ 中的 $\theta^4/\theta^5$ 分母项。
- **根因与后果**：
  - `f32` 下 $\theta = 1.01\times 10^{-3}$ 时，$\theta - \sin\theta \approx 1.7\times 10^{-10}$，而 `f32` 在 $10^{-3}$ 处的 ULP 为 $1.19\times 10^{-10}$——**有效数字直接归零（相对误差 50%–100%）**；
  - `f64` 下 $\theta = 10^{-6}$ 时，$1-\cos\theta \approx 5\times 10^{-13}$，丢掉 12–13 位有效数字；$Q(v,\omega)$ 的 $\frac{2\theta - 3\sin\theta + \theta\cos\theta}{2\theta^5}$ 分母达 $10^{-30}$，直接爆出 $O(10^6)$ 垃圾值，§8.1 所要求的阈值处 $C^0/C^1$ 连续性必然失败。
- **修复方案**：按公式阶次分阈值——$\theta^2/\theta^3$ 项至少取 `f64: 1e-4 / f32: 1e-2`（且用 $2\sin^2(\theta/2)$ 替代 $1-\cos\theta$）；$Q(v,\omega)$ 与 $\gamma(\theta)$ 建议提高至 `f64: 1e-2 / f32: 0.1` 并展开至 $O(\theta^6)$，通过实测相对误差曲线而非拍脑袋定阈值。

### [P0-3] §3.3 `Sim(3)` 作用 PGA 漏掉不可交换顺序与直线规范化语义
- **原文问题**：仅称“点/面/线按齐次权重缩放”，未规定与刚体 Motor 的先后顺序及直线 Plücker 约束。
- **根因与后果**：缩放 $S_s$ 与刚体变换 $M=(R,t)$ 满足 $M(S_s(p)) = sRp + t \neq S_s(M(p)) = sRp + st$。若顺序搞反，任何 $t\neq 0$ 的 `Sim(3)` 变换全错。且对直线 $(d,m)$ 仅说“力矩部乘 $s$”，未说明方向部 $d$ 不缩放、螺距 $h=(d\cdot m)/\|d\|^2$ 同步缩 $s$ 倍，以及未归一化直线如何处理。
- **修复方案**：明文规定语义 $T(X) = M \circ S_s(X)$（**先缩放、后施刚体 Motor**）：点 $(sx,sy,sz,w)$、平面 $(sd, a, b, c)$、直线方向 $d$ 不变且力矩 $m\mapsto sm$，然后再套 $M(\cdot)\tilde{M}$。

### [P0-4] §3.2 & §7.2 `#[repr(C, align(16))]` 与 `f64` AVX2 对齐矛盾 + FFI 零拷贝 UB
- **原文问题**：泛型 `Motor<S>` 写死 `#[repr(C, align(16))]`，同时 §7.2 宣称 `f64` 对应 256-bit AVX2 lane；§7.3 宣称 NumPy/DLPack 零拷贝直接借用内存切片进入 SIMD。
- **根因与后果**：
  1. `[f64; 4]` 需 **`align(32)`** 才能满足 AVX2 对齐加载，Rust 不支持按泛型 `S` 动态设 `#[repr(align(N))]`，写死 16 字节会导致 `Motor<f64>` 一半概率跨缓存行未对齐；
  2. NumPy/PyTorch 切片（如 `arr[1:]`）仅保证 4/8 字节对齐，若在 Rust FFI 侧经 `bytemuck::cast_slice` 强转为 `&[Motor<f32>]`（要求 16 字节对齐）会直接 panic 或触发 **Undefined Behavior**。
- **修复方案**：将对齐下沉到密封 trait 关联类型 `S::Lane4`（`f32` 为 `align(16)`，`f64` 为 `align(32)`）；FFI 入口统一按 `&[S]` 接收并用未对齐加载（`loadu` / `pulp`），严禁将外部缓冲区强转为过对齐结构体切片。

### [P0-5] §2 Workspace 分层存在向上依赖倒置（Layer 3 $\to$ Layer 4）
- **原文问题**：分层表定义 `liebe-spline` 为 Layer 3、`liebe-optim` 为 Layer 4a，但 `liebe-spline` 的 `fitting` feature 反向依赖 `liebe-optim`；此外 `liebe-frames` 标称无 `alloc` 需求，但其 `dyn-frame` 包含动态 `FrameTree<G>`。
- **修复方案**：将 `SplineFitter` 迁入 `liebe-optim`（或独立 `liebe-spline-optim`），确保 Layer 3 严格只依赖 Layer 1–2；修正 `liebe-frames` 表述为 `dyn-frame` 需 `alloc`。

---

## 3. P1 级数学边界与系统架构隐患

### [P1-1] §3.2 半球规范化在 $|s|<\epsilon$ 处引入 $\theta > \pi$ 溢出与跳跃
- **问题**：§3.2 规定“$|s|<\epsilon$ 时按 $e_{23},e_{31},e_{12}$ 字典序取正”。当 $s = +0.5\epsilon$ 且 $e_{23}<0$ 时取 $-M$ 会使 $s = -0.5\epsilon < 0$，送入 `2*atan2(||u||, s)` 产出 $\theta > \pi$，破坏 $\theta \in [0,\pi]$ 不变量；而硬件 `rsqrt` 在 `f32` 仅 11–12 bit 精度，达不到 `STUDY_TOL = 1e-5`（必须补 1 步 Newton-Raphson）。
- **修复**：`log()` 半球翻折条件必须改为严格 `s < 0.0`（仅精确 `s == 0.0` 时才用字典序）；标清 `f32` `rsqrt` 必须带 1 次 NR 迭代。

### [P1-2] §3.4 $\mathrm{SE}(3)$ 的 $J_l^{-1}$ 禁止对 $\omega$ 做模 $2\pi$ 折叠；PGA bivector $\exp$ 与 $\mathfrak{se}(3)$ 映射缺失
- **问题**：
  1. §3.4 提议 $\|\omega\|\to 2\pi$ 时将 $\omega$ 模 $2\pi$ 折叠——这在 $\mathrm{SE}(3)$ 上**数学错误**！因为 $V(\omega)$ 并非 $2\pi$ 周期函数，折叠 $\omega$ 会彻底改变平移分量与 $Q(v,\omega)$；
  2. 文档既用 `type SE3<S> = Motor<S>`，又在 §3.4 用矩阵 $V(\omega)v$ 做 `exp`，全程未明示 $\mathfrak{se}(3)$ 切向量 $\xi=[v;\omega]$ 与 PGA 二向量 $B = -\frac{1}{2}(v\cdot e_{0i} + \omega\cdot e_{jk})$ 的双射关系；且 §3.1 未区分简单 Plücker 直线（须满足 Klein 二次曲面 $d\cdot m = 0$）与一般二向量旋量（§6.2 螺旋副 $d\cdot m = h \neq 0$）。
- **修复**：`left_jacobian_inv` 明确定义域 $\|\omega\| < 2\pi - \varepsilon$，超域返回 `Err` 或仅在 `SO(3)` 文档标注；显式写明 $\xi \leftrightarrow B$ 映射及 `Line`（强制 $d\cdot m=0$）与 `Bivector`/`Screw` 的类型边界。

### [P1-3] §3.3 & §3.4 `Sim(3)` 存储割裂、“零开销嵌入”失实与 $7\times 7$ 雅可比黑洞
- **问题**：`SE3` 存 8 分量 `Motor(p1, p2)`，`Sim3` 存 `(Rotor, t, s)`，`From<SE3> for Sim3` 必须做四元数乘法提取 $t = 2 p_2 \tilde{p}_1$（~24 FLOPs），**绝非零开销**；更严重的是 §3.4 未给出 $7\times 7$ `Sim3::left_jacobian(_inv)` 公式（含 $\sigma\to 0$ 与 $\theta\to 0$ 四象限耦合奇点），且 §8.1 要求 `f32` 支持 $s\in[10^{-6},10^6]$（$W^{-1}$ 条件数 $\sim 10^6$，在 `f32` 下已逼近奇异）。
- **修复**：纠正“零开销”措辞；写明 `Sim3` 的 `f32` 有效尺度域（如 $[10^{-3}, 10^3]$）；推迟 `Sim3` 完整 $7\times 7$ 解析 $J_l^{-1}$ 或改用块数值求逆验证后再闭式化。

### [P1-4] §3.5 `Rot9D` 阻尼跳变、$M=0$ / 割迹死区与 $3\times 3$ SVD 精度陷阱
- **问题**：
  1. `if delta < eps` 分支套 $\frac{\delta}{\delta^2+\epsilon^2}$ 在 $\delta = \epsilon$ 处有 **2 倍不连续阶跃**（$1/\epsilon \to 1/(2\epsilon)$）；
  2. 在割迹 $\sigma_2=\sigma_3, d=-1$（如 $M=-I$）或 $M=0$ 处，$\Omega_{ij}=0$ 产出零梯度死区，易锁死网络训练；
  3. 若用 $M^\top M$ 特征分解实现 `no_std` $3\times 3$ SVD，小奇异值 $\sigma_3$ 精度减半（$\sqrt{\varepsilon_{\text{mach}}}$），直接打爆 `f32` 反向精度。
- **修复**：改用全局平滑阻尼或 `1 / delta.max(eps)`（且显式跳过对角元 $\Omega_{ii}\equiv 0$）；强制采用直接作用于 $M$ 的双边 Jacobi/Kogbetliantz $3\times 3$ SVD。

### [P1-5] §5.1–5.3 B 样条 IMU 物理加速度混用 + 信息矩阵扰动系 + 缺 $\ddot{\xi}_b$ 雅可比
- **问题**：
  1. §5.3 `add_accel_obs` 接收 `body_acc: G::Tangent`（即 $\dot{\xi}_b$），但其线分量 $\dot{v}_b = R^\top \ddot{p} - \omega_b\times v_b$，而真实 IMU 加速度计测的是**比力 $R^\top(\ddot{p}-g)$**！直接喂 IMU 数据会混入虚假科氏项并漏掉重力；
  2. 未明示 `add_pose_obs` 残差系（左/右不变误差决定是否需乘 $J_r^{-1}(r)$ 及 `info_sqrt` 所在坐标系）；
  3. §5.3 的 `jerk_weight` 要求优化 $\int\|\ddot{\xi}_b\|^2 dt$，但 §5.2 根本没推导三阶导 $\ddot{\xi}_b$ 及其对控制点的雅可比，且非均匀样条边界幽灵节点（phantom knots）未定义。
- **修复**：为 `SplitSe3Spline` 增设 `linear_accel_world()` 与 `proper_accel_body(gravity)`；明确 `pose_obs` 采用右不变残差 $r=\log(T_{\text{obs}}^{-1}T(t))$ 并乘 $J_r^{-1}(r)$；明确定义端点处理。

### [P1-6] §6.1 `Manifold` 动态切片、$S^2$ 切空间极点奇异与 Triggs 不定海森陷阱
- **动态切片与异构变量存储**：`boxplus(&self, delta: &[S])` 在稳定版 Rust 中虽避开了 `generic_const_exprs`，却引入运行期越界 panic 风险；且设计完全未交代 `Problem` 如何零成本管理异构流形变量（同时含 `SE3`、`[S;3]`、`S2`），若退化为 `Box<dyn Any>` 将破坏热点装配性能。建议内层保留定长关联类型 `type Tangent: AsRef<[S]> + AsMut<[S]>`，仅在图装配边界做切片视图并强制 `debug_assert_eq!`。
- **$S^2$ 切空间约定缺失**：由毛球定理，$S^2$ 不存在全局连续正交标架 $B_x \in \mathbb{R}^{3\times 2}$。必须明文指定局部基构造（如 Duff/Frisvad 或 Householder 反射），并处理极点 $x=-e_3$ 处跳变与对径点 $x=-y$ 处 `boxminus` 奇异。
- **Triggs 二阶校正与 `FaerSparseLdlt` 冲突**：`Cauchy`/`Tukey`/`GemanMcClure`/`Welsch` 在残差大区满足 $\rho''(s)<0$，直接套 Triggs 校正会产出**负定/不定海森块**，令 `LDLᵀ` 给出上升方向并破坏 LM 单调下降。必须效仿 Ceres 将阻尼因子 $\alpha = 1-\sqrt{1+2s\rho''/\rho'}$ 下界钳位至 $1+2s\rho''/\rho' \ge \epsilon > 0$；同时当 `Tukey` 将因子权重置 0 时，必须在 CSC 中保留显式 `0.0` 结构元，否则符号分解缓存失效。

---

## 4. P2 级工程隐患（运动学 / `no_std` / PyTorch 互操作）

- **[P2-1] §6.2 运动学 DLS 阻尼量纲错配与 Yoshikawa 指标失效**：$J_b J_b^\top + \lambda^2 I_6$ 将线速度（$\text{m}^2$）与角速度（$\text{rad}^2$）混在同一标量 $\lambda^2$ 下，换单位（mm vs m）即彻底失真；且对 $<6$-DOF 机械臂 $\det(J_b J_b^\top) \equiv 0$ 恒为零，无法监控奇异。应引入任务空间加权 $\operatorname{diag}(\lambda_v^2 I_3, \lambda_\omega^2 I_3)$，对 $n<6$ 改用 $\sqrt{\det(J_b^\top J_b)}$ 或最小奇异值 $\sigma_{\min}$。
- **[P2-2] §2 `no_std` + `libm` + `faer` 边界陷阱**：在 `no_std` 下 Rust 的 `f32::mul_add` 若未开启目标硬件 `+fma`，会回落至 `libm::fmaf` 软件仿真（性能暴跌 5–10 倍），且 `libm` 三角函数与 `glibc` 有 1–3 ULP 差异；`faer` 0.19–0.21 稀疏 API 仍在高频破坏性演进，必须在 `liebe-optim` 严格锁版本并把 `faer` 细节完全隔绝在 `SparseLinearSolver` 之后。
- **[P2-3] §7.3 PyTorch DLPack 步幅非连续、GPU 指针段错误与 `gradcheck` 失配**：
  1. **非连续/广播张量**：`.transpose()` / 切片 / `stride==0` 无法零拷贝直通 AoSoA SIMD，必须检查 C-contiguous，非连续则显式 `.contiguous()` 或走 gather 缓冲；
  2. **设备与生命周期安全**：收到 `kDLCUDA`/`kDLMetal` DLPack 胶囊时若未校验 `device_type == kDLCPU` 直接解引用将瞬间 **SIGSEGV**；且必须用 RAII 守卫确保即便 Rust panic 也准确调用 `DLManagedTensor::deleter`，并兼容 PyTorch 2.x 版本化 `__dlpack__(max_version=...)`；
  3. **`torch.autograd.gradcheck` 陷阱**：`gradcheck` 在 $\mathbb{R}^8$ 欧氏环境空间对 `Motor` 做中心差分，若 `forward` 内部未做（或做了）Study 归一化而 `backward` 仅按流形 6-DOF 切空间反传，两者梯度定义不一致，`gradcheck` 必挂。必须明确自定义算子对输入 `Motor` 的环境空间 $\mathbb{R}^8$ VJP 语义（含归一化投影链式法则）。

---

## 5. 五大高阶工具覆盖缺口评估

| 高阶工具 / 能力 | 业务价值与刚需度 | 架构归属判定 | 具体落地建议 |
| :--- | :--- | :--- | :--- |
| **1. 逆深度参数化（$\rho = 1/z$ / Bearing+$\rho$）** | 视觉 SLAM / VIO / BA **P0 刚需**（无穷远点线性度远优于 XYZ） | **绝不进 `liebe-core`**；原语进 `liebe-optim`，观测模型留给上层 | 不要塞进 PGA `Point`（4D 齐次点含 1 维规范冗余）。在 `liebe-optim` 增加 `PositiveScalar`（$\rho\boxplus\delta=\rho e^\delta$）并与 `S2` 组成 `ProductManifold<S2, PositiveScalar>`；重投影因子放在示例/上层视觉 crate，守住 §1.3 Non-Goal。 |
| **2. Shonan / SE-Sync（黎曼阶梯 SDP 全局初始化）** | 解决大初值误差（$>90^\circ$）下位姿图局部 LM 陷入局部极小的**核心痛点** | **明确延后至 Post-1.0 独立 crate**（`liebe-global-init`） | 其依赖 Stiefel 流形 $\mathrm{St}(p,d)$、Riemannian Trust-Region 与稀疏最小特征值求解（Lanczos/LOBPCG，`faer` 暂无现成稀疏特征求解器），与 GN/LM 引擎完全正交。当前仅声明 `liebe-optim` 聚焦局部 NLS，避免 1.0 范围失控。 |
| **3. Schur 补与滑窗边缘化（含 FEJ）** | 视觉 BA / VIO 滑窗速度差 5–20 倍 | **延后至 M4+，但 M2 预留变量分组索引** | §6.1 仅提“预留接口”过于空洞。真正可用需区分 Pose/Landmark 二部块、块对角求逆与 First-Estimate Jacobians；M2 只需在 `Problem` 预留 `VarGroup` 标签，不提前写半吊子 Schur 补。 |
| **4. 李群不确定性传播与稀疏协方差提取** | 机器人标定、数据关联、状态估计高频刚需 | **分层补齐**（一阶传播进 M1/M2，稀疏提取延后） | `liebe-core` 补 20 行一阶伴随协方差传播 $\Sigma_{AB}\approx\operatorname{Ad}_{B^{-1}}\Sigma_A\operatorname{Ad}_{B^{-1}}^\top+\Sigma_B$；从稀疏 $H$ 经 Takahashi 递推提取边际协方差放 `liebe-optim` Post-1.0。 |
| **5. VIO 物理比力与重力对齐原语** | 文档已将 VIO 样条作为核心卖点 | **立即补进 M2 `liebe-spline`** | 无需做完整 IMU 预积分器，但必须在 `SplitSe3Spline` 提供 `proper_accel_body(g) = R^T(p'' - g)` 与世界系加速度，修正当前把 $\dot{\xi}_b$ 当 IMU 观测量的问题。 |

---

## 6. MVP 裁剪建议与修订执行清单

当前 M1–M4 目标体量约为合理 v0.1–v0.3 MVP 的 **3–4 倍**（同时堆砌了 `Sim(3)` 7×7 逆雅可比、非均匀 B 样条、6 种鲁棒核 + Triggs + QR 回退 + Schur 补、PoE + 约束 IK、手写 AoSoA SIMD、DLPack 跨步零拷贝）。强烈建议按以下红线裁剪并修订文档：

### 6.1 建议从 MVP 裁剪/延后的模块
1. **推迟 `Sim(3)` 解析 $7\times 7$ $J_l/J_l^{-1}$**：MVP 保留 `Sim3` 群运算、`exp/log`、`Ad` 与 `boxplus/boxminus`，$J_l^{-1}$ 延后至真实尺度漂移闭环需求出现。
2. **推迟非均匀 B 样条（Cox–de Boor）与三阶 Jerk 正则项**：95% 连续时间轨迹任务使用均匀 $\Delta t$ + $\xi_b/\dot{\xi}_b$ 正则即可。
3. **推迟 `liebe-kinematics` 约束 IK 与手写 AoSoA SIMD（`pulp`/`wide`）**：MVP 先以无分支标量/固定小数组代码跑通全量数学不变量与基准，确认热点后再上 SIMD；运动学首版仅保留 FK + $J_s/J_b$。
4. **收紧 `liebe-optim` 与 `liebe-py` 首版边界**：优化器 MVP 仅保留 LM + `FaerSparseLdlt`（奇异时增大 $\lambda$ 回退，砍掉 `FaerSparseQr`/Schur/Triggs）；`liebe-py` 首版强制 CPU + C-contiguous（非连续即 `.contiguous()` 拷贝），优先保证 `Rot6D/9D` 与 `SO3/SE3` 的 PyTorch `gradcheck` 100% 稳定。

### 6.2 开工前必须完成的文档修订清单（按优先级）
1. **[P0]** 修正 §3.1 奇反射公式为 $(-1)^k R X R^{-1} = R \hat{X} R^{-1}$，补全非单位反射面/Flector 求逆及直线 $d\cdot m=0$ 约束。
2. **[P0]** 重算 §3.4 & §7.1 各公式小角泰勒阈值（按 $\theta^2/\theta^3/\theta^5$ 阶次分级），并改用 $2\sin^2(\theta/2)$ 消除 $1-\cos\theta$ 抵消。
3. **[P0]** 补全 §3.3 `Sim(3)` 作用 PGA 的“先缩放、后 Motor”顺序与直线力矩缩放规范，纠正 `From<SE3> for Sim3`“零开销”误述。
4. **[P0]** 重构 §3.2 & §7.2 `Motor<S>` 对齐至关联类型 `S::Lane4`（`f32:16 / f64:32`），明文禁止 FFI 侧将外部切片强转为过对齐类型。
5. **[P0]** 修复 §2 依赖倒置（`SplineFitter` 移出 Layer 3）与 `liebe-frames` `dyn-frame` 的 `alloc` 声明。
6. **[P1]** 修订 §3.2 `log` 严格 `s < 0.0` 半球规则与 `f32` `rsqrt` NR 步；删去 §3.4 对 $\mathrm{SE}(3)$ 模 $2\pi$ 折叠的错误方案；补全 $\xi \leftrightarrow B$ 映射、§3.5 Jacobi $3\times 3$ SVD 与平滑阻尼、§5.3 IMU 比力接口与右不变残差 $J_r^{-1}$、§6.1 $S^2$ 局部基与 `PositiveScalar` 流形定义。

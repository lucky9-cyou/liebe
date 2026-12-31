# liebe 路线图

crate 只有三个：`liebe-core`（no_std、无分配器）、`liebe`（no_std + alloc）和 `liebe-solve`（std），另有 Python 绑定。新方向默认是这三个 crate 里的模块，只有出现新的运行环境或重依赖边界时才考虑新 crate。数学约定以 [`decisions.md`](decisions.md) 为准，新模块也要接入 Lean oracle 对拍（见 `proofs/README.md`）。

## 已完成（M1–M2）

| 模块 | 内容 |
| :--- | :--- |
| `liebe-core` | PGA `R(3,0,1)`、`So3`/`Se3`/`Sim3`、`series`、`Rot6D`/`Rot9D`、`frames`（含 `FrameTree`）、`batch`（SIMD） |
| `liebe::spline` | 累积三次李群 B 样条、`SplitSe3Spline` |
| `liebe::kinematics` | PoE 链和树、雅可比、DLS IK、Paden–Kahan 解析 IK（UR 系、球形腕） |
| `liebe-solve` | 流形 LM、鲁棒核、块稀疏组装、`faer` 后端；`fit`（SplineFitter、IMU）；`ik`（优化 IK：限位、多末端、先验） |
| `liebe::dynamics` | 刚体积分器：LGVI（变分、动量映射严格守恒）、RK-MK4、Crouch–Grossman 3；多体（PoE 上的 Lie-group generalized-α）推迟 |
| `bindings/liebe-py` | NumPy 批处理、PyTorch autograd、PGA |
| `proofs` | Lean 4 Tier 1 与 Tier 2；`lake exe oracle` 生成 Rust 对拍的 golden fixture |

## 规划

| 模块 | 层 | 依赖 | 内容 | 关键注意点 |
| :--- | :--- | :--- | :--- | :--- |
| `liebe_core::cga` | 1（与 PGA 平级） | — | 3D CGA `R(4,1)`：点、球、圆、点对、平直对象；versor 包括平移、旋转、缩放和反演；PGA 与 CGA 互转 | 共形嵌入会放大模长平方，远离原点时要局部化；按 grade 写专门类型并展开公式，不用 32 维通用乘积 |
| `liebe_solve::homotopy` | 4 | — | 多项式同伦延拓：总次数和参数同伦，预测–校正，gamma trick，端点处理 | 6R 求解器作为 `liebe_solve::homotopy` 的应用（最多 16 组解），用 Manocha–Canny 24×24 广义特征值方法对拍 |
| `liebe_solve::global` | 4 | LM、可选 `cga` | Shonan 旋转平均、SE-Sync、距离几何 / 凸松弛全局 IK，最优性证书 | 共用 Stiefel 流形、Riemannian staircase、最小特征值证书；SDP 可选 Clarabel.rs |
| `liebe::dynamics`（多刚体） | 4c | `kinematics` | Featherstone 算法：RNEA 逆动力学、CRBA 求质量矩阵 M(q)、ABA 正动力学，以及质心动量矩阵（CMM）和复合刚体惯量，基于现有的 `Ad`/`ad`；`Tree` 增加每个连杆的空间惯量；之后补 RNEA 的解析导数 | 变分积分器合并之后再做；和 Pinocchio 对拍 |
| `liebe` 的 `urdf` feature | 2 | std、可选的轻量 XML 依赖 | URDF 导入：xyz/rpy 关节原点加关节轴转成 PoE 的 screw 和 home 位姿，同时导入限位和惯量，得到 `Tree`；MJCF 排在 URDF 之后 | 不处理碰撞体和 mesh；用 UR5、Franka 的官方 URDF 和手写模型对拍 |
| `liebe_solve::calib` | 4 | LM、`Motor` | 手眼标定 AX=XB / AX=YB：Daniilidis 对偶四元数闭式解加 LM 精修；相机模型（pinhole、radtan、Kannala–Brandt）和重投影因子，复用逆深度流形 | 观测模型放在 liebe-solve，不进核心 |
| `liebe-core` 的 `serde`、`nalgebra`、`glam` feature | 1 | 可选依赖 | 按 `to_array` 的文档布局序列化，保持 no_std 可用；与 nalgebra、glam 的群和向量类型互转 | 四元数分量顺序不同：nalgebra 存储为 `[i,j,k,w]`，glam 为 `xyzw`，liebe 为 `wxyz`；每个方向都写往返测试 |
| `liebe::kinematics` 闭链 | 4b | `kinematics`、`liebe-solve` | 并联闭链机构（人形的脚踝、膝盖）：闭环约束作为残差，配合约束投影后的 Jacobian，先做运动学和 IK；带约束的动力学排在多刚体之后 | 约束的雅可比用中心差分校验，用四连杆和人形脚踝机构做测试 |
| `liebe::kinematics::proximity` | 4b | core | 胶囊和球之间的距离及解析梯度，用于优化 IK 的自碰撞约束 | 不做 GJK/EPA 和通用凸体碰撞（non-goal，需要时用 parry） |
| `liebe_core::align` | 1 | core（SVD） | Umeyama/Kabsch 配准（SE3、Sim3），对任意 `LieGroup` 泛型的加权 Karcher 均值 | 接口吃切片，不需要分配器；把 `examples/similarity.rs` 里手写的 Umeyama 换成库调用 |

依赖顺序：`align` 和 `proximity` 现在就能开始。闭链等 API 改造阶段 2 完成后开始。`serde`/`nalgebra`/`glam` 等 API 改造阶段 1 完成后开始，变分积分器已合并，多刚体动力学现在就能开始；`urdf` 和 `calib` 等 API 改造阶段 2 完成后开始。`cga` 现在就能开始。解析 IK 已经合并，`homotopy` 的目标是它处理不了的通用 6R 臂型。

`global` 的旋转平均部分已完成：chordal 初始化、Shonan 阶梯和证书。SE-Sync（`SE(3)` 位姿图）要等 `LinearSolver` 支持一次分解、多次求解；凸松弛全局 IK 需要锥 SDP 求解器（候选 Clarabel.rs），接口设计写在 `global` 模块文档里。大图上截断 CG 还缺预条件子。

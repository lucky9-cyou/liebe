# liebe 路线图

crate 只有三个：`liebe-core`（no_std、无分配器）、`liebe`（no_std + alloc）和 `liebe-solve`（std），另有 Python 绑定。新方向默认是这三个 crate 里的模块，只有出现新的运行环境或重依赖边界时才考虑新 crate。数学约定以 [`decisions.md`](decisions.md) 为准，新模块也要接入 Lean oracle 对拍（见 `proofs/README.md`）。

## 已完成（M1–M2）

| 模块 | 内容 |
| :--- | :--- |
| `liebe-core` | PGA `R(3,0,1)`、`So3`/`Se3`/`Sim3`、`series`、`Rot6D`/`Rot9D`、`frames`（含 `FrameTree`）、`batch`（SIMD） |
| `liebe::spline` | 累积三次李群 B 样条、`SplitSe3Spline` |
| `liebe::kinematics` | PoE 链和树、雅可比、DLS IK、Paden–Kahan 解析 IK（UR 系、球形腕） |
| `liebe::kinematics::proximity` | 球和胶囊的有符号距离及梯度；`DistanceQuery` 扩展点（`liebe-solve` 的 `parry` feature 提供 parry 适配）；`liebe_solve::ik` 的 `Goal::separation` 避障目标 |
| `liebe-solve` | 流形 LM、鲁棒核、块稀疏组装、`faer` 后端；`fit`（SplineFitter、IMU）；`ik`（优化 IK：限位、多末端、先验） |
| `liebe::dynamics` | 刚体积分器：LGVI（变分、动量映射严格守恒）、RK-MK4、Crouch–Grossman 3；多体（PoE 上的 Lie-group generalized-α）推迟 |
| `liebe_core::align` | Kabsch / Umeyama 配准（`So3`、`Se3`、`Sim3`，加权，排除反射，退化输入报错）；任意李群上的加权群均值（`SO(3)` 上即 Karcher 均值），以弦均值作初值 |
| `liebe::dynamics::multibody` | 多刚体：`SpatialInertia`，RNEA、CRBA、ABA，偏置力与重力项，质心动量矩阵与复合刚体惯量（待做：RNEA 解析导数、浮动基座、与积分器衔接、Pinocchio 对拍） |
| `bindings/liebe-py` | NumPy 批处理、PyTorch autograd、PGA |
| `proofs` | Lean 4 Tier 1 与 Tier 2；`lake exe oracle` 生成 Rust 对拍的 golden fixture |

## 规划

| 模块 | 层 | 依赖 | 内容 | 关键注意点 |
| :--- | :--- | :--- | :--- | :--- |
| `liebe_core::cga` | 1（与 PGA 平级） | — | 3D CGA `R(4,1)`：点、球、圆、点对、平直对象；versor 包括平移、旋转、缩放和反演；PGA 与 CGA 互转 | 共形嵌入会放大模长平方，远离原点时要局部化；按 grade 写专门类型并展开公式，不用 32 维通用乘积 |
| `liebe_solve::homotopy` | 4 | — | 多项式同伦延拓：总次数和参数同伦，预测–校正，gamma trick，端点处理 | 6R 求解器作为 `liebe_solve::homotopy` 的应用（最多 16 组解），用 Manocha–Canny 24×24 广义特征值方法对拍 |
| `liebe_solve::global` | 4 | LM、可选 `cga` | Shonan 旋转平均、SE-Sync、距离几何 / 凸松弛全局 IK，最优性证书 | 共用 Stiefel 流形、Riemannian staircase、最小特征值证书；SDP 可选 Clarabel.rs |
| `liebe` 的 `urdf` feature | 2 | std、可选的轻量 XML 依赖 | URDF 导入：xyz/rpy 关节原点加关节轴转成 PoE 的 screw 和 home 位姿，同时导入限位和惯量，得到 `Tree`；MJCF 排在 URDF 之后 | 不处理碰撞体和 mesh；用 UR5、Franka 的官方 URDF 和手写模型对拍 |
| `liebe_solve::calib` | 4 | LM、`Motor` | 手眼标定 AX=XB / AX=YB：Daniilidis 对偶四元数闭式解加 LM 精修；相机模型（pinhole、radtan、Kannala–Brandt）和重投影因子，复用逆深度流形 | 观测模型放在 liebe-solve，不进核心 |
| `liebe-core` 的 `serde`、`nalgebra`、`glam` feature | 1 | 可选依赖 | 按 `to_array` 的文档布局序列化，保持 no_std 可用；与 nalgebra、glam 的群和向量类型互转 | 四元数分量顺序不同：nalgebra 存储为 `[i,j,k,w]`，glam 为 `xyzw`，liebe 为 `wxyz`；每个方向都写往返测试 |
| `liebe::kinematics` 闭链 | 4b | `kinematics`、`liebe-solve` | 先做相对位姿目标 `Goal::relative`（双手持物），再做并联闭链（人形脚踝、膝盖）：闭环约束作为残差，加约束投影后的 Jacobian，覆盖运动学和 IK；带约束的动力学排在最后 | 约束 Jacobian 用中心差分校验；用双臂持箱、四连杆、脚踝机构测试 |
| `liebe::kinematics::differential` | 4b | `kinematics` | 微分 IK（Pink/Mink 那一路）：每个控制周期解一个定长 dense QP，输出 q̇。包含加权任务、速度和加速度上下限，以及转成速度约束的关节限位（CBF 风格）；不分配内存，no_std | 自写 active-set QP（n ≲ 40）；要能达到 2 ms 控制周期；连续性来自微分形式本身，不会跳到另一支解 |
| `liebe_solve::ik` 部分自由度目标 | 4 | `ik` | 轴对齐（锁位置和一条轴，绕轴自由转）、look-at（2 自由度）、点到线、点到面；微分 IK 复用同一套任务定义 | 每种目标都是一个残差加一个选择矩阵；Jacobian 用中心差分校验 |
| `liebe::kinematics::analytic` 7 轴 | 4b | `analytic` | SRS 构型（KUKA iiwa、人形手臂）的臂角参数化闭式解（Shimizu 2008）；Franka 这类带偏置的臂以 q7 为参数求闭式解（He & Liu 2021） | 由 SP1–SP4 拼成；臂角和关节限位的可行区间要能解析算出 |

| `liebe_solve` 增广拉格朗日（ALM） | 4 | LM | 等式硬约束：外层 ALM 循环复用现有 LM，按标准规则更新乘子 λ 和罚参数 μ；用协作任务空间（CTS，绝对任务加相对任务）写双臂搬运；闭链和带约束的拟合都建在它上面 | 约束残差要收敛到数值精度；排在闭链之前 |
| `liebe::kinematics::differential` 分层 QP | 4b | 微分 IK 的 QP | 严格优先级（安全 > 闭环 > 任务 > 舒适）：按优先级依次求解 QP，每解完一层，把它的最优值作为等式约束锁进下一层 | 不引外部 QP 库，保持 no_std；变量数 n ≲ 40 |
| `liebe_solve::ik` 并行多起点 | 4 | `ik`、rayon | `solve_multistart` 用 rayon 并行求解（cuRobo 的思路），解析初值和随机初值一起跑 | `IkProblem` 里的 `Rc` 改成 `Arc`，使其满足 `Send`；结果必须和串行求解逐比特一致 |
| `liebe-core` SE₂(3) 与 `liebe::estimation` InEKF | 1 / 4 | core | 扩展位姿群 SE₂(3)（姿态、速度、位置）：exp/log、雅可比、伴随；腿式和 IMU 的 Invariant EKF（Barrau–Bonnabel，Hartley 2020），no_std、定长 | 误差动力学与状态无关；在 SE₂(3) 上和普通 EKF 对比一致性（NEES） |
依赖顺序：v0.1.0 之后的 IK 和估计类功能按 `handoff.md` §5.6 的顺序做：部分自由度目标、相对位姿目标、并行多起点、增广拉格朗日、微分 IK、分层 QP、7 轴解析解、闭链、SE₂(3) 与 InEKF。`align` 已完成；`proximity` 已完成。闭链等 API 改造阶段 2 完成后开始。`serde`/`nalgebra`/`glam` 等 API 改造阶段 1 完成后开始，多刚体动力学已完成；`urdf` 和 `calib` 等 API 改造阶段 2 完成后开始。`cga` 现在就能开始。`homotopy` 已完成：`liebe_solve::homotopy` 和 `ik::General6R`（通用 6R 的全部逆解，单次查询约 15 ms）。

`global` 的旋转平均部分已完成：chordal 初始化、Shonan 阶梯和证书。SE-Sync（`SE(3)` 位姿图）要等 `LinearSolver` 支持一次分解、多次求解；凸松弛全局 IK 需要锥 SDP 求解器（候选 Clarabel.rs），接口设计写在 `global` 模块文档里。大图上截断 CG 还缺预条件子。

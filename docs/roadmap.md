# liebe 路线图

按运行环境划分三个 Rust 库。`liebe-core` 可在无分配器的 `no_std` 环境运行，`liebe` 需要 `alloc`，`liebe-solve` 需要 `std`。新功能优先放在现有库中。数学约定见[决策记录](decisions.md)，版本和迁移说明见[更新日志](../CHANGELOG.md)。

## 已完成

### v0.1.0

| 模块 | 能力 |
| --- | --- |
| `liebe-core` | PGA、CGA、`So3`、`Se3`、`Sim3`、雅可比及其逆、`Rot6D` 和 `Rot9D` 的反向求导、加权配准和群均值 |
| `frames`、`batch` | `Transform<Dst, Src, G>` 静态坐标系检查，区分速度旋量和力旋量。启用 `alloc` 后提供运行时 `FrameTree` 和批处理内核，`simd` 可选 |
| `liebe::spline` | 累积三次李群 B 样条、旋转和平移分开的 `SplitSe3Spline`、运动量及控制点雅可比 |
| `liebe::kinematics` | 指数积链与树、阻尼最小二乘 IK、SP1–SP6 子问题、球形腕和 UR 系六轴臂解析解。球与胶囊的有符号距离及梯度供避障使用 |
| `liebe::dynamics` | LGVI、RK-MK4 和 Crouch–Grossman 刚体积分。多刚体树支持 RNEA、CRBA、ABA、偏置力、重力、质心动量和复合惯量 |
| `liebe-solve` | 流形 LM、鲁棒核、稀疏求解、样条与 IMU 拟合、多末端 IK、关节限位、解析初值和避障。可选 `faer` 求解后端和 `parry` 距离查询 |
| `liebe_solve::homotopy`、`ik`、`global` | 多项式同伦延拓。`General6R` 求一般六转动关节臂的逆解，最多 16 组。旋转平均支持弦距离初始化、Shonan 阶梯法与最优性证书 |
| [Python 绑定](../bindings/liebe-py/README.md)、[Lean 验证](../proofs/README.md) | NumPy 批处理和 PyTorch 自动求导。Lean 4 验证代数与导数，Rust 用 `f32` 和 `f64` 回放有理数参考数据 |

### v0.1.0 之后，尚未发版

| 模块 | 能力与边界 |
| --- | --- |
| `liebe_solve::ik` | 轴对齐、注视、点到线、点到面和双臂相对位姿目标。`solve_multistart` 默认启用 `rayon`，并行选择与串行逐位一致 |
| `liebe_solve::AugmentedLagrangian` | 复用 LM 求解等式硬约束。[双臂搬运测试](../crates/liebe-solve/tests/carry.rs)将箱子位姿作为目标，将两手间的相对位姿作为约束 |
| `liebe::kinematics::differential` | 无堆分配的定长活动集 QP，支持最多 40 个关节、速度和加速度界、关节限位及线性不等式。`solve_hierarchy` 将上层已达任务速度固定为等式 |
| `liebe::kinematics::analytic::SevenSrs` | 球肩、转肘、球腕七轴臂按臂角求解，最多 8 组。`feasible_psi` 返回满足关节限位的臂角区间。肩腕中心重合时臂角无定义 |
| `liebe_solve::ik::closed` | 用球铰、无质量定长杆和刚性连接闭环，支持正逆运动学、投影雅可比和受约束动力学。[四连杆与并联踝关节测试](../crates/liebe-solve/tests/closed.rs)覆盖几何和动力学 |
| `liebe_core::Se23`、`liebe::estimation::InEkf` | SE₂(3) 表示姿态、速度、位置，含雅可比、伴随和 Lean 对拍。定长滤波器使用已校正零偏的 IMU 和世界系位置观测，已与普通 EKF 对比 NEES |
| 批处理与回归测试 | `Vec3Batch::transform_each` 由编译器选择向量宽度。SE(3) 指数雅可比测试直接覆盖半圈附近的样本，不再因筛掉这类输入而耗尽拒绝次数 |
| `Multibody::mass_matrix_into` | 复用质量阵缓冲区时清零不同分支之间的耦合项。 |
| `global::symmetric_eigen` | 直接累计非对角元素的平方，分辨近重根。 |
| [Lean oracle](../proofs/README.md) | `f32` 和 `f64` 均回放 21 类参考数据，PGA 全多向量乘积同时用独立实现和库中算子核对。 |
| oracle 覆盖检查 | CI 用空目录重新生成数据，并逐精度检查每例数学输出数组的回放记录。 |
| `Multibody::inverse_dynamics_derivatives` | 解析计算固定基座关节力矩对位置、速度、加速度的雅可比，可复用缓冲区并施加连杆系外力。 |
| 小伴随与相似变换 | Lean 参考值覆盖三个群的 `ad` 以及 `Sim3::exp`、`log`，每个群有 24 个不同的雅可比输入。 |
| `General6R` 交叉验证 | 独立 Manocha–Canny 消元和特征值法对照九组构型，覆盖从 0 到 16 个实解的每种偶数分支数。 |
| `ReusableLinearSolver` 和 `Factorization` | 稠密、稀疏 LDLᵀ 和 `faer` Cholesky 支持一次分解、多次求解或整批列主序右端项。 |
| Lean 雅可比证明 | 两类有限级数的累加和、SE₂(3) 双投影及 SE(3)、Sim(3)、SE₂(3) 分块逆恒等式。逆的结论以对角块相应侧可逆为前提。 |
| Lean 旋转反传 | 验证非退化 `Rot6D` 的归一化、方向导数和 VJP 伴随等式。24 组样本各用六个方向生成参考梯度。 |
| `SparseLdlt` | 默认按块的标量最小度排序，`natural_order` 保留输入顺序。5,000 位姿算例中严格下三角存储减少 83.8%。 |
| `cga::Point` | 按二进制数量级校验零范数，拒绝平方溢出或下溢掩盖的无效点。 |
| Jacobi 量级保护 | 仅对停止判据和旋转比缩放，避免大对角项令同一矩阵中的微小特征值下溢。 |
| 级数余项与容差 | 小量系数的 41 个样本有有理数余项界，70 个跨分支样本按各自精度计算误差预算。21 类共 563 个不同输入与运算组合。 |
| CGA 齐次坐标 | 权重为非正规数时，按分量除以权重，保持可表示的坐标、距离、半径和点幂。 |
| `Mat3::svd` | Jacobi 比值溢出时采用其极限旋转，防止有限的惯量矩阵产生 NaN 奇异值。 |
| `SparseSymmetric::add` | 按标量行列偏移组装局部块和跨变量块。与稠密装配对照，覆盖批量回代后的填充项复用。 |
| [雅可比基准](benchmarks.md) | 保留原测法，补同一内核的引用输入对照。双精度逆左雅可比按引用测得默认和 native 分别为 19.41 和 20.36 ns。 |
| [批量指数和对数](benchmarks-batch.md) | `So3Batch::exp` 和 `log` 以 SIMD 分块，沿用逐元素三角函数。多项式候选未通过逐位核验，只保留在基准里。 |
| `SphericalWrist` 与 `ThreeParallel` | SP5 定位球腕腕心，SP6 联立三个平行轴后的偏置腕位姿条件。最多八支，腕极点取解族代表。 |
| `SevenOffset` | 固定第七关节求解 Franka Panda 等偏置腕七轴臂，最多八支。可按限位选整圈等价角，连续解族取代表，肩腕重合返回空集。 |
| Shonan 大图求解 | 截断 CG 复用零填充不完全 LDLᵀ 预条件子。万节点小世界图的内层迭代从 785 次降至 16 次，保留原单位的梯度和证书。 |
| `dynamics::multibody::FloatingBase` | 多根树共享 SE(3) 基座。机体系速度顺序为 `[v; ω; q̇]`，提供雅可比、质量阵、RNEA、ABA、动量与能量。数值秩不足时正动力学返回 `None`。 |
| `dynamics::multibody::GeneralizedAlpha` | 定步长积分固定或浮动基座开链系统。步末载荷可随状态和时间变化，高频阻尼可调，失败保留原状态。 |

| [Pinocchio 对拍](../crates/liebe/tests/pinocchio.rs) | Pinocchio 3.9.0 独立生成 541 个分量，覆盖固定及浮动基座同一棵树的动力学、局部外力、质心和固定基座导数。 |
| `global::SeSync` | 一次分解消去平移，阶梯法求解加权 SE(3) 位姿图。可用对偶乘子和移位复查下界，松弛不紧时保留界差。 |
| `ik::global::GlobalIk` | 可选 `clarabel =0.11.1`。有限关节限位的串联链用 SOCP 松弛和区间分支定界最小化加权弦距离，结果可独立核验，预算耗尽时保留上下界。 |
| `calibration::HandEye` | 以闭式解初始化 AX=XB 和 AX=YB，检查旋转及平移的秩，用解析雅可比在 SE(3) 上做 LM 精修。 |
| `calibration::camera` | 针孔相机含三项径向、两项切向畸变。重投影因子支持联合估计外参、空间点与九维内参，拒绝无效深度。 |
| [腿式运动学观测](leg-odometry.md) | `FootContact` 传播编码器协方差。可观测外部锚点或跟踪单个未知落脚点，支撑期保留交叉协方差，离地后边缘化。 |
| `model::RobotModel::try_from_urdf` | `urdf` 可选特性导入关节、坐标系、限位和惯量。固定连杆保留名字和变换，先合成偏移再合并惯量。首期不含碰撞体和网格。 |
| `model::RobotModel::try_from_mjcf` | 独立的 `mjcf` 特性支持固定基座树、复合转动与移动关节、参考位姿、限位和显式惯量。拒绝默认类和由几何推导的惯量。 |
| `Motor::study_residuals` | 校验 Study 条件时补偿乘积与求和误差，拒绝原本会因大项相消而遗漏的非刚性输入。 |
| `serde` 互通 | 可选、无分配的几何类型和静态坐标系序列化，读写均校验不变量。需保持坐标系名稳定且唯一。 |
| `nalgebra`、`glam` 互通 | 四个李群、向量与矩阵的无分配互转。外部群经 `TryFrom` 校验，标量在前的四元数和 `glam` 的 xyzw 存储按分量映射。 |
| `liebe.frames` | Python 运行时坐标树用树内整数 ID 和双精度位姿，支持更新、查询及批量点变换。 |
| `liebe.spline` | Python 以控制点精度计算 SO(3)、SE(3)、Sim(3) 和分离式 SE(3) 样条，支持批量采样及导数。 |
| `liebe.kinematics` | Python 支持链和树的正运动学、雅可比、阻尼最小二乘 IK，以及 SP1 到 SP6、球腕、三平行轴和 SRS 解析解。 |
| `liebe.fit` | Python 可从异步位姿、位置、速度分量和 IMU 数据拟合累积或分离式样条，支持鲁棒损失、平滑项和稀疏 LM。 |
| `liebe.ik` | Python 支持软目标、增广拉格朗日约束、限位、先验、球与胶囊避障、解析初值、通用 6R 和串行多初值。 |

### 数值与接口复核

| 模块 | 校验和修复 |
| --- | --- |
| 定长 QP | 共享自由子空间投影判秩，跳过退化顶点的相关行，保留约束未固定坐标的小斜率。 |
| 半正定 QP | 仅在刚释放约束又立即阻塞时传播约化梯度的舍入界，防止无阻尼目标在活跃面间循环。 |
| `SevenSrs::psi` | 向下伸手时用正则南极参考图，从正运动学结果选图。跨图时须重算臂角。 |
| `estimation::try_covariance` | 按成对标准差检查换系舍入误差，再对称化和检查半正定性。适用于先验、过程及观测协方差。 |
| `General6R` 起点 | 遇到非正则起点时改变一般复目标并重试。一般机械臂的审计样本恢复全部 48 条路径。 |
| 非有限数与向量工具 | `Vector::max_abs`、`is_finite`、`scaled_norm` 及迭代归约统一检查输入。非有限矩阵、约束和求解参数显式失败。 |
| `series::se3_q_derivatives` | SE₂(3) 状态传播共用径向导数，分支处和极端角度由有理系数及两种精度回放覆盖。 |
| 微分 IK 制动 | 按单步位移、制动距离与浮点舍入限制趋近速度，允许从越界位置向内退回。加速度强制越界时仍判不可行。 |
| 点可行集 | 等式面优先加入当前无法自行修正的阻塞行，吸附固定坐标后按原始容差重验全部约束。 |
| CGA 齐次内积 | 大中心或极端权重时以二进制缩放计算球的半径平方、点幂和点间距离，避免中间项掩盖有限结果。 |
| PGA 的 Study 条件 | 统一逆、归一化和校验的补偿内积，统一 SO(3) 与 SE(3) 的单位范数判据。 |
| 最大相似变换尺度 | 在旋转矩阵误差预算内修正最大尺度乘法的舍入溢出。泛型坐标载荷按自身序列化规则验证。 |
| `linalg::compensated_dot` | 公开对有限乘积作误差补偿的点积，供标定与全局位姿图共用。 |
| 多刚体势能 | 固定和浮动基座逐连杆投影重力，避免无关坐标溢出和累加一阶矩时的小量丢失。 |
| ABA 的消元 | 按对称分量选择除法顺序，相消时避免开方两次缩放留下虚假惯量。 |
| 极端质量与力臂 | 区分真实零投影与下溢，逐轴选择乘法顺序，保留相消后的次要分量。 |
| 导入模型的局部几何 | 树和多刚体计算保留原始关节局部轴及零位偏移，大世界坐标下不再反算小力臂。 |

## 本轮状态

本轮路线图的确认条目已完成。审计整改按上表记录。

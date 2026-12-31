# liebe 约定与决策记录

本文件是数学约定、接口命名和数值阈值的依据。修改约定时先改这里，随后同步实现、测试与证明。入门示例见[概念指南](guide.md)，迁移记录见[更新日志](../CHANGELOG.md)，尚未实现的工作见[路线图](roadmap.md)。

## 工具链

[Rust 工具链](../rust-toolchain.toml)固定为 `nightly-2026-12-30`，使用 edition 2024。升级需单独提交，并执行[交接文档](handoff.md)第 3 节的全套检查。使用不稳定功能时，明确标出启用条件。

| 不稳定功能 | 用途 | 启用条件 |
| :--- | :--- | :--- |
| `portable_simd` | `Lanes` 的向量实现 | Cargo feature `simd` |
| `doc_cfg` | rustdoc 显示条件编译信息 | `cfg(docsrs)`，仅构建文档时启用 |

## Crate 划分

三个 Rust 库按运行环境划分。新增算法放进已有模块，只有运行环境或重依赖的边界变化时才考虑拆分。

| 包 | 运行要求 | 职责 |
| :--- | :--- | :--- |
| `liebe-core` | 支持无分配器的 `no_std`，无必需的外部依赖 | 定长线性代数、李群、PGA/CGA、配准、旋转表示、坐标系和批处理 |
| `liebe` | `no_std` + `alloc` | 根部重新导出 `liebe_core::*`，提供样条、运动学、动力学和状态估计 |
| `liebe-solve` | `std` | 通过 `liebe` 访问几何类型，提供流形优化、拟合、IK、闭链、同伦延拓、旋转平均和位姿图优化 |
| `bindings/liebe-py` | PyO3 `abi3`，CPython ≥ 3.10 | NumPy 运算和 PyTorch 一阶自动微分 |

- `liebe-core` 和 `liebe` 默认启用 `std`、`cga`。数学函数至少需要 `std`、`libm` 之一，两者同时启用时使用 `std`。`liebe-core/std` 包含 `alloc`，`liebe` 始终启用 `liebe-core/alloc`。批处理和动态坐标树需要 `alloc`，定长微分 IK 与滤波步骤本身无需堆分配。
- `liebe-solve` 默认启用 `rayon`，仅用于并行求解多个 IK 起点。`faer` 提供带 AMD 排序的稀疏 Cholesky，`parry` 接入外部距离查询，`clarabel` 用于全局 IK 的二阶锥规划，三者默认关闭。确需新增运行时依赖时，在提交信息中说明理由，按可选依赖引入并用 `=x.y.z` 锁定版本。

## 存储与基底

矩阵按行存储为 `[[S; C]; R]`，索引为 `m[row][col]`，公式中向量按列相乘。以下顺序用于系数访问和转换，Rust 类型的内存布局以各类型声明为准。

| 类型 | 分量顺序 | 约定 |
| :--- | :--- | :--- |
| PGA `Plane` | `[e0, e1, e2, e3]` | `Plane::new(a, b, c, d)` 表示 `ax + by + cz + d = 0`，存储为 `[d, a, b, c]` |
| PGA `Bivector`、`Line` | `d = [e23, e31, e12]`，`m = [e01, e02, e03]` | 直线满足 `d·m = 0`，经过 `p` 时 `m = p × d` |
| PGA `Point` | `[e032, e013, e021, e123] = [x, y, z, w]` | `w = 0` 的理想点用 `Point::ideal` 构造 |
| PGA `Motor` | `[s, e23, e31, e12, e0123, e01, e02, e03]` | 转子四元数为 `(s, −e23, −e31, −e12)` |
| `So3` | Hamilton 四元数 `[w, x, y, z]` | 主动旋转 `R(q)v = q v q*` |
| `Se3` | 满足 Study 条件的 `Motor` | `p ↦ Rp + t` |
| `Sim3` | `(So3, t, s)` | `p ↦ sRp + t`，`s > 0` |
| `Se23` | `(So3, v, p)` | `5 × 5` 齐次矩阵的前 3 行是 `[R, v, p]`，两列共用旋转 |
| `Rot6D` | `[a₁; a₂]` | 编码取旋转矩阵的前两列，解码用 Gram–Schmidt |
| `Rot9D` | 行主序 `3 × 3` | SVD 投影到 `SO(3)` |

PGA `R(3,0,1)` 以平面为基。`^` 求交，`&` 求连接，`!` 取右补，`M * x` 表示夹乘 `M x M̃`。`Bivector::from_twist` 与 `twist()` 在 `Vector<S, 6>` 和 `B = −½(v·e0i + ω·e_jk)` 之间转换，使 `M = exp(B)` 与 `Se3::exp([v; ω])` 执行相同的运动。

### 共形几何

CGA `R(4,1)` 的零基为 `{e1, e2, e3, e0, ei}`，其中 `ei = e∞`，`e0 · ei = −1`，`e0² = ei² = 0`。分量按外积定义，故 `e0i = e0 ∧ ei = e0 ei + 1`。伪标量 `I = e1 ∧ e2 ∧ e3 ∧ e0 ∧ ei` 满足 `I² = −1`。基本对象使用内积零空间表示（IPNS），`^` 求交，`&` 经外积零空间表示（OPNS）构造过给定点的对象。

| CGA 类型 | 分量顺序 | 约定 |
| :--- | :--- | :--- |
| 1 阶 `Point`、`Sphere`、`Plane` | `[e1, e2, e3, e0, ei]` | 点 `w(x + ½‖x‖² ei + e0)`，球 `c + ½(‖c‖² − r²) ei + e0`，平面 `n − d ei` 表示 `n·x + d = 0` |
| 2 阶 `Circle`、`Line` | `[e23, e31, e12, e1i, e2i, e3i, e01, e02, e03, e0i]` | 直线只用前 6 个分量，与 PGA 的 Plücker 坐标相同 |
| 3 阶 `PointPair` | `[e123, e23i, e31i, e12i, e023, e031, e012, e10i, e20i, e30i]` | 两个点 |
| 4 阶 `DualSphere` | `[e0123, e123i, e230i, e310i, e120i]` | 球或平面的 OPNS 形式 |
| 偶 `Versor`、`Motor`、`Similarity` | `[s; 2 阶; 4 阶]` | 刚体分量对应 PGA 的 `e123i ↔ e0123` 和 `[e1i, e2i, e3i] ↔ [e01, e02, e03]` |

根部的 `Point`、`Plane`、`Line`、`Motor` 属于 PGA。共形类型通过 `cga::` 访问。平面、直线和 motor 用 `From` 显式转换。理想点没有共形嵌入，故 `pga::Point` 转 `cga::Point` 用 `TryFrom`。远离原点时，`½‖x‖²` 的绝对舍入误差随坐标平方增长，可选 `cga::Local` 相对参考点嵌入。

### Serde 存储格式

`liebe-core/serde` 为定长值实现 `Serialize`、`Deserialize`，`liebe/serde` 转发此功能。关闭 serde 的默认 feature，不依赖 `std`、`alloc` 或过程宏。以固定长度元组传递分量，标量沿用 `f32` 或 `f64`。编码和解码检查相同的有限性与几何约束，保留合法的原始表示、符号与齐次权重。位级往返要求读写双方的格式支持相同的浮点精度。

| 类型 | 元组布局和检查 |
| :--- | :--- |
| `Vector`、`Matrix`、`Rot6D`、`Rot9D` | 向量按分量，矩阵按行嵌套。旋转表示使用投影前的原始六维向量、三行矩阵 |
| `So3`、`Se3` | `[w, x, y, z]` 要求 `abs(q·q − 1) ≤ STUDY_TOL`，与 motor 的第一项 Study 残差一致。`Se3` 用 PGA motor 的 8 个分量，按 `Se3::try_from_motor` 检查 |
| `Sim3`、`Se23` | 分别为 `(So3, t, s)` 和 `(So3, v, p)`，三维向量按 `[x, y, z]`，尺度为正 |
| PGA | `to_array()` 顺序。保留非单位 `Motor` 的原始系数。`Plane`、`Point`、`Motor`、`Line` 排除全零，直线按 `Line::try_from_array` 取 `√ε` 校验关联 |
| CGA（需 `cga`） | `Local` 保存原点，`Motor`、`Similarity` 保存 16 个 versor 分量，其余按 `to_array()` 顺序。检查点、球、平面的齐次约束、直线的 Plücker 关系及刚体和相似变换的子群条件 |
| `In`、`Twist`、`Wrench`、`Transform` | 前三者为 `(Frame::NAME, value)`，变换为 `(Dst::NAME, Src::NAME, group)`。逐一匹配名称，调用方需保证同一格式中的坐标系名唯一且稳定 |

群元素使用原始系数的绝对误差上限。长链复合、大平移或大幅缩放可能使有限系数超出上限。此时编码返回错误，不自动归一化。要保留这类数据，可以显式保存 PGA 的 `Motor` 或 CGA 的 `Versor`，相似变换也可以直接保存原始 `Sim3`。

## 李群

| 群 | 切向量 | 维数 |
| :--- | :--- | ---: |
| `So3` | `ω` | 3 |
| `Se3` | `[v; ω]`，平移、旋转 | 6 |
| `Sim3` | `[v; ω; σ]`，`σ = ln s` | 7 |
| `Se23` | `[v; p; ω]`，速度、位置、旋转 | 9 |

- 李群使用右扰动 `x ⊞ δ = x·exp(δ)`、`x ⊟ y = log(y⁻¹x)`。拟合和 IK 的位姿残差 `T ⊟ T* = log(T*⁻¹ T)` 是机体系误差。
- 大伴随满足 `g·exp(ξ)·g⁻¹ = exp(Ad_g ξ)`。`Se3` 的 `Ad_g = [[R, [t]×R], [0, R]]`。小伴随 `ad_ξ η = [ξ, η]`。
- 右雅可比满足 `J_r(ξ) = J_l(−ξ)`，故 `exp(ξ+δ) ≈ exp(ξ)·exp(J_r(ξ)δ)`。逆雅可比使用 `‖ω‖ < 2π` 的原始切向量。接近 `2π` 时逆病态，禁止按 `2π` 折叠角度。
- `log` 的主值角 `θ = 2 atan2(‖u‖, w) ∈ [0, π]`。四元数 `q = (w, u)` 在 `w < 0` 时翻转符号，`w = 0` 时选择 `u` 中首个非零分量为正的表示。半圈处选支确定，跨过半圈会换支。相邻样条控制点的相对旋转应小于 `π`。
- `Se23` 中记 `J = J_l^{SO(3)}(ω)`。指数为 `(exp ω, Jv, Jp)`，左雅可比为 `[[J, 0, Q(v, ω)], [0, J, Q(p, ω)], [0, 0, J]]`。两列复用 `Se3` 的 Barfoot 系数，逆矩阵将每个 `Q` 块替换为 `−J⁻¹QJ⁻¹`，对角块均为 `J⁻¹`。

## API 决定

### 类型与命名

- `liebe_core::Manifold` 定义 `boxplus`、`boxminus`。`LieGroup<DOF>` 继承它，并将切向量限定为 `Vector<S, DOF>`。`DOF` 用 const 泛型传入，不依赖 `generic_const_exprs`。李群、`Motor` 和同系 `Transform` 的单位元写作 `IDENTITY`，矩阵单位元写作 `Matrix::identity()`。
- 群乘法和作用写作 `a * b`、`g * x`，逆为 `inverse()`，反转为 `reverse()`。`adjoint()` 给出大伴随矩阵，`LieAlgebra::ad` 给出小伴随。`to_matrix()` 导出矩阵，`So3`、`Se3`、`Se23` 的 `from_matrix` 接受合法旋转块。任意矩阵到旋转的投影使用 `Rot9D`。
- `Motor::new(rotation, translation)` 和 `Se3::new(rotation, translation)` 接收 `So3` 和 `Vec3`。`Sim3::new` 的第三个参数是尺度，`Se23::new` 的参数顺序为旋转、速度、位置。`Se3`、`Sim3` 均有 `from_rotation` 和 `from_translation`。`Sim3::rigid_part` 保留 `R,t`。
- `rotation()` 返回旋转类型，`Motor::quaternion()` 返回 Hamilton 分量。`PartialEq` 比较表示，故 `q` 和 `−q` 不相等。比较旋转时可计算 `(a.inverse() * b).angle()`，比较位姿时分别检查相对平移和相对旋转。
- PGA 存储字段私有，用 `to_array` 导出，用 `from_array` 按存储顺序读入。直线用 `Line::try_from_array` 或 `try_from_plucker` 检查关联条件。`Motor::from_array` 保留原始系数，`Se3::from_motor` 作 Study 投影，`Se3::try_from_motor` 校验后保留原表示。
- 外部数据用返回 `Option` 或 `Result` 的构造器。`So3::try_from_quaternion` 接受有限非零四元数。平方范数在正规数范围时与 `from_quaternion` 逐位相等，否则先除以最大绝对分量。`Sim3::try_new` 要求所有分量有限且尺度为正。可信构造器的前提见各自 rustdoc。
- 参数按 `translation_tolerance`、`rotation_damping` 的顺序命名。收敛报告用 `converged()`，残差用 `GoalResidual` 等 `Residual` 后缀，错误类型如 `StructureError` 实现 `Display` 与 `core::error::Error`。
- 声明式规格如 `Goal`、`IkProblem` 用按值的链式构造，图和树用可变引用添加节点。`JointId` 与 `FrameId` 用 `index()` 取下标。`Tree::add` 返回 `Result<JointId, TreeError>`，`Chain::to_tree` 保留关节限位。`Screw::twist` 读出旋量，`g * screw` 变换螺旋轴。
- `liebe_solve` 根部导出 `LmOptions`、`LmSummary`、`LmTermination` 与相应的 `Alm*` 类型，拟合器和 IK 分别从 `fit`、`ik` 导入。`Problem::pattern` 给出块结构，`LinearSolver::factorizations` 统计数值分解。`PositiveScalar::value` 和 `S2::direction` 给出各自的物理量。

### 线性求解

`LinearSolver::solve` 每次分解 `H + diag(d)` 并求解一个右端项。`ReusableLinearSolver::factorize` 成功时返回借用求解器工作区的 `Factorization`，允许用同一组因子反复求解。改变原矩阵或阻尼不会改变这组因子。再次分解前必须结束借用，因此分解失败后无法继续使用旧因子。

- `Factorization::solve` 和 `solve_in_place` 把每个长度为 `n` 的连续片段视为一个右端向量，即按列排列的 `n × k` 矩阵。空切片无需求解。组装 `H` 的 `Block` 仍按行排列。
- `SparseLdlt` 默认在商图上按最小度消元。块的标量度数为自身和当前相邻块的宽度之和减一，同度时先消原编号较小的块。已有消元顺序时可用 `SparseLdlt::natural_order()`。`allocate` 缓存置换和符号分解，矩阵装配、阻尼、右端项与解始终使用原变量顺序。
- 稀疏后端按最近一次 `allocate` 的块结构复用符号分析。数值分解计数包括失败的尝试，换右端项只做代入，计数不变。

### nalgebra 与 glam

`liebe-core` 的可选 `nalgebra`、`glam` 特性独立启用，`liebe` 转发同名特性。两者均支持 `f32`、`f64`，关闭默认特性并开启 `libm` 时不需要分配器。向量和矩阵用 `From`，保留每个坐标和矩阵下标，两个外库的列主序存储在边界处转成行主序。

- 李群导出用 `From`，外部数据导入用 `TryFrom`。外库四元数的分量存储顺序为 `[x, y, z, w]`，nalgebra 的 `Quaternion::new` 参数顺序仍是 `(w, x, y, z)`。导入时按 `So3::try_from_quaternion` 归一化，保留四元数符号。刚体平移、速度和位置须有限，相似变换尺度须正且有限。
- nalgebra 的双四元数取实部 `(s, −b)`、对偶部 `(−c, −m)`，对应 PGA motor `(s, b, c, m)`。`DualQuaternion` 与 `Motor` 可以无损互换。所有 `Se3` 导入都经 `try_from_motor` 校验 Study 条件，保留原 motor 表示。用旋转和平移构造 motor 时，拒绝解包后溢出或整体下溢为零的非零平移。glam 元组按各群的 `new` 构造器顺序排列，方便保留四元数符号。
- 齐次矩阵底行必须精确匹配，`Se23` 还检查倒数第二行。相似变换从线性块 `A` 首列长度恢复尺度，先按块的最大绝对元素缩放，防止直接平方溢出或下溢。若元素有限但恢复尺度时乘积溢出，仅当 `A / MAX` 通过同一正旋转检查时取最大有限尺度 `MAX`。去尺度后检查旋转，拒绝反射、错切及非均匀缩放。

### frames 与其余模块打通

- `world_from_camera: Transform<World, Camera, G>` 先写目标系、后写源系，`G` 默认为 `Se3<f64>`。`world_from_rig * rig_from_camera` 的中间坐标系必须相同。按时间顺序可写 `rig_from_camera.then(world_from_rig)`。动态接口同样用 `FrameTree::transform(dst, src)`、`next.try_mul(previous)`。
- `In<F, X>` 标注量的坐标系。`Transform<Dst, Src, G>` 实现 `Manifold`，切向量是 `In<Src, G::Tangent>`。`transport` 将源系向量按 `Ad` 变到目标系，带坐标系的变换可以直接作优化变量。
- `Twist<F, S>` 存储 `[v; ω]`，`Wrench<F, S>` 存储 `[f; τ]`，标量默认为 `f64`。刚体变换对前者作用 `Ad`，对后者作用 `Ad⁻ᵀ`，保证 `power(twist, wrench) = v·f + ω·τ` 与坐标系无关。带坐标系的雅可比满足 `J q̇ = twist`、`Jᵀ wrench = τ_joint`。单刚体积分器的 `ExternalLoad` 采用机体系力矩和世界系力，不能把它直接当作同系力旋量。
- `Chain::in_frames::<Base, Tip>()` 生成 `FramedChain`。正运动学和 `IkProblem::for_pose` 都使用 `Transform<Base, Tip, Se3<S>>`。体雅可比在 `Tip` 系，空间雅可比在 `Base` 系。动态树通过 `Tree::kinematics(link, q)` 共享位姿和雅可比。

### 机器人模型

- `liebe::model::RobotModel<S>` 在 `no_std + alloc` 下从内存中的 XML 导入固定基座机器人。可选 `urdf` 使用精确锁定的 `roxmltree`，仅启用源位置记录。URDF 以根连杆系为世界系，按广度优先顺序给活动关节编号，同一父连杆下沿用 XML 中的关节顺序。
- 独立的 `mjcf` feature 和 `urdf` 共用 XML 解析器。`RobotModel::try_from_mjcf` 以 `world` 为根，按 [MJCF](https://mujoco.readthedocs.io/en/stable/XMLreference.html#body-joint) 的刚体深度优先顺序编号。同一刚体内的转动与滑动关节按声明顺序串联，中间关节使用零惯量，最后一个关节承载该刚体的惯量。局部关节运动 `exp(Aᵢ(qᵢ − refᵢ))` 的常量因子 `exp(−Aᵢ refᵢ)` 右乘到初始位姿上，限位仍对应绝对坐标 `qᵢ`。角度默认从度转到弧度，滑动量保持原单位。
- MJCF 支持 `quat`、`axisangle`、`euler`、`xyaxes` 和 `zaxis`。欧拉轴小写表示随体旋转，大写表示绕父坐标轴旋转。`zaxis` 取从正 z 轴出发的最短旋转，精确反向时绕正 x 轴转半圈。`diaginertia` 与惯性系姿态配合使用，`fullinertia` 按 `xx yy zz xy xz yz` 指定质心处沿刚体坐标轴的张量。需要默认类、从几何体推算惯量、外部包含文件或其他未支持的物理语义时，导入返回 `ModelError`。
- 零位姿 `Mᵢ = M_parent · parent_from_link`，空间螺旋轴 `Sᵢ = Ad_{Mᵢ} Aᵢ`。URDF 的 RPY 为 `R_z(yaw) R_y(pitch) R_x(roll)`。`Tree` 存位置限位，其余限位作为元数据读取。连续关节角度无界，固定关节不增加坐标。命名的固定连杆用 `LinkFrame` 保留相对最近活动连杆或世界的变换。
- 固定连杆的惯量累加到最近活动连杆，基座及其固定件单独保存在世界系。记累加坐标系为 `A`。先合成 `A_from_com = A_from_link · link_from_com`，再按 `G_A = Ad_{com_from_A}ᵀ G_com Ad_{com_from_A}` 换系，避免两次平行轴移位的大项相消时丢失质心惯量。缺少惯性信息的连杆按零惯量处理，调用 ABA 前须确保关节空间质量矩阵正定。导入器不读取网格、外观或碰撞几何。

### 样条

`CubicSpline<G, DOF, P = G>` 的控制点可以带坐标系。`So3Spline`、`Se3Spline`、`Sim3Spline` 固定切空间维数。`Knots` 的 `point_count()` 和 `segment_count()` 分别统计控制点和区间，`SegmentTime { segment, u }` 表示局部时间。`Segment`、`SplitSegment` 在四个控制点上求值，拟合器复用同一实现。

- `CubicSpline::new` 与 `SplitSe3Spline::new` 的第一个参数是 `Knots`。外部时间戳用 `try_evaluate`、`try_sample` 或 `Knots::try_locate`，越界或 NaN 时返回 `None`。普通查询越界时调试构建 panic，发布构建截到端点，NaN 时间仍得到 NaN。
- 累积样条的速度、加速度在机体系，控制点导数分别写作 `pose_jacobians`、`velocity_jacobians`、`acceleration_jacobians`。分离样条的 `attitude()` 返回旋转样条，导数块用 `rotation_jacobians`。角速度、角加速度在机体系，`linear_velocity`、`linear_acceleration` 在世界系，`specific_force(g) = Rᵀ(p̈ − g)` 在机体系。

## 批处理

`liebe_core::batch` 用结构数组（SoA）保存数据，每个坐标一列。`from_aos`、`to_aos` 负责交错布局转换，输入只需满足普通 `&[S]` 的对齐要求。内核先检查列长，再用 `as_chunks` 切块，让编译器消除循环内的边界检查。

- `Lanes` 让标量与向量共享 `series` 系数和四元数公式。标量 `select_with` 只求所选分支，SIMD 对每个 lane 选择。开启 `simd` 后，`So3Batch::exp` 和 `So3Batch::log` 用显式向量处理完整块，有 AVX 时宽 256 位，否则 128 位，尾部按标量处理。其余内核包括 `Vec3Batch::transform_each` 都由 LLVM 选择向量宽度和展开方式。性能数据见[批处理基准](benchmarks-batch.md)。
- 同一构建中，逐元素 `rotate_each`、旋转复合、`exp`、`log`、`transform_each` 与标量路径保持逐位一致。超越函数逐 lane 调用 `Scalar`。`Scalar::sin_cos` 保留 `#[inline(never)]`，避免不同调用点的三角函数融合造成 1 ulp 差异。只有 `std` 和目标指令集 `fma` 同时启用时才使用融合乘加。
- 用单个旋转或 motor 变换整批点时先转矩阵，按输入量级检查数个 ulp 的舍入误差。标量实现与外部库的对比见[旋转基准](benchmarks.md)。

### Python 输入策略

[Python 绑定](../bindings/liebe-py/README.md)提供 `so3`、`se3`、`sim3`、`rot`、`pga`、`frames`、`spline`、`kinematics`、`fit`、`ik` 和 `torch`。NumPy 的 `se3` 为 `[..., 7] = [w, x, y, z, tx, ty, tz]`，`sim3` 追加尺度 `s`。前导维广播，全部输入为 `float32` 时按该精度计算，其余情况使用 `float64`。

- `se3.new`、`sim3.new` 保留所给四元数分量，后者还检查正有限尺度。读取对应变换进行计算时，Rust 内核归一化有限非零四元数并检查平移。任一行无效都会使整批抛出 `ValueError`。原始 PGA motor 保留输入尺度，显式归一化用 `pga.normalize`。
- SO(3) 的指数、对数、复合、逆和向量旋转，以及 `se3.act` 使用 Rust 批处理内核。`se3.act` 的舍入与 PGA 点夹乘的前三个分量一致，可能与标量 `Se3 * Vec3` 有末位差异。
- `pga.motor_new` 构造刚体 motor，`pga.act_point`、`act_line`、`act_plane` 作用于对应对象。`rot.rot6d_from_matrix` 读取矩阵前两列。`liebe.torch.so3_exp_matrix`、`so3_log_matrix` 使用 `3 × 3` 旋转矩阵，`se3_exp`、`se3_log` 使用 `4 × 4` 齐次矩阵。
- `frames.FrameTree` 使用树内整数 ID 和 `float64` 位姿，单次设置一条父子边。根无父边，跨树查询和修改根节点会抛出 `ValueError`。
- `spline` 由控制点决定精度，时间、样条值、速度、加速度和右扰动雅可比沿用该精度。拒绝重合节点和步长平方倒数溢出。
- `kinematics` 的链和树使用双精度，前向运动学与雅可比支持动态关节数。阻尼最小二乘按关节数分派至 1 到 40 的静态实现。
- `fit` 复用 `liebe-solve` 的稀疏 LM 与鲁棒损失。支持异步位姿、位置、部分速度和 IMU 观测。仅给导数数据时，需要另加锚点约束绝对位姿。
- `ik` 按链或树的快照构造不可变问题，使用双精度。多初值求解按输入顺序逐行尝试，代价相同时保留最早的解。

## 逆运动学与约束

### 几何任务

`liebe::kinematics::task` 为优化 IK 与微分 IK 提供同一份几何残差和机体系雅可比。局部点 `x` 的导数为 `[R, −R[x]×]`，再乘体雅可比得到关节导数。

| 目标 | 残差维数 | 定义 |
| :--- | ---: | :--- |
| `Goal::axis` | 5 | 连杆原点到目标位置的位移，加局部 `+z` 对准世界方向的角误差。`axis_with` 可指定其他局部轴，绕该轴的转动自由 |
| `Goal::look_at` | 2 | 机体系局部轴对准 `Rᵀ(target − p)` 的方向 |
| `Goal::on_line` | 2 | 单位方向 `d` 和同比缩放的矩 `m` 确定最近点 `d × m`，把点差投影到 `d⊥` |
| `Goal::on_plane` | 1 | 点 `Tx` 到平面的有符号距离 `(n·Tx + d)/‖n‖` |
| `Goal::relative` | 6 | 令 `C = T_a⁻¹ T_b`，则 `r = log((a_from_b)⁻¹ C)`，`J_b = J_r⁻¹(r)`，`J_a = −J_b Ad_{C⁻¹}`，共同祖先的运动抵消 |

方向残差使用单位向量 `a,b`，将 `a × b` 投影到固定切平面的正交基 `B` 上，按 `θ/sin θ` 缩放到弧度。`axis` 的基在世界目标方向的垂面，`look_at` 的基在局部轴的垂面。裸叉积的模长在 `π/2` 处导数为零，在 `π` 处又降到零。缩放后模长为 `θ`，同向时取零，精确反向时选第一条子午线并给出单侧斜率。零方向、理想几何目标或与连杆原点重合的注视点没有有效残差，返回非有限分量。

### 位置 IK 与等式约束

- `Chain::solve_ik` 用阻尼最小二乘。解析 6R 中 `ThreeParallel`、`SphericalWrist` 先检查构型。一般位置的 6R 用 `liebe_solve::ik::General6R` 对 48 条起始路径做参数同伦延拓，实根经正运动学验证，最多 16 个解。
- `SphericalWrist` 解第 4–6 轴共点的非退化六轴臂，用 SP5 定位腕心。`ThreeParallel` 要求第 2–4 轴平行或反平行，用 SP6 联立位置和方向的高度求解第一、五关节，允许第 5–6 轴偏置。两者保留 PUMA 和 UR 特化，最多返回八支，忽略限位。腕极点的连续解族只取代表，附近按位姿误差验解。
- `SevenSrs` 要求第 1–3 轴共点于肩 `s`，第 5–7 轴共点于腕 `w`，第 4 轴不经过这两个中心。臂角 `ψ` 取移动肘轴 `k₄` 相对肩腕方向 `u` 的 `u × k₄` 方位角，平行时用上臂投影。方位零点由 `e₃` 到 `u` 的最短旋转把 `e₂` 带到垂面，南极取 `e₂`。肩腕中心重合时臂角未定义，Franka Panda 一类偏置腕不适用。
- `SevenSrs::solve` 固定臂角，忽略限位，返回至多 `2 × 2 × 2` 个分支。在球关节奇异处每个连续族取一个代表。`solve_with_limits` 在限位中选整圈等价角。`feasible_psi` 按限位交点和分支端点切分 `[−π, π]`，返回有序、不相交的闭区间，保留孤立可行角，跨越 `±π` 的区间拆开表示。
- `SevenOffset` 采用 [He 与 Liu (2021)](https://doi.org/10.1109/ICCMA54375.2021.9646185) 的第七轴参数，适用于 Franka Panda。第 1–3 轴共点于 `s`，第 5、6 轴交于 `w`，第 4 轴避开这两点。第 7 轴可任意偏置。固定 `q₇` 后，令 `G = T* M⁻¹ exp(−S₇ q₇)`，由 `‖G w − s‖` 解肘角，再把 `R_Gᵀ(G w − s)` 经第 6、5 轴转到肘系的肩腕向量，最后分解剩余的球肩转动。两种肘形、两种腕形、两种肩姿给出至多 8 组解。`solve_with_limits` 保持给定的 `q₇`，为前 6 轴选择限位内的整圈代表。腕部有一轴自由时按肩部角界和分支端点选可行代表。肩腕重合时此分解无定义。
- `IkProblem::solve_multistart` 用 `Arc` 共享只读模型。启用 `rayon` 时并行求解，关闭时顺序求解。非 NaN 代价优先，再按代价从小到大、输入序号从小到大选解，全为 NaN 时保留第一个结果。起点元素须满足 `Send`，距离查询须满足 `Send + Sync`。
- `Goal` 的权重乘在残差上，代价按权重平方缩放。`Problem::add_constraint` 登记必须为零的 `Constraint`。IK 用 `constraint` 配合 `solve_constrained`，例如以双手相对位姿为硬约束，箱子位姿为软目标。约束权重须正且有限，影响可行性判定的尺度，不能使用鲁棒核。普通 `LevenbergMarquardt::solve` 对含硬约束的问题会 panic。
- `AugmentedLagrangian` 让内层 LM 最小化 `F + μ‖c + λ/μ‖²/2`，与增广目标只差常量。外层更新 `λ ← λ + μc`，违反量 `‖c‖∞` 下降不足时提高罚因子。内层收敛且满足可行性容差才算成功。报告的 `final_cost` 为原始目标，`violation` 为约束违反量。
- LM 只有接受的步才能触发步长判停。遇到舍入导致的拒绝时，须已有接受步、`ν = 2` 且预测下降量的绝对值小于等于相对代价容差乘当前代价，才能按代价收敛。后续拒绝会增大阻尼，步长变小不足以证明收敛。ALM 跨乘子更新保留已有接受步的记录。

### 带限位的全局 IK

`liebe_solve::ik::global::GlobalIk`（可选 `clarabel`，仅 `f64`）最小化末端弦距离
`‖[w(R − R*) | t − t*]‖_F`。旋转权重 `w ≥ 0`，为零时只匹配位置。
关节域为有限闭盒，允许固定关节。实数模型的常数取自 `Screw::twist()` 和
`Se3::to_matrix()` 的浮点分量，正运动学采用实数矩阵指数积。

- 对每个子盒做一阶展开，用旋转的等距性界定二阶余项。所得像集包含在仿射盒
  `a + Bx` 与半径 `ρ` 的球之和内，其中 `‖x‖∞ ≤ 1`。Clarabel 用系数区间的中点求仿射盒到原点的距离。
  对任意非零方向 `y`，用 `(a·y − ‖Bᵀy‖₁)/‖y‖ − ρ` 与零的较大者作为下界。
  对偶解和单轮坐标下降后的仿射残差都提供方向，用完整区间分别核验，保留较强的界。
- 可行关节位置给出上界，子盒下界至少等于父盒下界。优先二分下界最小的盒。
  `verify` 从限位重新分割，重算全部方向界和可行点上界，核验过程中无需运行锥求解器。
  `converged()` 只表示全局绝对界差达标。正下界证明该目标无法精确达到。
- 区间运算在每次浮点运算后向外舍入。为避免依赖系统三角函数的最后几位，
  对 `qS` 在 `t = 2⁻²⁷` 上用积分不等式包围，再用倍角恒等式恢复到 `t = 1`。
  单位角度下，一次积分的初始截断误差至多为 `t·2⁻⁵⁴`。角度很大或关节很多时，
  包络会变宽，若端点溢出则返回 `GlobalIkError::NonFinite`。耗尽分割预算或已无可表示的中点时，保留未闭合的界差。

### 微分 IK 与分层 QP

- `DifferentialIk` 每个控制周期共享一次正运动学，令 `v = q̇`，`eᵢ = −rᵢ(q)`，最小化 `Σ wᵢ‖Jᵢv − kᵢeᵢ‖² + λ‖v‖²`。这里 `wᵢ` 直接乘平方项。`solve` 返回速度和报告，`task_errors()` 按输入顺序给出积分前的无权残差范数。
- 限位给出 `β(q_min − q)/dt ≤ v ≤ β(q_max − q)/dt`。它与显式速度界、`v_prev + dt·[a_min, a_max]` 取交集，另可给出线性不等式。按 `q ← q + v dt` 积分后重建控制步。
- `differential::qp` 面向 `N ≤ 40`，栈空间为 `O(N²)`。对偶有效集先把原点投影到可行域，再由原始有效集在当前面的零空间求解 `ZᵀHZ`。带主元 LDLᵀ 区分半正定平坦方向与无界下降方向。投影与最小化均以 `‖Q_free a‖ > τ ‖a_动‖∞` 判断独立性，`a_动` 只保留未被当前面固定的坐标分量。步长受第一个独立阻塞行限制，依赖行在退化顶点的舍入斜率不触发换面。到达面上最小值时，负乘子超出误差界才释放该行，按 Bland 规则优先释放原行号最小者。
- 当前面自由行缩放后记为 `B`，取 `B H Bᵀ = L D Lᵀ`。若前代后的梯度误差界为 `e`，则正主元子空间上的牛顿步给有效行梯度带来至多 `abs(Q₁ H Bᵀ L⁻ᵀ) D⁻¹ e` 的舍入误差。仅当刚释放的行立即再次阻塞时，才将该误差界传入当前面所有乘子的三角回代，避免半正定目标在同一边界反复换面，同时保留弱负乘子正常释放的机会。
- `solve_hierarchy` 从高到低逐层求解。每层保留相同的安全约束，并把已完成的正权任务写成永久有效等式 `Jᵢv = Jᵢvᵢ`。即使目标不可达也能保持整条任务残差。锁定行用正交基压缩到至多 `N` 行，下一层用 `solve_from` 从上一层解启动。阻尼只参与本层选解，设为零可得到无正则的最小二乘。

### 闭链

`liebe_solve::ik::closed::ClosedChain` 按切开后的树排列关节坐标。球铰约束两端点重合，无质量杆使用 `(‖d‖² − ℓ²)/(2ℓ)`，焊接使用 `Goal::relative` 的六维残差。组装与 IK 复用 ALM 等式，线性化得到 `C = ∂c/∂q`。取行空间正交基 `uᵢ`，则切空间投影 `P = I − Σ uᵢuᵢᵀ`，投影雅可比为 `JP`。

动力学同时满足 `M q̈ + h = τ + Cᵀλ`、`C q̈ = −Ċq̇`。写 `q̈ = a₀ + Zz`，其中 `a₀` 为最小范数特解，`Z` 张成 `ker C`，求解 `(ZᵀMZ)z = Zᵀ(τ − h − Ma₀)`。约化质量矩阵须正定。最后逐行复查加速度，防止奇异位置遗漏二阶约束。模型只含理想双边约束，不处理撞击或关节止挡。时间积分后应重新组装并投影速度。

## 多体时间积分

`dynamics::multibody::GeneralizedAlpha` 对固定基座的 `ℝⁿ` 和浮动基座的 `SE(3) × ℝⁿ` 用同一套定步长公式。采用 [Brüls、Cardona 和 Arnold (2012) 第 4 节式 (27)–(32)](https://orbi.uliege.be/handle/2268/119869) 的开链情形。以 `v` 表示广义速度，基座的前六维为机体系 `[v; ω]`。步末物理加速度 `v̇′` 由 ABA 与步末时间、构型和速度下的载荷隐式确定。基座力旋量和各连杆力旋量在各自的局部系表达。

- [Chung 和 Hulbert (1993)](https://doi.org/10.1115/1.2900803) 的高频谱半径 `ρ∞ ∈ [0, 1]` 给出 `αₘ = (2ρ∞ − 1)/(1 + ρ∞)`、`α_f = ρ∞/(1 + ρ∞)`、`β = 1/(1 + ρ∞)²` 和 `γ = ½ + α_f − αₘ`。取 1 时退化为平均加速度法。
- 算法加速度初始为 `a₀ = v̇₀`，满足 `(1 − αₘ)a′ + αₘa = (1 − α_f)v̇′ + α_f v̇`。速度为 `v′ = v + h[(1 − γ)a + γa′]`。位移为 `δ = h v + h²[(½ − β)a + βa′]`，关节直接相加，基座右乘 `exp(δ_base)`。
- 初猜取 `δ = h v`，据式 (30)–(32) 反解初猜速度与加速度。牛顿迭代按表 1 增量修正位移和速度，减少刚性振动下的相消。时间用 Kahan 补偿累加。仅在步末残差收敛后更新状态、时钟和两种加速度。共用端点沿用上一步的物理加速度，载荷函数在同一状态必须给出同一结果。碰撞、关节止挡和闭环约束不在本积分器的范围内。

## 浮动基座

`liebe::dynamics::multibody::FloatingBase` 把 `Multibody` 中所有无父关节的分支接在同一个刚体上，保留树的关节序号。基座惯量、零位螺旋轴和连杆零位位姿用 `Base` 系表示，重力用 `World` 系表示。空树对应单个自由刚体。

- 构型为 `(world_from_base, q)`。记 `T = (R, p)`，则速度为 `(V, q̇)`，其中 `V = T⁻¹ Ṫ = [v; ω]`，`v = Rᵀ ṗ`。加速度用机体系分量的导数 `V̇ = [Rᵀ p̈ − ω × v; ω̇]`。基座力旋量在基座原点按基座轴表示，外加连杆力旋量在各连杆原点按连杆轴表示。
- 雅可比、质量矩阵和质心动量矩阵均按 `[v; ω; q̇]` 排列。逆动力学从 `V̇ − [Rᵀg; 0]` 开始递推。正动力学用 ABA 消去关节，在基座求解六维正定系统，再向下回代。主元非正、未通过下表的数值秩检查或结果非有限时返回 `None`。
- 关节向父节点传递的惯量为 `Iᴬ − (U/√D)(U/√D)ᵀ`，先缩放再作外积，避免中间量达到质量的平方量级。为避免秩亏方向因消元顺序不同被误判为可解，按每个坐标最后消元时的 Schur 补 `1/(M⁻¹)ᵢᵢ` 判定。基座顺应度取凝聚惯量的逆，固定时取零。向下递推 `P = X C_parent Xᵀ`，令 `u = U/D`，`A` 为局部关节轴，则 `(M⁻¹)ᵢᵢ = 1/D + uᵀPu`，`C_i = (I − Auᵀ) P (I − Auᵀ)ᵀ + AAᵀ/D`。只保存各连杆的六维顺应度，总开销为 `O(n)`。
- 质心动量在质心处按世界轴表示。先在基座系计算总惯量和质心，再平移到质心并旋转坐标轴，避免世界坐标很大时的相减损失。[独立测试](../crates/liebe/tests/floating.rs)用空间指数积的中心差分、右扰动下的拉格朗日方程和零重力下的动量守恒核对。

## 相机标定

`liebe_solve::calibration::camera::Pinhole` 采用无偏斜针孔模型。相机系的 `+x` 向右、`+y` 向下、`+z` 向前。仅投影有限且 `Z > 0` 的点。令 `q = (X/Z, Y/Z)`、`s = q·q`、`d = (p₂, p₁)`，Brown–Conrady 畸变后的归一化坐标为 `q′ = (1 + k₁s + k₂s² + k₃s³ + 2d·q)q + sd`，像素为 `π = diag(fₓ,fᵧ) q′ + c`。

- 内参切向量依次为 `[δ ln fₓ, δ ln fᵧ, δcₓ, δcᵧ, δk₁, δk₂, δk₃, δp₁, δp₂]`。焦距使用 `PositiveScalar` 的乘法更新，其余量用加法。初始畸变为零时仍可估计五项系数。
- `Reprojection` 的残差为 `W(π(camera_from_world · P) − z)`，其中 `W` 为平方根信息矩阵，默认取单位矩阵。记 `J = W ∂π/∂P_camera`，对位姿右扰动的导数为 `J[R, −R[P]×]`，对世界点的导数为 `JR`。标定时用 `Problem::fix` 固定已知的标定板坐标。联合优化自由点和位姿时需另行固定世界系与尺度。
- 无效深度、非有限值和投影溢出由检查接口返回 `CameraError`。因子用 NaN 标记无效投影，LM 拒绝这样的试探步，初值无效则报告 `LmTermination::NonFinite`。

## 状态估计

`liebe::estimation::InEkf` 的 `Se23` 状态包含机体到世界的旋转、世界系速度和位置。重力已知，IMU 偏置由调用方预先校正。协方差对应右不变误差 `ξ = log(X X̂⁻¹) = [δv; δp; δθ]`，故校正左乘 `exp(δ) X̂`。从常用机体系右扰动转换时用 `P = Ad_X̂ P_body Ad_X̂ᵀ`。

- `predict` 在正有限步长内将机体系比力 `f` 和角速度 `ω` 视为常量，积分 `Ṙ = R[ω]×`、`v̇ = g + Rf`、`ṗ = v`。噪声矩阵表示独立样本 `[f; ω]` 的协方差。若给的是白噪声谱密度 `Q`，区间平均样本使用 `Q/dt`。
- 同输入下的无噪声误差满足 `δθ̇ = 0`、`δv̇ = g × δθ`、`δṗ = δv`。因 `A³ = 0`，转移矩阵 `Φ = I + A dt + A² dt²/2` 只依赖重力和时间。IMU 噪声映射和位置观测雅可比仍依赖估计值。
- `update_position` 接收独立世界系位置观测，`H = [0, I, −[p̂]×]`。用 Joseph 形式更新协方差，再以 `J_l(δ)` 把协方差移到校正后的切空间。预测或校正失败时保留旧估计。
- `FootContact::try_new` 用腿部串联链的正运动学计算接触点 `y = T(q)x`，这里 `T` 把足端系映到 IMU 系，`x` 是足端系中的接触偏置。体雅可比左乘 `[R_T, −R_T[x]×]` 得 `J`。每次观测把独立的编码器样本协方差 `Q` 映到世界系 `R̂JQJᵀR̂ᵀ`，保留关节间相关性。
- `InEkf::update_contact` 使用外部提供的世界接触点 `d` 和独立测量噪声，新息 `d − p̂ − R̂y` 的雅可比是 `[0, I, −[d]×]`。单个锚点只提供三个约束。摆动时跳过该足，不能将滤波器自己算的落脚点当成独立地标反复输入。
- `InEkf::touchdown` 在无已知锚点时进入单支撑 `Stance`，以世界系杆臂 `u = d − p` 扩充状态，误差顺序为 `[δv; δp; δθ; δu]`。落脚样本只初始化杆臂及协方差。支撑期假定接触点固定，保留全部互协方差。`lift_off` 取导航状态的边缘分布。只有 IMU 和相对接触时，整体平移与绕重力方向的转动不可观。
- [一致性测试](../crates/liebe/src/estimation/tests.rs)在相同的 400 条独立轨迹上比较 InEKF 和普通 EKF。每条取末帧 `NEES = ξᵀP⁻¹ξ`，九维状态的理论均值为 9，样本均值容许偏差为 `4√(18/400)`。[腿式里程计](leg-odometry.md)在 400 次独立的换脚仿真中复用同一判据，比较纯 IMU、未知落脚点和外部锚点的末帧误差。

## 位姿图优化

`liebe_solve::global::SeSync` 采用 [Rosen 等的 SE-Sync](https://david-m-rosen.github.io/publication/sesync-ijrr/SESync-IJRR.pdf)（式 20–24、39）。`PoseGraph::add(i, j, measured, κ, τ)` 的观测近似 `Tᵢ⁻¹Tⱼ`，代价为 `Σ κ‖Rᵢ R̃ − Rⱼ‖²_F + τ‖tᵢ + Rᵢ t̃ − tⱼ‖²`。要求图非空且连通、两种权重均为正有限值。结果以 `T₀ = I` 固定参考系。

令 `Zᵢ = Rᵢᵀ`，`(VZ)ₑ = t̃ᵀ Zᵢ`，`(Bt)ₑ = tⱼ − tᵢ`，删去 `t₀` 列，`Ω = diag(τ)`。每次求解只分解一次 `H = BᵀΩB`。各阶按列复用该分解求 `t = H⁻¹ BᵀΩVZ`，由边残差计算 `QZ = LZ + VᵀΩ(VZ − Bt)`。Shonan 阶梯和舍入后的三维精修使用同一算子。Lanczos 使用 `(Q − Λ)/κ_max`，避免只因权重变小就提前停步，返回的 Ritz 值再乘回 `κ_max`。

检验证书时保留平移，按节点交错排列旋转与平移。仅旋转块减去 `Λᵢ = sym((QZ)ᵢ Zᵢᵀ)` 并加移位 `sI`。由于 `H ≻ 0`，完整矩阵正定等价于 Schur 补 `Q − Λ + sI ≻ 0`，于是 `tr Λ − 3ns` 是对偶下界。舍入并恢复平移后按返回位姿的实际代价重新验证。`PoseCertificate::witness()` 给出通过检验且下界最高的 `(Λ, s)`，方便独立复核。若松弛不紧，保留提升阶的下界，返回位姿仍需通过自己的检验。单节点图的代价恒为零，直接认证。

## 手眼标定

`liebe_solve::calibration::HandEye` 将一次同步测量表示为 `(Aᵢ, Bᵢ)`。相对运动用 `ax_xb` 求 `Aᵢ X = X Bᵢ`。绝对位姿用 `ax_yb` 求 `Aᵢ X = Y Bᵢ`，例如 `A = base_from_hand`、`B = world_from_camera`，此时 `X = hand_from_camera`、`Y = base_from_world`。从绝对位姿转成相对运动时，两边都取 `Tᵢ⁻¹ Tⱼ`。

- 旋转块按行展平，`Kᵢ = R_Aᵢ ⊗ R_Bᵢ` 表示 `Z ↦ R_Aᵢ Z R_Bᵢᵀ`，因此半圈处无需选择四元数符号。两种方程分别取 `P = I` 或 `P = mean(Kᵢ)`，后者消去未知的 `R_Y`。取 `Σ (Kᵢ − P)ᵀ(Kᵢ − P)` 的最小特征向量，按行恢复矩阵并选择正行列式的符号，再通过极分解得到 `R_X`。将 `P vec(R_X)` 投影到旋转群得到右侧的旋转 `R`。
- 令 `dᵢ = R t_Bᵢ − t_Aᵢ`。相对运动解 `(R_Aᵢ − I)t_X = dᵢ` 的最小二乘，绝对位姿解 `(R_Aᵢ − R̄_A)t_X = dᵢ − d̄`，再恢复 `t_Y = R̄_A t_X − d̄`。均值用逐项增量更新，使重复观测的中心化结果精确为零。初值的累加与分解统一用双精度，结果和精修使用输入精度。
- `refine` 最小化 `½ Σ ‖rᵢ‖²`，其中 `rᵢ = log((Y Bᵢ)⁻¹ Aᵢ X)`。平移用输入单位，旋转用弧度。右扰动导数分别为 `J_r⁻¹(rᵢ)` 和 `−J_l⁻¹(rᵢ) Ad_{Bᵢ⁻¹}`。当 `Y = X` 时，同一变量累加两个块。可将 `HandEyeFactor` 单独加入带鲁棒核或其他观测的 `Problem`。

## 数值阈值（`Scalar`）

`ε` 表示当前标量的 `EPSILON`。按闭式的抵消误差选分支，所有消除可去奇点的系数都放在 [`liebe_core::series`](../crates/liebe-core/src/series.rs)。调用处不得自行给角度加经验阈值。

| 常量 | f64 | f32 | 用途 |
| :--- | :--- | :--- | :--- |
| `SMALL_EPS_LOW` | `1e-4` | `1e-2` | `sinc`、`expm1(x)/x` 等稳定比值只需避开 `0/0`。`atan2(y,x)/y` 在 `0 ≤ y < x·LOW` 时按 `y/x` 展开 |
| `SMALL_EPS_HIGH` | `1e-1` | `5e-1` | `(θ − sin θ)/θ³`、`(sin θ − θ cos θ)/θ³`、`γ(θ)` 的闭式有抵消，级数保留到 `θ⁶` |
| `STUDY_TOL` | `1e-11` | `1e-5` | `Se3::try_from_motor` 要求两项 Study 残差的绝对值各不超过该值，且平移有限。校验 β 时将乘积及其舍入误差作补偿累加，避免大平移量相消掩盖无效输入 |

`(1 − cos θ)/θ² = ½ sinc²(θ/2)`，用半角公式可避免相减。`θ − sin θ` 的闭式相对误差约为 `6ε/θ²`，在 `θ = 1e-4` 处双精度只剩约 7 位有效数字。平衡截断误差与舍入误差后，双精度在 `0.1` 附近切换，误差量级约 `1e-13`，单精度在 `0.5` 切换。等于切换点时取闭式。

### Barfoot 系数与相似变换

- `Se3` 和 `Se23` 的 `Q` 块中 `c₂ = (θ − sin θ)/θ³` 用 `SMALL_EPS_HIGH`。`c₃`、`c₄` 的闭式相对误差约 `ε/θ⁴`，在 `θ = 0.1` 处只剩约 10 位有效数字。`|θ| < 1` 时各取 8 项阶乘级数，`c₃ = Σ (−θ²)ⁿ/(2n+4)!`、`c₄ = Σ (n+1)(−θ²)ⁿ/(2n+5)!`。到 `θ = 1` 仍有机器精度，区间外的闭式误差约在 `80ε` 以内。
- `Sim3` 的平移因子 `W = A I + B[ω]× + C[ω]×²` 依赖 `z = σ + iθ`。令 `φ(z) = (exp z − 1)/z`，则 `A = φ(σ)`，`B = Im φ(z)/θ`，`C = (A − Re φ(z))/θ²`。闭式在原点附近会给 `C` 引入约 `ε/|z|²` 的相对误差。`|z| < 1` 时用无除法的幂级数递推求 `B,C`，双精度取 20 项、单精度取 12 项。圆外用闭式，先提出 `exp σ`，避免形成易溢出的 `σ exp σ`。求逆前先缩放 `W`，再用 Cramer 法则。
- `Sim3` 的 `J_l(ζ) = Σ ad_ζⁿ/(n+1)! = [[W, Q, c], [0, J, 0], [0, 0, 1]]`。`Q` 与 `c` 的闭式涉及指数函数在 `0, σ, σ ± iθ` 上的差商。单位圆外仍有 `θ → 0` 或 `σ → 0` 导致的节点重合，因而采用缩放平方。对有限模长平方反复减半切向量，直到 `|z| ≤ ½`，用 Horner 法求 `φ(ad)` 的 Taylor 级数，双精度取 14 项、单精度取 8 项。每轮按 `J_l(2ζ) = ½(I + Ad(exp ζ)) J_l(ζ)` 倍增，并把群元素平方。模长平方非有限时不进入减半循环。逆矩阵为 `[[W⁻¹, −W⁻¹QJ⁻¹, −W⁻¹c], [0, J⁻¹, 0], [0, 0, 1]]`，其中 `J⁻¹` 用 SO(3) 闭式。

### 非 series 阈值

以下判断处理几何退化、求解精度和舍入误差。新增阈值需在此登记，并在实现旁注明依据。

| 位置 | 判据或默认值 | 依据 |
| :--- | :--- | :--- |
| CGA `Point` | `abs(X·X) ≤ √ε (‖x‖² + 2 abs(w i))`，所有分量有限，权重 `w ≠ 0` | `X = x + w e0 + i ei`。按欧氏分量的二进制幂缩放各项，保护极端尺度下的零范数判定 |
| Serde 读写 CGA 圆、点对 | 二向量 `B` 或点对的对偶二向量非零，`‖⟨B²⟩₄‖∞ ≤ √ε ‖B‖∞²` | 简单性等价于 `B ∧ B = 0`，先缩放再用乘法表取四阶分量 |
| Serde 读写 CGA 变换 | 刚体要求无 `e0` 项并通过 PGA 的 Study 检查。相似变换要求 `e01, e02, e03, e0123` 全零，`‖V Ṽ − 1‖∞ ≤ STUDY_TOL`，正有限尺度且平移有限 | 排除改变无穷远点方向的分量。旋转与膨胀先取和差再乘，避免大数平方相减把非单位范数舍入为 1。平移对应的 `e123i` 项用八项补偿内积，保留小系数乘大平移的贡献 |
| 外部旋转矩阵 | `det R > 0` 且 `maxᵢⱼ abs((RᵀR − I)ᵢⱼ) ≤ 32ε` | 容纳四元数归一化、转矩阵、提取统一尺度及三项点积的舍入误差 |
| PGA `Line` | `abs(d·m) ≤ tol ‖d‖ ‖m‖`，输入有限，`tol ≥ 0` | 分别按二进制幂缩放方向与矩，避免极端尺度下的溢出或下溢。Python 在提升精度前取 `√ε`，Rust 绑定复检用 `2√ε_f32` 以容纳提升前的舍入 |
| `Rot6D` | `a₁ = 0` 或 `‖u₂‖ ≤ ε‖a₂‖` 时使用备用方向 | 先按 1 范数缩放，再求方向。第二列投影两遍以消除近共线的残量，退化分支的对应梯度为零 |
| `symmetric_eigen` | 非对角部分的 Frobenius 范数不超过矩阵范数的 `ε` 倍时停止，至多 64 轮 | 分别按矩阵和主元块的二进制指数缩放判据与旋转比，保留原矩阵的微小元素。直接累计严格上三角的平方和，避免溢出、下溢和消减 |
| `Svd3` | `σᵢ ≤ ε σ₁` 视为零奇异值，`abs(⟨a_p,a_q⟩) ≤ ε‖a_p‖‖a_q‖` 时跳过该次 Jacobi 旋转，最多 16 轮 | 先按二进制幂缩放矩阵以保护平方范数，零奇异方向补成右手系 |
| `Rot9D` 的 VJP | `σ̃ᵢ + σ̃ⱼ` 的下限为 `√ε max(σ₁,1)` | 投影不唯一时限制 Sylvester 方程中的梯度放大 |
| 配准与弦均值 | `σ₂ ≤ √ε σ₁` 时报告 `Degenerate` | 绕主方向的旋转误差约为 `ε σ₁/σ₂` |
| 手眼标定 | 旋转正规矩阵的最小两个特征值之差、平移正规矩阵的最小奇异值须分别大于 `√ε σ_max + n(64ε)²`。确定符号后，旋转投影要求正行列式且 `σ_min > √ε σ_max` | `n` 为测量对数。相对项限制病态方向的误差放大，绝对项扣除近重复旋转经乘法、中心化后每对数十个 ulp 的舍入能量 |
| `align::mean` | `L = 1 + maxᵢ ‖xᵢ ⊟ x‖`，默认步长容差 `64εL`，最多 100 步。步长不再下降且不超过 `√εL` 时也停止 | 适配数据尺度，识别不动点迭代的舍入下限 |
| IK-Geo 子问题 | 角度容差 `√ε`，长度相对 `1 + ‖p‖` | 给正运动学的舍入留出余量，近原点时仍有绝对容差 |
| SP5、SP6 整臂 | 谐波系数逐行按 1 范数缩放，以 `√ε` 判秩。至多三次 2×2 Newton 修正且须残差下降。SP2 半弦长大于小圆半径的 `√ε` 倍且大于 `64ε` 时分两支。SP6 在 `√ε` 邻域用横向分量恢复重根，`64ε` 内视为共轴 | 近极点的高度差是横向分量的平方量级，直接相减会丢失小圆。组合旋转累积数十 ulp |
| 解析臂的轴关系 | `sin θ ≤ √ε` 判为平行，求交点须 `sin θ > ε^{1/4}` 且共面 | 交点误差约 `ε/sin²θ`。两阈值之间的轴不作可靠交点使用 |
| `SevenSrs`、`SevenOffset` | 球关节极点、整圈代表和角边界用 `64ε`，可达长度、中心重合、腕部退化及向量残差判据为 `64ε(1 + ‖s‖ + ‖w‖)` | 球心重建与正运动学积累数十个 ulp。极值附近角误差随长度误差的平方根增长，从可达区内部只在距极值不超过 `ε` 倍极值时吸附到伸直、折叠或相切位 |
| `SevenOffset::solve_with_limits` | 仅在关节越界不超过 `√ε` 时尝试固定端点。校正后须严格满足全部限位，原链正运动学的旋转和平移误差分别不超过 `64ε`、`64ε(1 + ‖s‖ + ‖w‖)` | 病态分支会放大反解误差。在其余自由轴上做一次线性最小二乘校正，二阶残差为步长的平方量级 |
| DLS IK | 平移和旋转阻尼各 `1e-3`，容差 `max(1e-9, 16ε)`，平移再乘 `max(1, ‖t*‖)`，步长再乘 `max(1, ‖q‖)` | 适应长度尺度和单精度可达精度 |
| 线段最近点 | `L = max(1, 各端点模长)`。`‖d‖² ≤ εL²` 视作点，`sin²θ ≤ ε` 视作平行，核心间距 `≤ εL` 视作相交 | 平行时从第一条线段起点开始求最近点。相交时选择确定的垂直方向作法向 |
| `LmOptions` | 双精度梯度、步长容差均为 `1e-10`，相对代价 `1e-12`。单精度依次为 `1e-5`、`1e-5`、`1e-6` | 步长在切空间按绝对值比较。初始阻尼 `1e-4`，拒绝时先把阻尼下限设为 `ε` 再放大，允许从零阻尼恢复 |
| LM 对角缩放 | `D` 下限 `1e-6`，`D` 与阻尼的上限双精度 `1e32`、单精度 `1e16` | 防止单精度下 `λD` 溢出 |
| 相机标定 | 焦距须为正正规数，深度须为正有限数 | `PositiveScalar` 将更新限制在正规数范围，构造时要求零增量保持焦距。投影直接计算 `X/Z, Y/Z`，保留次正规深度下仍可表示的比值 |
| `AlmOptions` | `‖c‖∞ ≤ max(1e-11,64ε)`，最多 30 轮，初始 `μ = 10`。若违反量大于上一轮的 `0.25` 倍则 `μ ← 10μ` | 仅在可行性改善不足时增加刚度，避免过早使子问题病态 |
| 微分 IK | 默认 `λ = √ε`，`0 < β ≤ 1`，默认 `β = 1`。若积分舍入导致越界，界速度乘 `1 − 4ε`，若仍不变则取零 | 阻尼随精度变化。限位计算仅在实际越界时给各次运算预留舍入余量 |
| 定长 QP | `τ = 8(N+1)ε`。约束行归一化、Hessian 对角缩放后据此判秩和符号。线性行的残差预算为 `τ(1 + abs(b) + Σ abs(aᵢ xᵢ))` | 点积与 Givens 旋转累积 `O(Nε)` 误差。逐变量上下界必须严格满足 |
| QP 迭代 | 投影和最小化共用 `16(N+1)(N+1+m)` 次预算，`m` 是显式不等式行数 | 防止退化有效集反复切换，耗尽返回 `QpError::IterationLimit` |
| 闭链投影 | 每行 `abs(cᵢ) ≤ √ε`。以最大剩余行选主元并做两遍正交化，只保留模长大于 `√ε maxᵢⱼ abs(Cᵢⱼ)` 的行 | 避免冗余闭环放大误差。补单位坐标方向时以 `√ε` 判独立性 |
| 闭链动力学 | 每行要求 `abs(Cᵢ x + bᵢ) ≤ √ε(1 + Σⱼ abs(Cᵢⱼ xⱼ) + abs(bᵢ))` | 速度检查取 `b = 0`，加速度取 `b = Ċq̇`，按各项量级允许抵消 |
| 浮动基座 ABA | 每个坐标要求 `1/(M⁻¹)ᵢᵢ > 12 ε sᵢ`。尺度按 `d_i,k = G_i,kk + Σ_c Σ_l X_c,lk² d_c,l` 递推，基座取 `d_B` 各分量，关节取 `sᵢ = Σ_k A_ik² d_i,k`，顺应度和尺度须有限且为正 | 六维矩阵乘法与投影的两次点积各积累约 `6 ε`。消元前逐层仅传播对角项，避免参考点平移产生的抵消把零主元误判为正，适配不同坐标单位 |
| `GeneralizedAlpha` 牛顿迭代 | 默认至多 32 次。每行 `abs(xᵢ − Fᵢ)/(1 + abs(xᵢ) + abs(Fᵢ)) ≤ ε^(3/4)`，`x = v̇′`，`F = ABA` | 按分量比较，避免大加速度掩盖小分量。容差介于机器精度和中心差分的导数误差之间。默认迭代上限与 LGVI 相同 |
| `GeneralizedAlpha` 线性化 | 中心差分步长 `d(1 + abs(xᵢ))`，`d = ε^(1/3)`。每行除以 `1 + maxⱼ abs(Jᵢⱼ)`，列主元绝对值须大于 `d²` | 平衡二阶截断与舍入。雅可比含单位阵，按单位量级及行内最大系数归一化后以差分误差判秩 |
| `global::SeSync` | 有边时与 Shonan 共用梯度、证书容差。最终代价 `F` 的检验移位 `s = η − max(F − tr Λ, 0)/(3n)`，要求 `s > 0` 且分解成功 | 将平移额外代价计入 `3nη` 的总误差预算。只有旋转与平移一起达到该界才认证 |
| 机器人模型 | 质心惯量按最大绝对元素缩放，要求顺序主子式全正，奇异值 `σ₁ ≥ σ₂ ≥ σ₃` 有限。令 `τ = 16ε σ₁`，要求 `σ₃ > τ` 且 `σ₁ ≤ σ₂ + σ₃ + τ` | 主子式判符号，但零行列式可能舍入为微小正数。最小主惯量须超过缩放和三维 Jacobi SVD 的舍入余量。共面质量分布可取等号，三角不等式沿用同一余量 |
| MJCF `xyaxes` | 两轴分别归一化后要求 `‖x × y‖² > ε` | 归一化叉积的方向误差约为 `ε / sin θ`。按解析臂相同的 `√ε` 判据识别平行与反平行轴 |
| `InEkf` | 输入协方差须有限且精确对称。对角选主元 LDLᵀ 拒绝负主元，零方差方向须无互协方差。新息协方差须满秩正定 | 保留次正规数尺度的方差，在开方前识别完全相关的观测 |
| Shonan 信赖域 | 以 `κ_max` 为单位计算代价、梯度和 Hessian，空边集取单位尺度。梯度要求 `‖g‖ ≤ tolerance √n`，CG 仍用 `‖r‖ ≤ ‖r₀‖ min(‖r₀‖,0.1)`。预测下降量不超过 `10³ ε max(1, abs(f))` 时比较梯度 | 统一缩放所有边权时，判停和舍入判据不随单位变化。报告、证书与原图使用同一量纲 |
| Shonan 截断 CG | 默认对以 `κ_max` 归一化的标量加权图拉普拉斯 `D − W + √ε d_max I` 作零填充不完全 LDLᵀ 分解，`d_max` 为归一化后的最大加权度。无边时用单位阵 | 由 `λ_max(D − W) ≤ 2d_max`，移位后条件数至多为 `1 + 2/√ε`，避免弱边放大舍入误差。移位只用于预条件子。原 Hessian、信赖域、残差判停和证书保持不变 |
| `global::Shonan` | 仅用 `f64`。证书要求 `S + ηI` 分解得到正主元，`S = L − Λ`，默认 `η = 1e-6 κ_max`，`κ_max` 为最大边权 | 按权重尺度检验半正定性。Lanczos 最小 Ritz 值是上界，接近零不足以认证。最终报告基于舍入回三维旋转并重新检查的证书 |

## 反射

对奇 versor `R` 和 `k` 阶齐次对象，`X′ = R X̂ R⁻¹ = (−1)^k R X R⁻¹`，其中 `X̂` 是分级对合。平面、点取负号，直线取正号。

## Lean 已证明的结论

[证明目录](../proofs/README.md)列出 Lean 4 证明及其前提。代数恒等式在环上证明，导数用二阶 jet 和对偶数表示。指数映射的微分性质作为样条推导的前提。浮点舍入和迭代求解器的收敛性由数值测试另行检查。

- `Pga.lean` 中 `reflect_point_general` 给出任意平面的点反射。反射后的点权重是 `−w`。反射保持 meet，join 则满足 `f(P ∨ Q) = −(f P ∨ f Q)`（`reflect_join_points`）。
- 对 `M = [s, b, c, m]`，令 `n² = s² + ‖b‖²`，`β = sc − b·m`，则 `M M̃ = n² + 2β e0123`，两项 Study 残差为 `[n² − 1, β]`。若 `R` 是 motor 的转子部分，平移为 `t = −2⟨M R̃⟩_{e0i}`。
- `R[t]×Rᵀ = [cof(R)t]×`。取 `R ∈ SO(3)` 时右侧为 `[Rt]×`，这一步依赖 `det R = +1`。相似变换在 `[v; ω; σ]` 上的伴随是 `[[sR, [t]×R, −t], [0, R, 0], [0, 0, 1]]`。
- [`Se23.lean`](../proofs/LiebeProofs/Se23.lean) 的 `adjoint_conjugates` 分别验证伴随的速度列和位置列，`ad_is_bracket` 验证小伴随。`project_power` 证明每一列投影与任意次 `ad` 幂相容，因此可逐项复用 SE(3) 雅可比级数。
- PGA 和 CGA 乘法表由 `proofs/gen/pga.py`、`proofs/gen/cga.py` 生成。Lean 以结合律、生成元关系和基底词核对表格。CGA 还验证了共形点的零范数、平移、膨胀与夹乘复合。
- `LiebeProofs/Diff` 覆盖累积三次样条基与节点连续性、体速度与加速度递推、四个控制点的雅可比、SO(3) 雅可比逆、旋转表示及级数系数。Rot9D 的 VJP 证明对应可微分支。

## Lean oracle

在 `proofs/` 运行 `lake build` 和 `lake exe oracle`，使用有理数求值生成 [fixtures](../proofs/fixtures)。CI 核对生成源码、已有 fixture 的差异和新生成的文件。修改公式、重构或优化 SIMD 后，核对 Rust 的 [f64](../crates/liebe-core/tests/oracle.rs)、[f32](../crates/liebe-core/tests/oracle_f32.rs)、PGA、CGA 与样条测试。加 `LIEBE_ORACLE_REPORT=1` 并传 `--nocapture` 可查看逐项误差。

- 误差单位是最大精确分量对应的 ulp。小二进制有理数上的精确多项式要求 0 ulp。`DIVIDED` 与 `NORMALIZED` 分别给除法或开方、浮点归一化后的短运算链 8 和 16 ulp。`motor_exp` 用 `DIVIDED`。
- `series_full` 和 `sim3_w` 的双精度预算为该分支的截断误差加 `8κ + 4` ulp，`κ` 按表达式的抵消程度计算。单精度使用 `8κ + 4` ulp。Rot9D 投影与 VJP 的预算分别按 `16κ`、`32κ²` ulp 计算，此处 `κ` 由带符号奇异值之和决定。
- `So3`、`Se3`、`Sim3`、`Se23` 的左右雅可比及其逆对拍 `Σ ad_ξⁿ/(n+1)!` 的高阶有理数和及其精确逆，预算为 `8 + 8κ` ulp，此处 `κ = ‖J‖∞ ‖J⁻¹‖∞`。`se23.json` 的 12 例独立变化速度和位置列，在九维空间求和。`half_turn` 检查 `w = 0` 的选支，`motor_exp` 覆盖逼近 `π` 的角度。

## 代码审美

1. **让实现对应公式。** 每个函数表达一条公式，doc comment 首行写定义，必要时给出推导出处。变量名跟随 `theta`、`omega`、`xi`、`sigma`、`rho` 等数学符号。用解构和定长线性代数运算符表达分量关系。
2. **用类型表达不变量。** 几何量跨模块传递使用 `So3`、`Vector<S, 6>`、`Motor` 等类型。值类型标记 `#[must_use]`。无合法零值的 `Motor`、`Point`、`Plane` 不实现 `Default`。公开接口写明 `# Panics` 和 `# Errors`，区分调试断言与发布构建中的检查。
3. **一个概念用一个名字。** 遵循上面的 API 约定，重命名同步更新调用点、文档、示例、绑定和更新日志。运算符只表达无歧义的运算。
4. **分支要有数学依据。** 可去奇点由 `series` 处理。新增系数需在切换点两侧检查连续性、在 `proofs/LiebeProofs/Diff/Series.lean` 核对有理系数，并生成 oracle 用例。NaN 必须传播或显式报错，避免被极值函数吞掉。
5. **控制复杂度。** 注释解释选择理由，长推导放在文档和证明中。宏仅消除机械重复。避免无依据的 `clone`、`unwrap`、类型转换和无调用者的配置。
6. **先验证再优化。** 热路径优先定长数组、透明封装和可复用缓冲区，减少分支、分配和 panic。先用 Criterion 确认热点，再按相同配置对照改动前后的结果。
7. **测试描述性质。** 生成策略用名词，测试名说明性质。雅可比用 `liebe_core::numeric::central_difference` 或 `liebe_solve::check::max_jacobian_error` 核对。修复前先复现反例，保留具名回归测试。不得通过放宽容差、删除、忽略测试或压制告警使检查通过。

## 提交规范

采用 [Conventional Commits](https://www.conventionalcommits.org/)，一个提交只处理一个问题。提交前执行[交接文档](handoff.md)第 3 节的检查，并对照第 4.8 节自查。

- 标题采用 `type(scope): summary`。类型可用 `feat`、`fix`、`perf`、`refactor`、`test`、`docs`、`build`、`ci`、`chore`，范围取受影响的 crate 或模块。摘要为英文祈使句，小写开头，不加句号。标题和正文每行不超过 72 个字符。
- 标题后空一行，正文必填。说明改动、原因、取舍及测试覆盖。`perf` 提交附前后实测数据，`fix` 提交说明回归测试。破坏性改动在末尾用 `BREAKING CHANGE: ...` 说明迁移方法。
- 合并提交标题写 `merge(scope): summary`，正文说明合并内容和验证结果。合并、提交、推送分别执行，不改写已推送的历史。

```text
feat(spline): evaluate cumulative cubic splines on Lie groups

Cache relative logarithms at construction so each evaluation needs
three exponentials and no allocation. Check each control-point
Jacobian against central differences under right perturbations.
```

## 发版

遵循 SemVer，1.0 之前 minor 升级可含破坏性改动。Rust 各包共享 `workspace.package.version`，Python 包由 maturin 读取同一版本。日常提交在 [CHANGELOG.md](../CHANGELOG.md) 的 `[Unreleased]` 下按 Added、Changed、Fixed 记录用户可见的变化，破坏性改动按“旧 → 新”列出。

1. 将 `[Unreleased]` 的内容移入 `## [X.Y.Z] - YYYY-MM-DD`，更新底部对比链接。
2. 更新工作区版本及锁文件，完成验证后提交 `chore(release): vX.Y.Z`，正文概述版本。
3. 创建附注标签 `vX.Y.Z`，注释使用更新日志中对应版本的完整小节。先推送提交，再单独推送该标签。

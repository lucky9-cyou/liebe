# liebe 路线图

每个方向都是独立的 crate，按层依赖，不改 `liebe-core`。数学约定以 [`decisions.md`](decisions.md) 为准，新 crate 也要接入 Lean oracle 对拍（见 `proofs/README.md`）。

## 已完成（M1–M2）

| Crate | 内容 |
| :--- | :--- |
| `liebe-core` | PGA `R(3,0,1)`、`So3`/`Se3`/`Sim3`、`series`、`Rot6D`/`Rot9D` |
| `liebe-frames` | 编译期坐标系、`FrameTree` |
| `liebe-spline` | 累积三次李群 B 样条 |
| `liebe-optim` | 流形 LM、鲁棒核、块稀疏组装、`faer` 后端 |
| `liebe-kinematics` | PoE 链和树、雅可比、DLS IK |
| `bindings/liebe-py` | NumPy 批处理、PyTorch autograd |
| `proofs` | Lean 4 Tier 1 与 Tier 2 |

## 进行中

- `liebe-kinematics`：`optim` feature（流形优化 IK：限位、多末端、先验），以及 `analytic`（Paden–Kahan SP1–SP6、UR 系与球形腕整臂解析解）。
- `liebe-optim`：`SplineFitter`、`SplitSe3Spline`、IMU 比力。
- `liebe-core`：`simd` feature 下的批处理 kernel。
- Lean oracle：Lean 生成的有理数 fixture，由 Rust 逐条对拍。

## 规划

| Crate | 层 | 依赖 | 内容 | 关键注意点 |
| :--- | :--- | :--- | :--- | :--- |
| `liebe-cga` | 1（与 PGA 平级） | core | 3D CGA `R(4,1)`：点、球、圆、点对、平直对象；versor 包括平移、旋转、缩放和反演；PGA 与 CGA 互转 | 共形嵌入会放大模长平方，远离原点时要局部化；按 grade 写专门类型并展开公式，不用 32 维通用乘积 |
| `liebe-dynamics` | 4c | core、kinematics | 李群变分积分器：单刚体 LGVI / Moser–Veselov，多体 PoE，Lie-group generalized-α | 守恒的是修正哈密顿量（能量有界、无漂移）；动量映射严格守恒；隐式步用 `J_r` 做 Newton 迭代；不做碰撞和接触 |
| `liebe-homotopy` | 4 | core | 多项式同伦延拓：总次数和参数同伦，预测–校正，gamma trick，端点处理 | 6R 求解器放在 `liebe-kinematics` 的 `homotopy` feature 下（最多 16 组解），用 Manocha–Canny 24×24 广义特征值方法对拍 |
| `liebe-global` | 4 | optim、可选 cga | Shonan 旋转平均、SE-Sync、距离几何 / 凸松弛全局 IK，最优性证书 | 共用 Stiefel 流形、Riemannian staircase、最小特征值证书；SDP 可选 Clarabel.rs |

依赖顺序：`liebe-cga` 和 `liebe-dynamics` 现在就能开始。`liebe-homotopy` 最好等解析 IK 合并后再做，好明确它要覆盖哪些解析法处理不了的臂型。`liebe-global` 等稀疏求解器和特征值求解都稳定后再开。

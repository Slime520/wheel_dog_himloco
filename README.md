# 轮足犬 HIMLoco 强化学习仿真工程

基于 **Isaac Lab** + **HIMLoco（Hybrid Internal Model Locomotion）** 的轮足机器人（12 个腿部关节 + 4 个轮毂关节）运动控制项目。目标是在平地稳定轮式巡航，并进一步学会抬腿跨越台阶（台阶高度 0.02–0.16 m，阶梯宽度 0.30 m）。

## 实机演示

[观看实机运行视频](./9cf95604d3ac53025ffb84767785ddd1.mp4)

- 任务注册 ID：
  - 平地：`IsaacContrib-Velocity-Flat-WheelDog-v0`
  - 楼梯：`IsaacContrib-Velocity-Stairs-SimDog-v0`
- 物理后端：`newton_mjwarp`（MuJoCo Warp Newton 求解器），渲染器：`newton_gl`
- 控制频率：继承 Go1 速度任务默认配置，物理步 `sim.dt = 0.005 s`（200 Hz）、`decimation = 4`，即策略步 `step_dt = 0.02 s`（50 Hz）

---

## 一、目录结构

```
sim_wheel_dog_himloco/
├── train_him.py                 # HIMLoco 主训练入口（自研 Runner，不走 Isaac Lab 默认 train.py）
├── play_him.py                  # HIMLoco 策略回放入口（自动加载最新 model_*.pt）
├── play_stairs_gui.py           # Tkinter 图形化回放启动器（调用 Isaac Lab play.py）
├── train.sh / train_stairs.sh   # 调用 Isaac Lab 官方 train.py 的训练脚本（标准 RSL-RL）
├── play.sh / play_stairs.sh     # 调用 Isaac Lab 官方 play.py 的回放脚本（标准 RSL-RL）
├── train_him_flat.sh            # HIMLoco 平地训练（1500 iterations）
├── train_him_stairs.sh          # HIMLoco 楼梯训练（4000 iterations）
├── play_him_flat.sh             # HIMLoco 平地策略回放
├── play_him_stairs.sh           # HIMLoco 楼梯策略回放
├── imgui.ini                    # Newton GL 可视化窗口布局
│
├── sim_wheel_dog_task/          # 环境、机器人、奖励与任务注册
│   ├── __init__.py              # register() / register_stairs() 注册两个 Gym 任务
│   ├── wheel_robot_cfg.py       # 轮足犬 ArticulationCfg：USD 路径、关节顺序、执行器参数、初始站姿
│   ├── env_cfg.py               # 平地任务 WheelDogFlatEnvCfg（继承 UnitreeGo1FlatEnvCfg）
│   ├── stairs_env_cfg.py        # 楼梯任务 WheelDogStairsEnvCfg（继承 UnitreeGo1RoughEnvCfg）
│   ├── reward_cfg.py            # RewardConfig 数据类 + apply_reward_config() 统一权重注入
│   ├── agents.py                # 标准 RSL-RL 路径的 PPO RunnerCfg（供 train.sh 等使用）
│   └── mdp/
│       ├── __init__.py          # 聚合 isaaclab.mdp、isaaclab_tasks.core.velocity.mdp 与本地奖励
│       └── rewards.py           # 轮足专用奖励项与发散状态终止条件
│
├── him_rsl_rl/                  # HIMLoco 算法实现（非对称 Actor-Critic + 状态估计器）
│   ├── him_estimator.py         # HIMEstimator：历史编码器 + 目标编码器 + SwAV 原型对比
│   ├── him_actor_critic.py      # HIMActorCritic：盲 Actor / 特权 Critic / 高斯动作分布
│   ├── him_storage.py           # HIMRolloutStorage：GAE 回报与 mini-batch 迭代
│   ├── him_ppo.py               # HIMPPO：估计器自监督更新 + PPO 策略更新 + 自适应 KL 学习率
│   └── him_runner.py            # HIMOnPolicyRunner：采样、日志、检查点保存、ONNX 导出
│
├── assets/
│   ├── robots/zero/             # 训练实际使用的轮足犬 USD 资产（zero.usda + payloads）
│   ├── robots/config.yaml       # URDF → USD 转换配置与来源记录
│   └── wheeldog_urdf2/          # 原始 URDF、STL 网格、ROS launch 及多组转换后的 USD
│
└── logs/                        # 训练输出（TensorBoard、model_*.pt、exported/policy.onnx，已被 .gitignore 忽略）
```

`.gitignore` 忽略 `logs/`、`*.log`、`*.pt`、`*.pth`、`*.onnx*`、`events.out.tfevents.*`、`__pycache__/` 与 `.vscode/browse.vc.db*`，因此训练日志、模型权重和 VS Code 大缓存不会进入 Git。

---

## 二、环境与运行前提

1. 已安装 Isaac Lab（默认路径 `$HOME/My_program/RL_Learning/IsaacLab`，其虚拟环境为 `.venv`），可通过环境变量 `ISAACLAB_DIR` 覆盖。
2. 所有脚本自动把项目根目录加入 `PYTHONPATH`，使 `sim_wheel_dog_task` 与 `him_rsl_rl` 可被导入。
3. 训练入口在导入 Warp 前设置 `wp.config.enable_backward = False`（本工程不需要 Warp 反向传播）。
4. `assets/robots/zero/zero.usda` 的路径由 `wheel_robot_cfg.py` 基于 `__file__` 解析，不依赖当前工作目录。

可选环境变量：

| 变量 | 作用 |
| --- | --- |
| `ISAACLAB_DIR` | Isaac Lab 安装目录，默认 `$HOME/My_program/RL_Learning/IsaacLab` |
| `SIM_DOG_PHYSICS` | 默认 `newton_mjwarp`，启用 MuJoCo Warp 求解器参数覆盖 |
| `SIM_DOG_VIEWER=track` | 相机跟随 0 号环境的机器人（`origin_track_path="robot"`），便于观察上台阶 |

---

## 三、机器人与任务建模

### 3.1 轮足犬 URDF/USD 模型

`sim_wheel_dog_task/wheel_robot_cfg.py` 定义了 `get_wheel_dog_cfg()`：

- 关节顺序（固定，保证观测与动作维度对齐）：
  - 腿部 12 维：`FL/FR/BL/BR` × `hip / thigh / calf`（`LEG_JOINT_ORDER`）
  - 轮子 4 维：`FL/FR/BL/BR_wheel_joint`（`WHEEL_JOINT_ORDER`）
  - 全部关节速度观测 16 维：`ALL_JOINT_ORDER = LEG_JOINT_ORDER + WHEEL_JOINT_ORDER`
- 初始状态：机身高度 `z = 0.32 m`；腿部呈对称支撑姿态（`thigh = ±0.12`，`calf = ±0.88`）。
- 执行器：
  - 腿部：`ImplicitActuatorCfg`，位置控制，`stiffness=60`、`damping=1.5`、`effort=34.4`、`velocity=30`
  - 轮子：`ImplicitActuatorCfg`，**纯速度控制**（`stiffness=0.0`、`damping=0.8`、`effort=5.0`、`velocity=10`，对应 URDF 最大轮速 10 rad/s）
- 接触检测路径：`{ENV_REGEX_NS}/Robot/Geometry/base_link(?:/[^/]+){0,4}`——轮子在 `base_link` 下第 4 层，深度必须覆盖到 `{0,4}` 才能读到 `*_wheel_link` 接触力。

### 3.2 动作与观测（非对称 HIMLoco 架构）

| 项目 | 平地任务 | 楼梯任务 |
| --- | --- | --- |
| 腿部位置动作 | 12 维，`scale=0.25`，clip `[-2, 2]` | 12 维，`scale=0.5`，clip `[-4, 4]` |
| 轮子速度动作 | 4 维，`scale=10.0` | 4 维，`scale=10.0` |
| `policy`（Actor 输入） | 6 帧历史本体感知拼接（`history_length=6, flatten_history_dim=True`），**无** `base_lin_vel`、**无** `height_scan`、无噪声 | 同左，盲狗策略 |
| `one_step_obs` | 单帧本体感知（`history_length=0`），用于 Actor 拼接和估计器对比目标 `o_{t+1}` | 同左 |
| `critic`（Critic 输入） | 特权观测，保留 `base_lin_vel`（平地无高度扫描器），`enable_corruption=False` | 额外保留 `height_scan` 与 `base_lin_vel`，`enable_corruption=False` |

关节观测维度对齐：`joint_pos` 只取 12 个腿部关节，`joint_vel` 取全部 16 个关节。

### 3.3 速度指令与课程学习

轮足构型属于**非完整约束**，不能直接横向平移，因此两个任务都锁定 `lin_vel_y = (0.0, 0.0)`、关闭 `heading_command`：

- 平地：`lin_vel_x ∈ [-1.0, 1.5]`，`ang_vel_z ∈ [-1.0, 1.0]`
- 楼梯：`lin_vel_x ∈ [-0.8, 1.2]`，初始 `ang_vel_z ∈ [-0.15, 0.15]`；通过 `ang_vel_z_curriculum` 在平均地形等级达到 4.5→8.5 后单调放开到 `±1.0`，先练直行爬楼再练转向。

地形课程（`stairs_env_cfg.py`）：`curriculum=True`、10 行，`pyramid_stairs` 占 45%、`pyramid_stairs_inv` 占 40%、`random_rough` 占 15%；台阶高度 0.02–0.16 m、宽 0.30 m。

### 3.4 域随机化与安全终止

- 机身质量、质心、外力扰动、执行器增益（刚度/阻尼 × `[0.85, 1.15]`）、地面摩擦（静摩擦 `[0.5, 1.2]`、动摩擦 `[0.4, 1.0]`）、随机推力（间隔 6–10 s，速度 `x ∈ [-0.45, 0.45]`、`y ∈ [-0.4, 0.4]`）。
- `base_contact`、质量/质心/外力扰动均绑定到 `base_link`。
- 楼梯任务额外注册 `unsafe_state_termination`：一旦线/角速度超过 25、四元数模长异常或出现非有限数值就提前终止该环境，防止单个 env 的 NaN 污染整批 rollout。
- `newton_mjwarp` 求解器容量：平地 `njmax=160, nconmax=64`；楼梯 `njmax=1000, nconmax=300, iterations=200`（避免台阶棱边接触过多导致迭代超限与 NaN）。

---

## 四、训练思路

### 4.1 两阶段训练路线

1. **平地先学轮式驱动与稳定巡航**（`train_him_flat.sh`，1500 iterations）：利用 `wheel_contact` 奖励四轮贴地滚动，同时用 `wheel_lateral_slip` 禁止侧向搓地、`leg_joint_deviation` 约束腿部保持对称站姿，形成「轮子驱动为主、腿部仅支撑」的底层行为。
2. **楼梯阶段迁移并学会抬腿跨步**（`train_him_stairs.sh`，默认 4000 iterations）：在地形课程下逐步提高台阶难度，解除平地接触约束，改用「地形感知 + 防卡死 + 防撞击」的组合奖励，逼迫策略在台阶棱边主动抬腿。

### 4.2 HIMLoco 算法核心

`him_rsl_rl/` 实现了 HIMLoco 的非对称 Actor-Critic + 隐式状态估计器：

```
o_t^H (6 帧历史本体感知) ──▶ HIMEstimator.encoder ──▶ [v_hat (3), z_t (16)]
                                    │                        │
                                    │ 自监督独立更新           │ L2 归一化后
                                    │ (vel MSE + SwAV)        │ 与 o_t 拼接
                                    ▼                        ▼
Actor (盲策略):  [ one_step_obs o_t , v_hat , z_t ] ──▶ MLP(512,256,128) ──▶ 16 维动作
Critic (特权):   critic_obs（含真值线速度与高度图） ──▶ MLP(512,256,128) ──▶ 价值
```

**HIMEstimator（`him_estimator.py`）**

- 历史编码器：`obs_history_dim → 128 → 64 → (3 + 16)`，输出显式线速度估计 `v_hat` 与隐式环境特征 `z_t`（L2 归一化）。
- 目标编码器：以 `o_{t+1}` 为输入得到目标特征 `z_target`。
- 32 个 SwAV 原型，用 Sinkhorn-Knopp（3 次迭代，`eps=0.05`）把相似度矩阵归一化为双随机分配 `Q`，计算对称交叉熵 `swap_loss`。
- 总损失：`vel_loss_weight * MSE(v_hat, vel_gt) + swap_loss_weight * swap_loss`，由**独立 Adam 优化器**更新（与 PPO 解耦），梯度裁剪 10。其中 `vel_gt` 由 Runner 从 `robot.data.root_lin_vel_b` 取真值并裁剪到 `[-25, 25]`。
- 意义：不依赖高度图/线速度真值，仅凭本体感知历史就能恢复速度与地形隐含特征，实现「盲狗」上楼梯。

**HIMPPO（`him_ppo.py`）**

- Actor/Critic/std 由独立 Adam 优化器更新；PPO 参数：5 epochs、4 mini-batches、clip `0.2`、gamma `0.99`、lam `0.95`、entropy `0.01`、初始 lr `1e-3`、梯度裁剪 `1.0`。
- 基于 KL 散度自适应学习率：`desired_kl = 0.01`，超过 2 倍则降为 `1/1.5`，低于 1/2 则升 `1.5` 倍，限制在 `[1e-5, 1e-2]`。
- 每个 mini-batch 先更新 Estimator，再更新 PPO；`HIMRolloutStorage` 计算 GAE 并归一化优势。

**HIMOnPolicyRunner（`him_runner.py`）**

- 每次迭代采集 `num_steps_per_env=24` 步（4096 环境默认，约 98k transition/iter），对观测与奖励做 NaN/Inf 清洗与裁剪（观测 `[-100,100]`，奖励 `[-10,10]`）。
- 输出 TensorBoard 日志到 `logs/him_rsl_rl/<exp_name>/<时间戳>/`：reward、episode length、value/surrogate/vel_est/swap loss、动作标准差、FPS 以及 `extras["log"]` 中的全部奖励分项。
- 每 100 次迭代保存 `model_<iter>.pt`（含 `model_state_dict`、`optimizer_state_dict`、`estimator_optimizer_state_dict`、`iter`）；训练结束自动导出 `exported/policy.onnx`（仅 `encoder + actor`，输入 `obs_history` 与 `one_step_obs`，opset 18），便于部署。
- 支持 `--resume <checkpoint>` 断点续训。

### 4.3 奖励设计

奖励由 `reward_cfg.py` 的 `RewardConfig` 统一注入，分两层：

**通用层（平地默认权重）**

- 速度追踪：`track_lin_vel_xy_exp = 2.0`、`track_ang_vel_z_exp = 2.0`
- 机身稳定：`lin_vel_z_l2 = -2.0`、`ang_vel_xy_l2 = -0.35`、`flat_orientation_l2 = -2.5`、`dof_acc_l2 = -1e-6`、`action_rate_l2 = -0.01`、`dof_pos_limits = -10`
- 拆分腿部/轮子能耗：`dof_torques_l2`（仅腿）`-2e-5`，`wheel_torques_l2`（仅轮）`-2e-7`，`dof_vel_l2`（仅腿）`-1e-3`，鼓励优先用轮子滚动
- 轮足专用：`wheel_lateral_slip = -1.5`（仅惩罚轮子触地时沿轮轴局部 Y 的速度，允许 X 向滚动；直行时加权）、`wheel_contact = 0.30`（四轮着地比例）、`leg_joint_deviation = -0.35`（12 个腿部关节偏离默认站姿 L1 惩罚，防止劈叉）
- 安全：`base_height_l2`（目标高度 0.35 m）`-2.5`、`undesired_contacts`（大腿/小腿/髋关节触地）`-5.0`、`is_terminated = -100`
- 禁用父类 Go1 的纯腿式 `feet_air_time` 和 `feet_slide`

**楼梯层（`stairs_env_cfg.py` 覆写 + `mdp/rewards.py` 专用项）**

| 奖励项 | 权重 | 思路 |
| --- | --- | --- |
| `lin_vel_z_l2` | -0.2（原 -2.0） | 放松垂直速度罚，允许爬升/下降 |
| `flat_orientation_l2` | -0.5（原 -2.5） | 允许机身随坡度俯仰 |
| `wheel_contact` | 0.0（原 0.30） | 楼梯上必须抬腿，直接关闭 |
| `leg_joint_deviation` | -0.05（原 -0.35） | 允许大角度抬腿跨步 |
| `leg_dof_vel` | -2e-4 | 允许腿部快速抬起 |
| `undesired_contacts` | -1.0（原 -5.0） | 避免小腿蹭台阶就过早终止学习 |
| `wheel_lateral_slip` | -0.25（原 -1.5） | 略微放松 |
| `base_height_l2` | -1.0（改由 `height_scanner` 修正目标高度） | 适应脚下高度跳变 |
| `wheel_stumble` | -2.0 | 水平撞台阶立面（`F_xy > 1.35·F_z` 且 `F_xy > 5`）时惩罚 |
| `flat_wheel_contact` | +0.6 | 仅当高度扫描器判定脚下极差 `< 0.03 m` 时奖励四轮着地 |
| `flat_leg_deviation` | -0.35 | 仅在平地惩罚腿部偏离站姿，与上一项构成「平地滚、台阶抬」的切换 |
| `velocity_stall` | -1.5 | 相对速度卡死惩罚：有前进指令但实际沿指令方向进度不足 `0.4×cmd` 时扣分（25 步宽限），破除低速顶着台阶不动刷分 |
| `wheel_spacing` | -4.0 | 机身系下约束四轮横距 `≥0.26 m`、纵距 `≥0.40 m`，防止左右/前后腿交叉 |
| `hip_deviation` | -0.6 | 约束髋关节不张开 |

---

## 五、使用方式

以下命令均使用绝对路径；若 Isaac Lab 安装在其他位置，先设置 `ISAACLAB_DIR` 或替换路径。

### 5.1 训练

```bash
# HIMLoco 平地训练（1500 iterations）
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/train_him_flat.sh

# HIMLoco 楼梯训练（默认 4096 envs / 4000 iterations）
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/train_him_stairs.sh

# 带自定义参数：并行环境数、迭代数、断点续训
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/train_him_stairs.sh \
    --num_envs 2048 --max_iterations 4000 \
    --resume /home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/logs/him_rsl_rl/wheel_dog_stairs_him/<run_name>/model_1000.pt

# 使用 Isaac Lab 官方 train.py + 标准 RSL-RL 配置（非 HIMLoco Runner）
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/train.sh
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/train_stairs.sh
```

`train_him.py` 常用参数：`--task`、`--experiment_name`、`--num_envs`（默认 4096）、`--max_iterations`（默认 4000）、`--resume`；其余 Isaac Lab 启动参数（如 `--device`、`--headless`）透传给 `add_launcher_args`。

### 5.2 回放

```bash
# HIMLoco 楼梯策略回放（自动加载 logs/him_rsl_rl/wheel_dog_stairs_him 下最新 model_*.pt）
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/play_him_stairs.sh

# HIMLoco 平地策略回放
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/play_him_flat.sh

# 指定检查点回放
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/play_him_stairs.sh \
    --checkpoint /home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/logs/him_rsl_rl/wheel_dog_stairs_him/<run_name>/model_2000.pt \
    --num_envs 20

# Isaac Lab 官方 play.py 路径（追踪相机）
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/play.sh
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/play_stairs.sh

# Tkinter 图形化选择 checkpoint 回放
ISAACLAB_DIR="$HOME/My_program/RL_Learning/IsaacLab" \
/home/slime/My_program/RL_Learning/IsaacLab/.venv/bin/python \
/home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/play_stairs_gui.py
```

`play_him.py` 回放时自动关闭观测噪声（`enable_corruption=False`）和随机推力（`push_robot=None`），并按 `env.step_dt` 做实时节流；回放 `model_*.pt` 时只加载 `model_state_dict`，不加载优化器状态。

### 5.3 查看训练曲线

```bash
/home/slime/My_program/RL_Learning/IsaacLab/.venv/bin/tensorboard \
    --logdir /home/slime/My_program/RL_Learning/sim_wheel_dog_himloco/logs/him_rsl_rl \
    --bind_all
```

---

## 六、调试要点与经验记录

- **轮足非完整约束**：`lin_vel_y` 必须锁定为 0；迁移初期 `ang_vel_z` 也应先收紧再课程放开，否则策略会试图横移而学不会抬腿。
- **接触传感器路径**：`wheel_link` 位于 `base_link` 下第 4 层，正则路径深度 `{0,4}` 不可随意改小，否则所有轮子接触奖励恒为 0。
- **平地/台阶奖励切换**：楼梯上关闭 `wheel_contact` 并放松姿态/关节偏离惩罚，同时用高度扫描器（`flat_height_range=0.03`）区分脚下是否平坦，仅平地施加四轮着地与站姿约束。
- **防「蹭台阶」与防卡死**：`wheel_stumble` 惩罚水平撞击立面，`velocity_stall` 惩罚有速度指令却原地不动，`wheel_spacing` 防止腿部交叉，三者配合才能稳定跨越较高台阶。
- **求解器稳定性**：`newton_mjwarp` 在楼梯场景接触数激增，需将 `njmax/nconmax/iterations` 提高到 1000/300/200；同时 `unsafe_state_termination` 在状态发散前终止单个环境，避免 NaN 扩散到整批数据。
- **导出部署**：训练结束生成的 `exported/policy.onnx` 只依赖 `obs_history`（6 帧拼接）与 `one_step_obs` 两个输入，已把 `vel_hat` 与归一化 `latent` 内联进前向图，部署时无需单独运行 Estimator 或 Critic。

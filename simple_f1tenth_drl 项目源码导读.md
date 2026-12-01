# simple_f1tenth_drl 项目源码导读

你已经跑通的任务是 **用 SAC 控制一辆 F1TENTH 仿真赛车沿参考轨迹行驶**。地图提供参考路点和参考速度，策略根据车辆当前状态计算下一次的目标转向角和目标车速。仿真器执行动作，训练代码存下这段经验并更新策略。训练结束后，脚本重新加载保存的策略，单独跑评估回合。

本地项目根目录是 `~/linfw/simple_f1tenth_drl-master`。下面的路径都以此目录为起点。先读 [本地 `learn_once.py`](../simple_f1tenth_drl-master/learn_once.py)，接着读 `train_agents.py` 和 `Planners/TrainTrajectoryFollow.py`。Python 环境和启动命令见[部署指南](强化学习控制项目部署指南.md)。

## 1. 项目架构

```mermaid
flowchart LR
    Entry["learn_once.py<br/>创建训练环境和评估环境"] --> Loop["train_agents.py<br/>推进仿真和处理回合"]
    Loop -->|"当前观测"| Planner["Planners<br/>构造输入并换算动作"]
    Planner -->|"状态向量"| Agent["LearningAlgorithms<br/>SAC、TD3、DDPG"]
    Agent -->|"归一化动作"| Planner
    Planner -->|"目标转角和目标车速"| Sim["f1tenth_gym<br/>车辆、雷达和碰撞"]
    Sim -->|"更新后的观测"| Loop
    Maps["maps<br/>地图、中心线、参考轨迹"] --> Sim
    Maps --> Planner
    Planner -->|"奖励和经历"| Agent
    Planner -->|"训练记录"| Data["Data<br/>模型、CSV 和图表"]
    Agent -->|"保存和加载 Actor"| Data
```

| 任务 | 策略实际收到的输入 | 策略输出 | 文件 |
| --- | --- | --- | --- |
| 轨迹跟踪，你目前跑的任务 | 10 个路点，每个带车身坐标系下的相对 `x/y` 和归一化参考速度，再加实际车速、横摆角速度、当前转向角，共 **33 维** | 目标转向角和目标车速 | `TrainTrajectoryFollow.py`、`TestTrajectoryFollow.py` |
| 端到端控制 | 2 帧 LiDAR，每帧 20 束，加归一化车速，共 **41 维**。距离除以 10 后截到 0～1 | 目标转向角和目标车速 | `TrainEndToEnd.py`、`TestEndToEnd.py` |
| Pure Pursuit 对照 | 当前位姿、参考轨迹上的前视目标和参考车速 | 由几何公式计算转角，车速来自参考轨迹并限幅 | `PurePursuit.py` |

轨迹跟踪用 **raceline** 给策略提供参考路点，用 **centerline** 衡量沿赛道走了多远。策略动作是目标值，底层车辆模型根据当前状态和目标值更新速度、转向和位置。比如目标车速给了 4 m/s，车会按仿真模型的加速度约束逐步接近这个速度。

### 跟着一次 SAC 决策读源码

1. **创建训练对象。** `learn_once.py` 建立 `F110Env(map="aut", num_agents=1)`，用 `TrajectoryFollowTrain` 组装路点、奖励和训练记录，再用 `TrainSAC` 创建 Actor、两个 Critic 和经验池。Actor 负责选动作，Critic 估计这个动作的长期价值。
2. **把原始观测转成网络输入。** `TrajectoryFollowTrain.transform_obs()` 找到参考轨迹的邻近线段，取 10 个连续路点，把坐标旋转和平移到车身坐标系，再拼进参考速度和 3 个车辆状态量。
3. **把策略输出换算成车辆命令。** SAC Actor 输出两个约在 `[-1, 1]` 的数。默认第一个缩放到 `±0.4 rad`，第二个映射到 `1～4 m/s`。例如网络输出 `[0.5, 0]`，对应目标转角 `0.2 rad`、目标车速 `2.5 m/s`。当实际车速低于 `1 m/s` 时，代码先用 `[0, 2]` 直行起步。
4. **推进仿真。** `run_simulation_loop_steps()` 默认每次决策最多执行 10 个物理步，每个物理步 `0.01 s`，所以正常情况下每 `0.10 s` 决策一次。中途碰撞或回合结束会提前停止这组物理步，并重置车辆。脚本里的 `steps=10000` 计的是外层循环次数，起步直行也占一次。
5. **写入经验并训练。** 下一次收到观测时，`add_memory_entry()` 把上次的网络状态、归一化动作、新状态、奖励和终止标志写进经验池。SAC 积累到 100 条经验后，从池里抽样更新网络，每次调用 `train()` 默认更新两轮。回合结束时，`done_callback()` 单独记录最后一条终止经验。
6. **保存并评估。** 脚本在训练循环结束后显式调用 `trainer.save_training_data()`，再新建环境，让 `TestSAC` 加载保存的 Actor，由 `TrajectoryFollowTest` 生成动作。评估时只调用策略推理。以后要看旧模型的效果，可以跳过训练阶段，按本文末尾的命令直接加载。

### 奖励和终止条件在不同地方

| 位置 | 实际逻辑 |
| --- | --- |
| `f1tenth_gym/f110_env.py` | 处理仿真回合终止。碰撞、车辆位置越出地图或落在障碍区域、驶离后重新进入起终点区域，或计时超过 150 秒，都会结束回合。环境 `step()` 返回的 `reward` 字段是物理步长。 |
| `PlannerUtils/RewardSignals.py` | 训练用 `ProgressReward`。有上一条观测时，计圈完成返回 `+1`，碰撞返回 `-1`，普通步按 `10 × (当前进度 − 上次进度)` 计分，进度用 0～1 的比例。进度跳变绝对值超过 `0.5` 的分支返回 `0.001`。 |
| `PlannerUtils/ReplayBuffers.py` | 存储 `done`，抽样时转换成 `1 - done`。Critic 用这个掩码决定是否把下一状态的价值计入目标。 |

例如进度从 3.0% 走到 3.4%，普通步奖励是 `0.04`。要练习奖励设计，可以从这里的进度系数或碰撞惩罚入手。跨赛道复用轨迹跟踪策略时，评估端会读取目标赛道的新参考轨迹。

## 2. 每个文件负责什么

### 根目录和运行入口

| 文件 | 作用 |
| --- | --- |
| `README.md` | 作者的任务说明、安装方式和结果目录介绍。 |
| `setup.py` | Python 包名和版本等元数据。`install_requires` 为空，运行依赖按部署指南安装。 |
| `learn_once.py` | 你本地加的实验入口。在一个脚本里设置赛道、实验名、种子、训练步数和评估次数。 |
| `simple_f1tenth_drl/train_agents.py` | 共享的按步训练循环、按回合评估循环，以及作者的两种训练示例。直接执行时默认跑端到端 SAC。 |
| `simple_f1tenth_drl/test_agents.py` | 作者的单赛道和多赛道评估入口。直接执行时会按脚本写好的实验名加载模型，并默认开启渲染。 |
| `simple_f1tenth_drl/test_pure_pursuit.py` | 传统控制器测试入口。`test_pure_pursuit()` 跑 `aut` 5 圈，每个物理步都重新算动作。直接执行文件时调用四赛道测试。 |
| `.gitignore` | Git 忽略规则，包含 `.venv/`、`Data/` 和 Python 缓存。 |
| `.DS_Store` | macOS Finder 随源码包带入的目录元数据。 |

以下各子目录都在 `simple_f1tenth_drl/` 下。

### `Planners/` · 连接车辆与策略

| 文件 | 作用 |
| --- | --- |
| `TrainTrajectoryFollow.py` | 取参考路点、生成 33 维输入、换算动作、算奖励、写经验池、调用训练和保存。你现在最值得先读的文件。 |
| `TestTrajectoryFollow.py` | 用同样的轨迹观测和动作换算跑已训练策略，回合结束打印时间、碰撞和进度。 |
| `TrainEndToEnd.py` | 维护两帧 LiDAR 缓冲，用扫描值和速度生成 41 维输入，其余训练流程与轨迹跟踪相似。 |
| `TestEndToEnd.py` | 加载端到端策略推理并保存逐回合车辆轨迹。`state_space` 字段写成了 40，实际 `transform_obs()` 会追加车速，输出 41 维。 |
| `PurePursuit.py` | 找参考轨迹上的前视点，通过轴距和几何关系求转角，对转角、车速限幅，并保存测试轨迹。 |

### `LearningAlgorithms/` · 从经验更新网络

| 文件 | 作用 |
| --- | --- |
| `sac.py` | `TrainSAC` 更新随机策略、两个 Critic 和自动调节的熵系数。`TestSAC` 读 Actor，评估时仍从策略分布采样动作。 |
| `td3.py` | `TrainTD3` 使用确定性 Actor、双 Critic、目标动作平滑和延迟策略更新。训练动作加高斯探索噪声。`TestTD3` 使用确定性 Actor。 |
| `ddpg.py` | `TrainDDPG` 使用确定性 Actor、一个 Critic 和目标网络。训练动作加 OU 噪声。`TestDDPG` 使用确定性 Actor。 |

### `PlannerUtils/` · 轨迹、网络、奖励和日志

| 文件 | 作用 |
| --- | --- |
| `Networks.py` | 定义 DDPG/TD3 的确定性 Actor、SAC 的高斯 Actor、通用 Q 网络。默认两层隐藏层，各 100 个神经元。`DoubleQNet` 每个实例输出一个 Q 值，SAC 和 TD3 各创建两个 Critic。 |
| `ReplayBuffers.py` | `OffPolicyBuffer` 保存状态、动作、下一状态、奖励、终止标志，并抽取训练批次。 |
| `RewardSignals.py` | 定义 `ProgressReward`，轨迹跟踪和端到端训练共用。 |
| `TrackLine.py` | 读取中心线或参考轨迹，计算相邻线段、进度、横向误差、参考速度和 Pure Pursuit 前视点。 |
| `TrainHistory.py` | 按回合累计奖励和长度，写训练 CSV，画奖励和进度随训练步数变化的曲线。 |
| `VehicleStateHistory.py` | 保存评估时的状态和控制动作，文件名是 `Testing_<MAP>/Lap_<编号>_history_<实验名>.npy`。 |
| `utils.py` | 公用工具，提供目录初始化、读取 `experiments/*.yaml` 和输出性能分析报告的函数。当前 `learn_once.py` 的参数直接写在脚本里。 |

### `f1tenth_gym/` · 仿真器

| 文件 | 作用 |
| --- | --- |
| `__init__.py` | 导出环境类和仿真模块中的符号。 |
| `f110_env.py` | `F110Env` 实现 `reset()`、`step()` 和 `render()`，处理地图选择、计时、计圈和终止。 |
| `base_classes.py` | `RaceCar` 推进单车状态，`Simulator` 管理车辆数组、采集观测和碰撞检查。这里实例化每辆车时指定 20 束 LiDAR。 |
| `dynamic_models.py` | 车辆运动学和动力学单轨模型、转向与加速度约束，以及把目标速度和转角转成加速度和转向速度的 `pid()`。 |
| `laser_models.py` | 读取占用地图、计算障碍距离、模拟激光射线和扫描噪声，提供基于碰撞时间的检查和地图边界检查。 |
| `collision_models.py` | 根据车身位置和尺寸生成轮廓，做车辆多边形碰撞检测。 |
| `rendering.py` | 用 pyglet 绘制地图和车辆，处理窗口、缩放和平移。 |
| `f110_env_backup.py` | 旧版环境代码，含通过 ZeroMQ 连接外部仿真进程的逻辑。当前入口导入的是 `f110_env.py`。 |

### `DataTools/` · 读已有结果并画图

| 文件 | 作用 |
| --- | --- |
| `GenerateTrajectoryAnalysis.py` | 读取测试 `.npy`，画横向误差、航向误差、速度、转角和侧偏等分析图。 |
| `GenerateVelocityProfiles.py` | 把车辆实际经过的路线画在地图上，用颜色表示车速。 |
| `MapData.py` | 为绘图加载地图、中心线和参考轨迹，并把世界坐标换成地图像素坐标。 |
| `plotting_utils.py` | 绘图辅助函数，包括读结果、求移动平均、插值和导出 PDF/SVG。 |

### `maps/` · 每张地图的四个配套文件

| `map_name` | 占用图 | 分辨率和原点 | 中心线 | 参考轨迹 |
| --- | --- | --- | --- | --- |
| `aut` | `aut.png` | `aut.yaml` | `aut_centerline.csv` | `aut_raceline.csv` |
| `aut_wide` | `aut_wide.png` | `aut_wide.yaml` | `aut_wide_centerline.csv` | `aut_wide_raceline.csv` |
| `esp` | `esp.png` | `esp.yaml` | `esp_centerline.csv` | `esp_raceline.csv` |
| `gbr` | `gbr.png` | `gbr.yaml` | `gbr_centerline.csv` | `gbr_raceline.csv` |
| `mco` | `mco.png` | `mco.yaml` | `mco_centerline.csv` | `mco_raceline.csv` |

`esp_map.svg` 是额外的矢量地图资源，仿真默认加载 `.png`。`maps/.gitkeep` 是目录占位文件。以 `aut` 为例，`aut.yaml` 的分辨率是 `0.05 m/像素`，原点是 `[-10.5, -22.0, 0]`。中心线 CSV 前四列是 `x, y, 右侧宽度, 左侧宽度`，当前进度计算用前两列。`TrackLine` 从参考轨迹 CSV 的第 2、3 列取坐标，第 6 列取参考速度。

自己画赛道时，先保证 PNG、YAML 和两条 CSV 使用同一套坐标。共享循环从 `[0, 0, 0]` 重置车辆，中心线加载也以原点处理首尾，因此自定义地图要检查起跑位姿和轨迹坐标。另一个细节是 `aut_wide.yaml` 的 `image` 字段写为 `f1_aut_wide.png`，仿真用同名的 `aut_wide.png` 能加载，`MapData.py` 按 `image` 字段找图时则需要先核对文件名。

### `Data/` 和 `.venv/` · 运行生成的文件

| 文件或目录 | 怎么看 |
| --- | --- |
| `Data/<run_name>/<run_name>_actor.pth` | 保存的 Actor 模型。可用来评估和回放。文件只包含 Actor，要接着原有训练状态更新还需要额外保存 Critic、优化器和经验池等。 |
| `training_data_episodes.csv` | 无表头，列依次为回合编号、累计奖励、该回合记录的步数、赛道进度百分比、圈速字段。现有训练代码没有给圈速字段赋值，通常是 0。 |
| `training_progresses_steps.png` | 每个训练回合的进度和 20 回合移动平均。横轴以 100 个已记录训练步为单位。 |
| `training_rewards_steps.png` | 每回合累计奖励和对应的移动平均。 |
| `Testing_<MAP>/Lap_*.npy` | 逐回合状态和动作。前 7 列为车辆状态，后 2 列为转向和速度命令。Pure Pursuit 和端到端评估会写这些文件。当前轨迹跟踪评估的保存调用被注释，所以 `Testing_AUT/` 可能是空目录，评估结果可以从终端读。 |
| `.venv/`、`__pycache__/` | 本地 Python 环境和解释器缓存。实验参数在本地入口和项目源码中修改。 |

## 3. 自己玩时可以改什么

### 先从 `learn_once.py` 改起

| 参数 | 本机当前值 | 怎么试 |
| --- | --- | --- |
| `run_name` | `"sac_aut_shiwan"` | 每次新训练都换一个名字，例如 `"sac_aut_steps_20000_seed42"`。本地脚本会拦截同名目录，作者的训练类会重新创建目录并清除同名旧结果。 |
| `steps` | `10000` | 在 `run_simulation_loop_steps(..., steps=...)` 调整。500 步可检查流程。在已有 10000 步基线上，可以保持其他条件相同，再跑 20000 步对比。 |
| `n_laps` | `10` | 在 `run_simulation_loop_laps(..., n_laps=...)` 调整。它表示评估尝试次数，每次可能完成一圈、碰撞或超时。对比实验用相同次数。 |
| `map_name` | `"aut"` | 可以先试 `"aut_wide"` 或 `"esp"`。主脚本的一个变量会同时改变训练与评估赛道。想测跨赛道效果，用第 4 节的仅评估命令。 |
| `np.random.seed()`、`torch.manual_seed()` | 都是 `42` | 对照实验尽量先保持相同。需要看结果是否稳定时，用几组种子重复。`F110Env` 的雷达随机种子另由 `seed` 参数控制，默认 `12345`。 |
| `torch.set_num_threads()` | `1` | 限制 PyTorch CPU 线程。保持 1 就能跑这套小网络，也便于比较运行时间。 |

每次只改一个影响训练的条件，并给新实验换名字。下面是三组可以直接照着做的对照。

| 想回答的问题 | 实验改动 | 保持相同 |
| --- | --- | --- |
| 训练更久后车能走多远 | `10000 → 20000` 步，改实验名 | SAC、`aut`、种子、评估次数和限速 |
| 低一点的限速是否更容易跑完 | 轨迹跟踪训练和评估中的 `MAX_SPEED = 4 → 3`，改实验名 | 地图、算法、步数、种子和评估次数 |
| SAC 和 TD3 哪个在这条赛道更稳 | 切换为 `TrainTD3` 和 `TestTD3`，改实验名 | 同一轨迹跟踪任务、地图、步数、种子、限速和评估次数 |

### 换算法时同时改训练类和评估类

在 `learn_once.py` 切换导入和以下两个调用，继续使用 `TrajectoryFollowTrain`、`TrajectoryFollowTest`，并换新的 `run_name`。

| 算法 | 导入位置 | 创建训练器和评估器的改动 |
| --- | --- | --- |
| SAC | `simple_f1tenth_drl.LearningAlgorithms.sac` | `TrajectoryFollowTrain(map_name, run_name, TrainSAC)` 和 `TestSAC(run_name, f"{run_dir}/")` |
| TD3 | `simple_f1tenth_drl.LearningAlgorithms.td3` | `TrajectoryFollowTrain(map_name, run_name, TrainTD3)` 和 `TestTD3(run_name, f"{run_dir}/")` |
| DDPG | `simple_f1tenth_drl.LearningAlgorithms.ddpg` | `TrajectoryFollowTrain(map_name, run_name, TrainDDPG)` 和 `TestDDPG(run_name, f"{run_dir}/")` |

例如换 TD3 后，核心几行是下面这样。原脚本的仿真循环、保存和退出逻辑照旧。

```python
from simple_f1tenth_drl.LearningAlgorithms.td3 import TrainTD3, TestTD3

# 在创建 run_dir 前命名，训练和评估使用同一个名字。
run_name = "td3_aut_steps_10000_seed42"

# 分别替换原脚本中创建 trainer 和 agent 的两行。
trainer = TrajectoryFollowTrain(map_name, run_name, TrainTD3)
agent = TestTD3(run_name, f"{run_dir}/")
```

如果想从轨迹跟踪改成雷达端到端，训练和测试两端一起换为 `EndToEndTrain`、`EndToEndTest`，使用新的实验名和新训练的模型。33 维路点输入和 41 维雷达输入需要各自的 Actor。

### 再试控制和奖励参数

| 参数 | 改哪里 | 改动的效果 |
| --- | --- | --- |
| `MAX_SPEED = 4` | `Planners/TrainTrajectoryFollow.py` 和 `Planners/TestTrajectoryFollow.py` 同步修改 | 同时改变目标车速上限和参考速度的归一化比例。可先试 `3`，用新实验名重训。若要低于 `2 m/s`，还要检查两边低速起步用的 `[0, 2]` 命令。 |
| `MAX_STEER = 0.4` | 同一对轨迹跟踪文件同步改 | 调整目标转角缩放，单位 rad。环境的默认物理转角限位约为 `±0.4189 rad`。 |
| `NUMBER_WAYPOINTS = 10` | 同一对轨迹跟踪文件同步改 | 调整参考轨迹预览长度。改成 8 后输入从 33 变成 27 维，需要重训。路点的实际预览距离还取决于 CSV 里点的间距。 |
| 进度系数 `10`、碰撞奖励 `-1` | `PlannerUtils/RewardSignals.py` 的 `ProgressReward` | 调整跑得更远和避免碰撞的相对激励。只改一项，比较独立评估的碰撞和进度。不同奖励定义下的累计奖励不宜直接比较。 |
| 动作保持步数 `10` | `train_agents.py` 的训练循环内写死为 `mini_i = 10`，评估端用 `n_sim_steps=10` | 如果两处都改为 5，在默认物理步长下，策略通常每 0.05 s 决策一次。这个改动也会改变相同步数的训练对应多少仿真时间。 |
| `LOOKAHEAD_DISTANCE = 1` | `Planners/PurePursuit.py` | 前视距离，单位 m。可在同一地图试 `0.8` 和 `1.2`，看急弯转向、横向误差和碰撞。 |
| `MAX_SPEED = 8`、`WHEELBASE = 0.33` | `Planners/PurePursuit.py` | Pure Pursuit 的车速上限与几何轴距。比较 Pure Pursuit 和 RL 时，对齐赛道、车辆参数、目标速度上限和控制周期，并检查两边的起步动作。 |

端到端任务对应的常量在 `TrainEndToEnd.py` 和 `TestEndToEnd.py`。`NUMBER_SCANS` 改变堆叠帧数，`RANGE_FINDER_SCALE` 改变扫描值的缩放。`NUMBER_BEAMS` 还要配合 `f1tenth_gym/base_classes.py` 中实际输出的束数。改动输入维度后，训练和评估都使用新布局。

### 最后再动算法和车辆模型

| 参数 | 默认值和位置 | 适合研究什么 |
| --- | --- | --- |
| SAC 学习率 `LR` | `1e-3`，`LearningAlgorithms/sac.py` | 同时作用于 Actor、Critic 和熵系数的优化器。可以和 `3e-4` 做单变量对照。 |
| SAC 批大小 `BATCH_SIZE` | `100`，同上 | 每次更新抽取多少条经验，也决定至少攒多少条经验才开始更新。 |
| SAC `GAMMA`、`TAU` | `0.99`、`0.01`，同上 | `GAMMA` 决定未来奖励的折扣，`TAU` 决定目标 Critic 跟随当前 Critic 的速度。 |
| SAC `train(iterations=2)` | `2`，同上 | 每次调用更新几轮，影响训练量和 CPU 时间。 |
| TD3 探索和更新参数 | `EXPLORE_NOISE=0.1`、`POLICY_NOISE=0.2`、`NOISE_CLIP=0.5`、`POLICY_FREQUENCY=2`，位于 `td3.py` | 分别控制训练探索、目标动作平滑、目标噪声限幅、Actor 延迟更新间隔。延迟条件按每次 `train()` 的内层循环索引计算。 |
| DDPG 学习率和批大小 | `lr_mu=0.0005`、`lr_q=0.001`、`BATCH_SIZE=32`，位于 `ddpg.py` | 分别调整 Actor 学习率、Critic 学习率和采样量。 |
| 网络宽度 | `NN_LAYER_1 = NN_LAYER_2 = 100`，`PlannerUtils/Networks.py` | 网络大小和训练开销。三个算法共用这里的定义，改宽度后用新实验重训。 |
| 经验池容量 | `MEMORY_SIZE = 100000`，`PlannerUtils/ReplayBuffers.py` | 长训练时要看当前实现。写满后指针归零，`size()` 和抽样范围也随指针重置。容量指存入的经验数，和外层训练步数有区别。 |
| 车辆和物理参数 | `f1tenth_gym/f110_env.py` 的 `F110Env(...)`，默认 `timestep=0.01`，默认积分器为 Euler | 可研究路面摩擦 `mu`、车身尺寸、转角和加速度上限。在入口传 `params` 时需传完整字典。改变车辆物理条件后，训练和评估应明确用的是哪一套参数。 |

## 4. 怎么验证自己的改动

### 跑一次新实验并保留日志

```bash
cd ~/linfw/simple_f1tenth_drl-master
source .venv/bin/activate
export MPLBACKEND=Agg
export PYGLET_HEADLESS=true

# 先在 learn_once.py 中设定一个新的 run_name。
mkdir -p logs
set -o pipefail
python -u learn_once.py 2>&1 | tee logs/sac_aut_steps_20000_seed42.log
```

日志文件名可以跟随自己的 `run_name`。评估至少看三项。

- **碰撞次数。** `Colission: True` 表示这次撞了。原日志里的 `Test lap complete` 表示本次评估结束，也会在碰撞后出现。
- **完成圈数或赛道进度。** `Lap p` 是根据车辆结束位置计算的轨迹进度。正式记录完成率时，最好用最终观测的 `lap_counts[0] > 0` 且无碰撞。只看 `Lap p` 容易误判起终点附近的回合。
- **完赛时间。** 同地图、同条件下，只比较成功完成的回合。很早撞车的回合也会打印一个较小的 `Time`。

训练 CSV 和曲线用于观察训练过程。控制效果看独立评估，并记下每组的种子、步数和配置。SAC 的评估动作仍有采样随机性，同一个模型可以多次评估。`Episode` 是结束回合数，日志的 `Step` 来自训练记录器，和脚本的外层 `steps` 属于不同计数。

### 只测试已有模型

在已激活环境的项目根目录执行下面的命令。例子加载你现有的 `sac_aut_shiwan`。把 `map_name` 改成 `"esp"` 可以测试同一个模型在另一条赛道的表现。

```bash
python - <<'PY'
import torch

from simple_f1tenth_drl.LearningAlgorithms.sac import TestSAC
from simple_f1tenth_drl.Planners.TestTrajectoryFollow import TrajectoryFollowTest
from simple_f1tenth_drl.f1tenth_gym.f110_env import F110Env
from simple_f1tenth_drl.train_agents import run_simulation_loop_laps

torch.set_num_threads(1)
torch.manual_seed(42)

run_name = "sac_aut_shiwan"
map_name = "aut"
env = F110Env(map=map_name, num_agents=1)
agent = TestSAC(run_name, f"Data/{run_name}/")
planner = TrajectoryFollowTest(agent, map_name, run_name)
run_simulation_loop_laps(env, planner, n_laps=3)
env.close()
PY
```

用上述命令在临时目录里复跑过这份 Actor。两组评估各自从种子 42 开始，使用相同的模型和动作设置。

| 评估赛道 | 3 次结果 |
| --- | --- |
| `aut`，训练用赛道 | 无碰撞，进度都为 `99.7%`，用时 `38.20`、`38.25`、`38.32` 秒 |
| `esp`，换一条赛道 | 全部碰撞，三次都是 `1.30` 秒、`0.9%` 进度 |

这组对照可以作为后续实验的起点。例如先按相同步数在 `esp` 单独训练，再用相同评估命令测它在 `esp` 的表现。

想在有图形桌面的 Ubuntu 上看回放，可以在运行前执行 `unset PYGLET_HEADLESS`，并在上述 Python 代码中调用评估循环之前加上 `import simple_f1tenth_drl.train_agents as loops` 和 `loops.RENDER_ENV = True`。建议先用 1 个评估回合确认窗口和地图。

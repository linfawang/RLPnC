# PPO 自动驾驶 CPU 入门项目：HighwayEnv 赛车控制

这是一个适合入门的 **PPO + 连续转向控制** 示例：用 [Stable-Baselines3（SB3）](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html) 实现 PPO，用 [HighwayEnv](https://github.com/Farama-Foundation/HighwayEnv) 的 `racetrack-v0` 提供二维车辆仿真。策略读入局部占据栅格，输出转向动作，学习沿赛道行驶并避免碰撞。它是自动驾驶控制的教学仿真，不是可部署的道路自动驾驶系统。

PPO 的数学原理、算法流程和调参方法见[《PPO 强化学习算法详解》](PPO强化学习算法详解.md)。本文只讲这个项目怎样构成一个控制任务、怎样准备环境和编写训练/评估代码。

**验证边界：**本文依据 HighwayEnv 官方环境说明、对应版本源码和 SB3 官方接口整理。CPU 版 PyTorch、SB3 2.4.1 和 HighwayEnv 1.10.1 的下载安装曾成功；应要求没有执行训练、加载或评估，也没有产生驾驶效果数据。下面的代码是供你运行的入门示例，不声称已跑通完整训练，更不保证某个步数能学会赛道。

## 1. 为什么先选这个项目

- **任务符合连续控制。**PPO 输出连续转向，不是只在几个离散动作中做选择。
- **观测轻量。**默认是局部占据栅格，不是摄像头图像，可用全连接网络处理，不必先训练视觉 CNN。
- **部署简单。**纯 Python 仿真，不需要 CARLA 服务端、ROS 2、Gazebo、CUDA 或独立显卡。`device="cpu"` 明确让 PyTorch 使用 CPU。
- **控制接口清晰。**能直接把 PPO 的观测、随机动作、价值估计和奖励对应到一辆车。

这里“CPU 可运行”指软件不依赖 GPU，并不表示任意电脑上都有固定训练时长。实际速度受 CPU、环境步进开销、并行环境数和 PyTorch 线程数影响。SB3 文档指出，小网络 PPO 通常优先在 CPU 上运行，GPU 不一定更快；先用一个环境跑通，再考虑 `SubprocVecEnv`，不要一开始开很多进程。[SB3 PPO 官方说明](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)

## 2. 环境到底在控制什么

`racetrack-v0` 的官方任务是沿闭环赛道行驶并避开其他车辆。这个版本为复现保留；新实验可以改用官方推荐的 `racetrack-v1`，它默认支持跨相连车道搜索邻车。换环境 ID 后属于另一组实验，结果不应混用。[官方赛道说明与版本差异](https://highway-env.farama.org/environments/racetrack/)

### 观测：车辆周围的占据栅格

默认 `OccupancyGrid` 观测包含两个通道：

- `presence`：相应位置是否有车辆；
- `on_road`：相应位置是否属于道路。

栅格范围在纵向和横向均为 `[-18, 18]`，步长为 `3`，所以每个方向有 `36 / 3 = 12` 格。`as_image=False` 时，输入形状为 `(2, 12, 12)`；SB3 的 `MlpPolicy` 将其展平成 288 维向量。`align_to_vehicle_axes=True` 使栅格跟随自车坐标轴，而不是固定在世界坐标轴上。

它表达的是局部几何和道路占据，不是摄像头画面，也不直接等价于完整车辆动力学状态。增加车速、邻车速度等特征后，需要重新核对观测形状并重新训练。[官方占据栅格定义](https://highway-env.farama.org/observations/#occupancy-grid)、[HighwayEnv 1.10.1 源码](https://github.com/Farama-Foundation/HighwayEnv/blob/v1.10.1/highway_env/envs/racetrack_env.py)

### 动作：默认只学习转向

默认配置为：

```python
"action": {
    "type": "ContinuousAction",
    "longitudinal": False,
    "lateral": True,
    "target_speeds": [0, 5, 10],
}
```

因此动作是一维 `Box(-1, 1, shape=(1,))`，映射为转向命令。`ContinuousAction` 把纵向加速度固定为 `0`；`racetrack-v0` 默认使用 `Vehicle` 运动学模型，而不是由 PPO 控制油门和刹车。这个任务主要学习给定行驶条件下的横向控制，不能把它描述成“PPO 同时输出油门、刹车和方向盘”，也不能把纵向速度说成由本策略主动调节。

`ContinuousAction` 的通用接口允许同时开启 `longitudinal` 和 `lateral`，此时动作依次是 `[加速度, 转向]`，先映射到 `[-1, 1]`，再换成物理控制量。通用加速度范围是 `[-5, 5] m/s²`，通用转向范围是 `[-π/4, π/4] rad`，但仍要检查具体车辆类的限位与控制器。[官方连续动作接口](https://highway-env.farama.org/actions/#continuous-actions)、[动作实现源码](https://github.com/Farama-Foundation/HighwayEnv/blob/v1.10.1/highway_env/envs/common/action.py)

### 奖励和回合

环境每步把以下分量合成为一个标量：

| 分量 | 默认含义 |
| --- | --- |
| `lane_centering_reward` | `1 / (1 + 4 × 横向偏差²)`，鼓励靠近车道中心；偏差单位由环境几何坐标给出。 |
| `action_reward` | 动作范数，乘以 `-0.3`，惩罚过大的控制动作。 |
| `collision_reward` | 是否碰撞，乘以 `-1`。 |
| `on_road_reward` | 是否在路上；不在路上时，合成奖励为零。 |

合成后还将数值从以碰撞惩罚为下界的区间映射到 `[0, 1]`，再乘以在路上标记。因此不能把打印出的奖励直接理解为“居中得分减去碰撞扣分”，也不要与自定义奖励的数值直接比较。[奖励实现源码](https://github.com/Farama-Foundation/HighwayEnv/blob/v1.10.1/highway_env/envs/racetrack_env.py)

仿真频率为 15 Hz，策略频率为 5 Hz，所以一次 PPO 决策对应约 0.2 秒仿真时间，期间保持该控制动作。默认 `duration=300` 表示 300 秒仿真时间，对应最多约 1500 次决策。碰撞使 `terminated=True`；到时使 `truncated=True`。这两种结束必须区分，尤其是自己实现 PPO 的价值自举时。[Gymnasium `step()` 接口](https://gymnasium.farama.org/api/env/#gymnasium.Env.step)

注意：在这个版本的 `RacetrackEnv` 中，碰撞和时间是显式回合结束条件；不要把 `terminated` 一概解释成“出赛道”，也不要把 `truncated` 一概解释成“成功跑完一圈”。评估应另外记录进度、碰撞和驶离道路等指标。

## 3. 准备独立 Python 环境

以下命令适用于 Linux Bash。建议 Python 3.11，并将新环境放在单独的工作目录，不与现有 `simple_f1tenth_drl` 的 Python 3.8 环境混用。

### 使用 uv

```bash
mkdir -p ~/linfw/ppo_highway
cd ~/linfw/ppo_highway
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install 'torch==2.4.1+cpu' --index-url https://download.pytorch.org/whl/cpu
uv pip install 'stable-baselines3==2.4.1' 'highway-env==1.10.1' 'numpy==1.26.4'
```

`torch==2.4.1+cpu` 是 CPU 专用 wheel，不安装 CUDA 运行时。[PyTorch 历史版本安装说明](https://pytorch.org/get-started/previous-versions/)

如果官方 PyTorch 源连接超时，Linux x86_64 + CPython 3.11 可尝试下面这个镜像直链。它适用于这组特定解释器与平台，不要复制到 macOS、ARM 或其他 Python 小版本。

```bash
uv pip install 'torch @ https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.4.1%2Bcpu-cp311-cp311-linux_x86_64.whl'
```

此镜像的上述 CPU wheel 曾下载安装成功；其余安装步骤和完整训练未做端到端验证。

### 使用标准 venv

已经安装 Python 3.11 时，可以不使用 uv：

```bash
cd ~/linfw/ppo_highway
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install 'torch==2.4.1+cpu' --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'stable-baselines3==2.4.1' 'highway-env==1.10.1' 'numpy==1.26.4'
```

锁版本是为了让这份教程的接口和环境定义可核对，不代表它们是当前最新版本。以后升级时，要重新检查环境默认值、模型兼容性和 SB3 参数。

## 4. 完整训练、保存与独立评估代码

在工作目录新建 `train_racetrack.py`，写入：

```python
from pathlib import Path

import gymnasium as gym
import highway_env  # 注册 racetrack-v0 等 HighwayEnv 环境。
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

ENV_ID = "racetrack-v0"
SEED = 42
TOTAL_TIMESTEPS = 200_000
MODEL_PATH = Path("ppo_racetrack.zip")
N_EVAL_EPISODES = 5


def make_env(render_mode=None):
    env = gym.make(ENV_ID, render_mode=render_mode)
    return Monitor(env)


def main():
    if MODEL_PATH.exists():
        raise FileExistsError(f"保留旧模型，请移走或重命名 {MODEL_PATH}")

    torch.set_num_threads(1)
    train_env = make_env()
    print("观测空间：", train_env.observation_space)
    print("动作空间：", train_env.action_space)

    model = PPO(
        "MlpPolicy",
        train_env,
        device="cpu",
        seed=SEED,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.0,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
    )

    try:
        model.learn(total_timesteps=TOTAL_TIMESTEPS)
        model.save(MODEL_PATH)
    finally:
        train_env.close()

    del model
    eval_env = make_env()
    model = PPO.load(MODEL_PATH, env=eval_env, device="cpu")

    try:
        for episode in range(N_EVAL_EPISODES):
            obs, _ = eval_env.reset(seed=1000 + episode)
            episode_return = 0.0
            episode_length = 0
            last_info = {}

            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = eval_env.step(action)
                episode_return += float(reward)
                episode_length += 1
                last_info = info
                if terminated or truncated:
                    break

            print(
                f"评估 {episode + 1}: return={episode_return:.3f}, "
                f"length={episode_length}, crashed={last_info['crashed']}, "
                f"final_speed={last_info['speed']:.2f} m/s, "
                f"final_time={eval_env.unwrapped.time:.1f} s"
            )
    finally:
        eval_env.close()


if __name__ == "__main__":
    main()
```

先运行：

```bash
cd ~/linfw/ppo_highway
source .venv/bin/activate
python train_racetrack.py
```

这组 `n_steps=1024` 表示每个更新收集 1024 条环境交互；单环境下一个 rollout 就是 1024 条。`batch_size=256` 表示每轮把 rollout 分成 4 个小批次，`n_epochs=10` 表示重复优化 10 轮。这里的步数是决策步，不是仿真器的物理积分步。200000 个目标步对应约 196 次 rollout，SB3 以完整 rollout 为更新单位，最后可能略超过目标步数。

先用较小的 `TOTAL_TIMESTEPS=2048` 检查安装、保存和评估流程，再恢复较长训练。2048 步只能算流程冒烟测试，不能据此判断 PPO 是否有效。200000 也只是实验起点，不是此任务已验证的收敛配置。训练实际花多久、能否稳定学会，都应由你的运行结果决定。

如果只想演示 API，官方最短写法如下；它没有独立评估和固定参数，不应省略这些步骤后就把保存模型当作有效控制器：

```python
import gymnasium as gym
import highway_env
from stable_baselines3 import PPO

env = gym.make("racetrack-v0")
model = PPO("MlpPolicy", env, device="cpu", verbose=1, seed=42)
model.learn(total_timesteps=10_000)
model.save("ppo_racetrack")
env.close()
```

## 5. 怎么看结果

### 训练日志

- `rollout/ep_rew_mean`：近期训练回合的平均累计奖励，受探索和回合长度影响。
- `rollout/ep_len_mean`：近期平均回合长度。变长可能意味着存活更久，但仍需结合碰撞和轨迹。
- `train/approx_kl`：新旧策略分布的近似差异，辅助发现更新过猛；不是精确的每次更新硬约束。
- `train/clip_fraction`：本次优化中被裁剪目标影响的数据比例。
- `train/policy_gradient_loss`、`train/value_loss`、`train/entropy_loss`：策略、价值和熵相关项。价值 loss 下降不自动等于控制变好，熵下降也不自动等于收敛成功。

### 独立评估

上面的代码在训练结束后重新加载模型，使用 `deterministic=True`，关闭动作采样随机性，并用不同于训练种子的固定初始环境种子运行 5 回合。至少记录：

1. **碰撞率**：`info["crashed"]`，不要只看 `return`。
2. **行驶时间或回合长度**：碰撞很快结束与时间上限结束应分开。
3. **轨迹与横向误差**：需要另行从车辆位置、车道局部坐标中记录；高累计奖励不能代替这些控制指标。
4. **速度轨迹**：示例打印的是最后一个时刻的速度，不是平均速度或舒适性的充分指标。
5. **随机性**：多个训练种子重复训练，报告均值和波动；固定一个模型只评估 5 次不能证明训练稳定。

训练回合奖励不能直接当测试成绩。训练时会采样探索动作，评估则取分布的确定性代表动作；两者的表现可以差别很大。不同奖励权重下的回报也不可直接比较。[深度 RL 统计不确定性研究](https://arxiv.org/abs/2108.13264)

有桌面环境时，可把评估环境改成：

```python
eval_env = make_env(render_mode="human")
```

它会打开 Pygame 窗口；纯终端或 SSH 会话没有显示服务时，先保持无渲染模式。画图/录像不是训练的必要条件，也不建议为跑一次窗口而先引入 CARLA 等更大的依赖。

## 6. 从只学转向扩展到纵向控制

要让 PPO 同时输出加速度和转向，可给训练和评估使用同一份配置：

```python
CONFIG = {
    "action": {
        "type": "ContinuousAction",
        "longitudinal": True,
        "lateral": True,
    },
    "observation": {
        "type": "OccupancyGrid",
        "features": ["presence", "on_road", "x", "y", "vx", "vy"],
        "grid_size": [[-18, 18], [-18, 18]],
        "grid_step": [3, 3],
        "features_range": {
            "x": [-20, 20],
            "y": [-20, 20],
            "vx": [-10, 10],
            "vy": [-10, 10],
        },
        "as_image": False,
        "align_to_vehicle_axes": True,
    },
}

env = gym.make("racetrack-v0", config=CONFIG)
print(env.observation_space)  # 以实际输出为准。
print(env.action_space)       # 应为两维 Box。
```

这开启了纵向动作，并把车辆位置、速度也写入占据栅格；`features_range` 将这些特征归一化到约 `[-1, 1]`。此时输入为 6 个通道，共 864 个特征，动作变为 2 维；SB3 仍可先用 `MlpPolicy`，但不能沿用旧的输入/输出维度模型。归一化范围是网络预处理，不会扩大仿真感知范围，超出范围的值默认被截断。不要训练时用默认观测、评估时换成另一套特征。也不要只改训练环境却忘记评估环境。

如果换成 `parking-v0`，观测是包含 `observation`、`achieved_goal`、`desired_goal` 的字典，应使用 `MultiInputPolicy`，不是默认 `MlpPolicy`。它是目标条件泊车控制，与赛道转向不是同一任务。[泊车环境官方说明](https://highway-env.farama.org/environments/parking/)

## 7. 常见问题怎么查

| 现象 | 先检查什么 |
| --- | --- |
| `No module named ...` | 是否激活了本项目的 `.venv`；安装和运行是否使用同一个解释器。 |
| 误用 CUDA/报 GPU 错 | 安装 CPU wheel，模型创建和加载均显式使用 `device="cpu"`。 |
| 环境未注册 | 保留 `import highway_env`，再用 `gym.make("racetrack-v0")`。 |
| 动作维度不符 | 默认只转向是一维；开启纵向控制后是两维。打印 `action_space`。 |
| 字典观测报错 | `parking-v0` 等 Dict 观测使用 `MultiInputPolicy`。 |
| 回合很短、奖励不变 | 检查车辆是否碰撞、是否驶离道路，以及观测中道路/车辆通道是否真的变化。 |
| 训练慢 | 先关闭渲染、限制小网络的 CPU 线程；再测量环境和网络更新各自耗时。不要盲目增加并行进程。 |
| 奖励高但车开得不好 | 检查奖励漏洞，并加入碰撞、进度、横向误差和速度轨迹等独立指标。 |
| 新配置加载旧模型失败 | 输入/输出形状或预处理变了，应新训模型，或完全还原旧配置。 |

`highway-env` 已包含 Gymnasium 依赖；SB3 已包含 PyTorch 依赖。这里显式安装 CPU 版 PyTorch，是为了避免默认拉取不必要的 GPU 软件包。除非官方依赖解析另有要求，不要再额外安装旧版 `gym` 替代 `gymnasium`。

## 8. 后续选择

- **继续学 PPO 代码：**先读 SB3 的 PPO 接口，再对照 CleanRL 的单文件 `ppo_continuous_action.py`，理解 rollout、GAE、minibatch 和 log-probability 的实际组织。[CleanRL PPO](https://docs.cleanrl.dev/rl-algorithms/ppo/)
- **要路口、匝道等更复杂的 3D 场景：**可研究 MetaDrive 官方 PPO 示例。它仍是另一个仿真任务，先验证状态输入再考虑图像输入。[MetaDrive 训练文档](https://metadrive-simulator.readthedocs.io/en/latest/training.html)
- **要接你现有的 F1TENTH 轨迹跟踪：**`simple_f1tenth_drl` 已有 SAC/TD3/DDPG，并非原生 PPO 项目。可以另建 PPO 分支，复用轨迹观测与动作映射，但要把基于 replay buffer 的训练循环改为 PPO 的分批 rollout，并补充价值网络、GAE 和日志。不能只换类名。[本仓库 F1TENTH 导读](simple_f1tenth_drl%20项目源码导读.md)
- **要真实机器人或车端部署：**先补齐执行器约束、安全过滤、故障回退和独立系统验证。本项目的奖励和仿真成绩不能作为真实车辆安全性证据。

## 资料来源

1. Schulman 等，[PPO 原论文](https://arxiv.org/abs/1707.06347)。
2. SB3 2.4.1，[PPO 参数、CPU 说明和接口](https://stable-baselines3.readthedocs.io/en/v2.4.1/modules/ppo.html)。
3. HighwayEnv，[Racetrack 环境及默认配置](https://highway-env.farama.org/environments/racetrack/)、[连续动作](https://highway-env.farama.org/actions/#continuous-actions)、[观测](https://highway-env.farama.org/observations/)。
4. HighwayEnv 1.10.1，[赛道、奖励和回合实现](https://github.com/Farama-Foundation/HighwayEnv/blob/v1.10.1/highway_env/envs/racetrack_env.py)。
5. Gymnasium，[`Env.step()` 的终止与截断语义](https://gymnasium.farama.org/api/env/#gymnasium.Env.step)。
6. PyTorch，[历史版本与 CPU wheel 安装](https://pytorch.org/get-started/previous-versions/)。

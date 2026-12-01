# RLPnC · 强化学习用于规划与控制

从一个小仿真开始。先学会把任务写成状态、动作和奖励，再看规划算法如何利用已知模型，最后尝试用强化学习训练连续控制策略。下面用移动机器人和单摆作例子。

## 规划、控制和强化学习各解决什么问题

- **路径规划**根据地图和目标计算可行路线。比如为移动机器人找出一条绕开障碍的路线。[LaValle《Planning Algorithms》第 2 章](https://lavalle.pl/planning/ch2.pdf)
- **反馈控制**根据系统当前状态计算控制输入。比如根据机器人当前的位置和朝向调节速度与转向，使它跟上参考轨迹。[MIT《Underactuated Robotics》LQR 与轨迹稳定](https://underactuated.mit.edu/lqr.html)
- **强化学习**利用交互中的状态、动作和奖励学习策略。学到的策略可以选择下一步往哪里走，也可以直接输出连续的控制输入。[Sutton 与 Barto《Reinforcement Learning: An Introduction》第 3 章](https://mitpress.mit.edu/9780262039246/reinforcement-learning/)、[SAC 原论文](https://proceedings.mlr.press/v80/haarnoja18b.html)

## 建议学习顺序

1. **强化学习基础。**先看 Sutton 与 Barto 第 2 版的第 3 章，掌握马尔可夫决策过程（MDP）、回报、策略和价值函数。接着读第 6.5 节，配合下面的 FrozenLake 练习理解表格 Q-learning。也可以先从 David Silver 的第 1、2 讲入手。[MIT Press 教材目录](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/10094/Toc.pdf?dl=1)、[David Silver 课程与讲义](https://davidstarsilver.wordpress.com/teaching/)
2. **把规划与学习放在同一个问题里比较。**在同一张网格上，给定地图后用 Dijkstra 或 A* 求路径，再和通过交互训练出的 Q-learning 策略比较。想进一步理解规划和强化学习的联系，可以读教材第 4.4 节的价值迭代，再读第 8.2 节的 Dyna，了解如何用学到的环境模型生成模拟经验。[LaValle《Planning Algorithms》第 2 章](https://lavalle.pl/planning/ch2.pdf)、[MIT Press 教材目录](https://mitp-content-server.mit.edu/books/content/sectbyfn/books_pres_0/10094/Toc.pdf?dl=1)、[Sutton 的 Dyna 论文](https://www.sciencedirect.com/science/chapter/edited-volume/pii/B9781558601413500304)
3. **理解反馈控制。**读 MIT 的单摆讲义，先辨认摆角、角速度和输入力矩。然后看 LQR（线性二次调节器）如何利用模型在直立点附近设计反馈，理解动作为什么要随当前状态变化。[MIT 单摆讲义](https://underactuated.mit.edu/pend.html)、[MIT LQR 讲义](https://underactuated.mit.edu/lqr.html)
4. **尝试连续动作强化学习。**在 Gymnasium 的 `Pendulum-v1` 上跑 Stable-Baselines3 的 SAC 示例。先弄清楚策略收到的观测和它输出的力矩，再用独立的评估回合记录平均回报与摆角变化。[Gymnasium 单摆环境](https://gymnasium.farama.org/environments/classic_control/pendulum/)、[Stable-Baselines3 SAC 示例](https://stable-baselines3.readthedocs.io/en/v2.9.0/modules/sac.html#example)

## 第一个练习 · 让智能体走过冰湖

1. 用 Python 创建 `gymnasium.make("FrozenLake-v1", map_name="4x4", is_slippery=False)`。确认每个状态对应一个格子，动作是上下左右四个方向，只有到达目标才得到 1 分。[Gymnasium FrozenLake 环境说明](https://gymnasium.farama.org/environments/toy_text/frozen_lake/)
2. 先用随机动作跑 100 局，记录到达终点的比例。再照官方教程训练一张 16 行、4 列的 Q 表。训练结束后固定 Q 表，每一步选择当前格子里 Q 值最高的动作，查看能否到达终点并记下步数。[Gymnasium 表格 Q-learning 教程](https://gymnasium.farama.org/tutorials/training_agents/frozenlake_q_learning/)
3. 把冰洞视为障碍、每步代价设为 1，用广度优先搜索在同一张地图上求最短路径。比较两条路线的步数，观察已知地图的搜索与通过交互学习策略各用了哪些信息。[LaValle《Planning Algorithms》第 2 章](https://lavalle.pl/planning/ch2.pdf)

完成练习后，试着用自己的话解释终点奖励怎样影响前面格子的动作选择，以及训练时为什么要探索。

## 后续资料怎么整理

新增资料可按强化学习基础、规划、控制、实验四个主题补到这个索引里。每项保留原始链接或本地相对路径、阅读状态（待读、在读、读完）以及一句话说明它能帮你回答什么问题。

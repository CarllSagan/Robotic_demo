import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np
import torch
from stable_baselines3 import PPO
import os
import time
import threading

# ====================== 1. 配置路径 ======================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
XML_PATH = os.path.join(CURRENT_DIR, "cartpole3d.xml")
MODEL_PATH = os.path.join(CURRENT_DIR, "cartpole3d_ppo_mujoco")  # 替换为你的模型路径
# MODEL_PATH = os.path.join(CURRENT_DIR, "best_model_3d/best_model")  # 最优模型路径

# ====================== 2. 全局变量：控制窗口状态 ======================
WINDOW_OPEN = True  # 标记窗口是否打开
RENDER_FPS = 60     # 目标帧率（和现实速度一致，60 FPS）
STEP_DELAY = 1.0 / RENDER_FPS  # 每步休眠时间（秒）

# ====================== 3. 自定义3D CartPole环境（适配实时渲染） ======================
class CartPole3DEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": RENDER_FPS}

    def __init__(self, render_mode=None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.viewer = None
        self.last_render_time = time.time()  # 记录上一次渲染时间

        # 动作空间
        self.action_space = spaces.Box(
            low=np.array([-10.0, -10.0]),
            high=np.array([10.0, 10.0]),
            dtype=np.float32
        )

        # 观测空间
        self.observation_space = spaces.Box(
            low=np.array([-5.0, -5.0, -10.0, -10.0, -np.pi, -np.pi, -10.0, -10.0]),
            high=np.array([5.0, 5.0, 10.0, 10.0, np.pi, np.pi, 10.0, 10.0]),
            dtype=np.float32
        )

        self.max_steps = 10000  # 增大最大步数，避免提前截断
        self.current_step = 0

    def _get_obs(self):
        obs = np.array([
            self.data.qpos[0], self.data.qpos[1],  # 小车XY位置
            self.data.qvel[0], self.data.qvel[1],  # 小车XY速度
            self.data.qpos[2], self.data.qpos[3],  # 摆杆XY角度
            self.data.qvel[2], self.data.qvel[3]   # 摆杆XY角速度
        ], dtype=np.float32)
        return obs

    def _get_reward(self):
        pole_angle_x = self.data.qpos[2]
        pole_angle_y = self.data.qpos[3]
        angle_reward = np.cos(pole_angle_x) * np.cos(pole_angle_y)
        cart_x = self.data.qpos[0]
        cart_y = self.data.qpos[1]
        pos_reward = np.exp(-0.5 * (cart_x**2 + cart_y**2))
        vel_penalty = np.exp(-0.1 * (self.data.qvel[0]**2 + self.data.qvel[1]**2))
        total_reward = 10 * angle_reward + 5 * pos_reward + 2 * vel_penalty
        return total_reward

    def _is_terminated(self):
        pole_angle_x = abs(self.data.qpos[2])
        pole_angle_y = abs(self.data.qpos[3])
        cart_x = abs(self.data.qpos[0])
        cart_y = abs(self.data.qpos[1])
        # 放宽终止条件，让仿真更持久
        if pole_angle_x > np.pi/3 or pole_angle_y > np.pi/3 or cart_x > 4.0 or cart_y > 4.0:
            return True
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        # 初始角度更小，让摆杆更容易平衡
        self.data.qpos[2] = np.random.uniform(-0.05, 0.05)
        self.data.qpos[3] = np.random.uniform(-0.05, 0.05)
        self.current_step = 0
        self.last_render_time = time.time()
        return self._get_obs(), {}

    def step(self, action):
        # 设置动作
        self.data.ctrl[0] = action[0]
        self.data.ctrl[1] = action[1]

        # 执行仿真步
        mujoco.mj_step(self.model, self.data)
        self.current_step += 1

        # 计算奖励和终止条件
        reward = self._get_reward()
        terminated = self._is_terminated()
        truncated = self.current_step >= self.max_steps
        done = terminated or truncated

        # 实时渲染（控制帧率）
        if self.render_mode == "human":
            self._render_realtime()

        return self._get_obs(), reward, terminated, truncated, {}

    def _render_realtime(self):
        """实时渲染：控制帧率和现实速度一致"""
        # 计算需要休眠的时间（补帧，确保FPS稳定）
        current_time = time.time()
        elapsed_time = current_time - self.last_render_time
        sleep_time = max(0, STEP_DELAY - elapsed_time)
        time.sleep(sleep_time)

        # 更新渲染窗口
        if self.viewer is None:
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
            # 启动线程检测窗口是否关闭
            threading.Thread(target=self._check_window_closed, daemon=True).start()
        self.viewer.sync()
        self.last_render_time = time.time()

    def _check_window_closed(self):
        """后台检测窗口是否关闭，更新全局标记"""
        global WINDOW_OPEN
        while self.viewer.is_running():
            time.sleep(0.1)
        WINDOW_OPEN = False
        print("\n检测到可视化窗口已关闭，停止仿真...")

    def close(self):
        """关闭窗口"""
        global WINDOW_OPEN
        WINDOW_OPEN = False
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

# 注册环境
gym.register(
    id="CartPole3D-v0",
    entry_point=lambda render_mode=None: CartPole3DEnv(render_mode=render_mode),
    max_episode_steps=10000
)

# ====================== 4. 实时可视化评估主函数 ======================
def main():
    global WINDOW_OPEN

    # 1. 加载模型
    print(f"正在加载模型: {MODEL_PATH}")
    try:
        model = PPO.load(MODEL_PATH, device=torch.device("cpu"))
        print("模型加载成功！")
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 2. 创建实时渲染环境
    env = gym.make("CartPole3D-v0", render_mode="human")
    print(f"\n开始实时仿真（帧率：{RENDER_FPS} FPS）...")
    print("提示：关闭MuJoCo窗口即可停止仿真\n")

    # 3. 持续仿真直到窗口关闭
    episode_count = 0
    while WINDOW_OPEN:
        episode_count += 1
        obs, info = env.reset(seed=episode_count)
        done = False
        total_reward = 0
        step_count = 0

        print(f"\n===== Episode {episode_count} =====")
        while WINDOW_OPEN and not done:
            # 模型预测动作（确定性策略，避免随机）
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            step_count += 1
            done = terminated or truncated

            # 每50步打印一次状态（避免控制台刷屏）
            if step_count % 50 == 0:
                pole_angle_x = np.degrees(obs[4])
                pole_angle_y = np.degrees(obs[5])
                cart_pos_x = obs[0]
                cart_pos_y = obs[1]
                print(f"Step {step_count} | 摆杆角度(X/Y): {pole_angle_x:.1f}°/{pole_angle_y:.1f}° | 小车位置(X/Y): {cart_pos_x:.2f}/{cart_pos_y:.2f} | 累计奖励: {total_reward:.1f}")

        # 打印Episode总结
        if WINDOW_OPEN:
            done_reason = "摆杆倾斜/小车越界" if terminated else "达到最大步数"
            print(f"Episode {episode_count} 结束 | 总步数: {step_count} | 总奖励: {total_reward:.2f} | 终止原因: {done_reason}")
        else:
            break

    # 清理环境
    env.close()
    print("\n仿真结束！")

if __name__ == "__main__":
    main()
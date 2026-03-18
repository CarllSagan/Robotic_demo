import gymnasium as gym
from gymnasium import spaces
import mujoco
import mujoco.viewer
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback, StopTrainingOnRewardThreshold
from stable_baselines3.common.evaluation import evaluate_policy
import os
import sys

# ====================== 关键修复：获取XML文件的绝对路径 ======================
# 获取当前代码文件所在目录
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# 拼接XML文件的绝对路径（确保能找到cartpole3d.xml）
XML_PATH = os.path.join(CURRENT_DIR, "cartpole3d.xml")
print(f"MuJoCo XML文件路径: {XML_PATH}")
# 验证文件是否存在
if not os.path.exists(XML_PATH):
    raise FileNotFoundError(f"找不到cartpole3d.xml文件，请确认文件在以下路径：{CURRENT_DIR}")

# 打印MuJoCo版本，方便排查兼容问题
print(f"MuJoCo 版本: {mujoco.__version__}")

# ====================== 1. 自定义3D CartPole环境（适配低版本MuJoCo） ======================
class CartPole3DEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode=None):
        super().__init__()
        # 修复：使用绝对路径加载XML文件
        self.model = mujoco.MjModel.from_xml_path(XML_PATH)
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.viewer = None

        # 动作空间：控制小车X、Y方向的力（连续动作，范围[-10,10]）
        self.action_space = spaces.Box(
            low=np.array([-10.0, -10.0]),
            high=np.array([10.0, 10.0]),
            dtype=np.float32
        )

        # 观测空间：小车X/Y位置、速度；摆杆X/Y角度、角速度
        self.observation_space = spaces.Box(
            low=np.array([-5.0, -5.0, -10.0, -10.0, -np.pi, -np.pi, -10.0, -10.0]),
            high=np.array([5.0, 5.0, 10.0, 10.0, np.pi, np.pi, 10.0, 10.0]),
            dtype=np.float32
        )

        # 最大步数（防止训练无限循环）
        self.max_steps = 10000000
        self.current_step = 0

    def _get_obs(self):
        """获取观测：小车位置/速度 + 摆杆角度/角速度"""
        obs = np.array([
            self.data.qpos[0],  # 小车X位置
            self.data.qpos[1],  # 小车Y位置
            self.data.qvel[0],  # 小车X速度
            self.data.qvel[1],  # 小车Y速度
            self.data.qpos[2],  # 摆杆X角度（绕X轴）
            self.data.qpos[3],  # 摆杆Y角度（绕Y轴）
            self.data.qvel[2],  # 摆杆X角速度
            self.data.qvel[3]   # 摆杆Y角速度
        ], dtype=np.float32)
        return obs

    def _get_reward(self, terminated):
        """奖励函数：鼓励摆杆竖直、小车在中心、速度平稳"""
        # 1. 摆杆角度奖励：角度越小（越竖直），奖励越高
        pole_angle_x = self.data.qpos[2]
        pole_angle_y = self.data.qpos[3]
        angle_reward = np.cos(pole_angle_x) * np.cos(pole_angle_y)  # 范围[-1,1]

        # 2. 小车位置奖励：越靠近中心（0,0），奖励越高
        cart_x = self.data.qpos[0]
        cart_y = self.data.qpos[1]
        pos_reward = np.exp(-0.5 * (cart_x**2 + cart_y**2))  # 范围(0,1]

        # 3. 速度惩罚：速度过快则惩罚
        vel_penalty = np.exp(-0.1 * (self.data.qvel[0]**2 + self.data.qvel[1]**2))  # 范围(0,1]

         # 4. 【新增】异常终止惩罚：如果本步导致终止，给予大额负奖励
        termination_penalty = 0.0
        if terminated:
            # 判断终止原因并分配不同惩罚
            pole_angle_x_abs = abs(pole_angle_x)
            pole_angle_y_abs = abs(pole_angle_y)
            cart_x_abs = abs(cart_x)
            cart_y_abs = abs(cart_y)
            
            if pole_angle_x_abs > np.pi/4 or pole_angle_y_abs > np.pi/4:
                # 摆杆倾倒惩罚（更严重）
                termination_penalty = -10.0
            elif cart_x_abs > 3.0 or cart_y_abs > 3.0:
                # 小车出界惩罚
                termination_penalty = -7.0

        # 总奖励（加权求和）
        total_reward = 10 * angle_reward + 5 * pos_reward + 2 * vel_penalty + termination_penalty
        return total_reward

    def _is_terminated(self):
        """终止条件：摆杆倾斜过度 或 小车超出边界"""
        pole_angle_x = abs(self.data.qpos[2])
        pole_angle_y = abs(self.data.qpos[3])
        cart_x = abs(self.data.qpos[0])
        cart_y = abs(self.data.qpos[1])

        # 摆杆倾斜超过45度 或 小车超出边界（±3米）
        if pole_angle_x > np.pi/4 or pole_angle_y > np.pi/4 or cart_x > 3.0 or cart_y > 3.0:
            return True
        return False

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # 重置物理状态（随机初始角度，增加训练鲁棒性）
        mujoco.mj_resetData(self.model, self.data)
        # 低版本MuJoCo兼容：确保随机数生成器初始化
        if seed is not None:
            np.random.seed(seed)
        self.data.qpos[2] = np.random.uniform(-0.1, 0.1)  # 摆杆X初始角度
        self.data.qpos[3] = np.random.uniform(-0.1, 0.1)  # 摆杆Y初始角度
        self.current_step = 0
        return self._get_obs(), {}

    def step(self, action):
        # 设置动作（控制小车XY方向的力）
        self.data.ctrl[0] = action[0]
        self.data.ctrl[1] = action[1]

        # 执行一步仿真（适配所有MuJoCo版本）
        mujoco.mj_step(self.model, self.data)
        self.current_step += 1

        # 计算奖励、终止、截断条件
        # reward = self._get_reward()
        terminated = self._is_terminated()
        reward = self._get_reward(terminated)
        truncated = self.current_step >= self.max_steps  # 步数超限则截断
        done = terminated or truncated

        # 渲染（如果需要）
        if self.render_mode == "human":
            self._render()

        return self._get_obs(), reward, terminated, truncated, {}

    def _render(self):
        """可视化渲染（适配低版本MuJoCo）"""
        if self.viewer is None:
            # 低版本MuJoCo兼容：launch_passive的参数适配
            self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        # 同步渲染窗口
        self.viewer.sync()

    def close(self):
        """关闭渲染窗口"""
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

# ====================== 2. 注册自定义环境 ======================
gym.register(
    id="CartPole3D-v0",
    entry_point=lambda render_mode=None: CartPole3DEnv(render_mode=render_mode),
    max_episode_steps=1000
)

# ====================== 3. GPU加速 + TensorBoard配置 ======================
# 确认GPU可用
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 创建并行环境（CPU下n_envs设为4，避免卡顿）
n_envs = 4 if device.type == "cpu" else 8
env = make_vec_env("CartPole3D-v0", n_envs=n_envs)

# 定义回调：奖励达标时停止训练
stop_callback = StopTrainingOnRewardThreshold(reward_threshold=1000000, verbose=1)  # 3D任务目标奖励15
eval_callback = EvalCallback(
    gym.make("CartPole3D-v0"),
    callback_on_new_best=stop_callback,
    eval_freq=2000,
    n_eval_episodes=5,
    log_path=os.path.join(CURRENT_DIR, "tensorboard_logs_3d/"),
    best_model_save_path=os.path.join(CURRENT_DIR, "best_model_3d/"),
    verbose=1
)

# ====================== 4. PPO模型定义（适配连续动作） ======================
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=65536,
    batch_size=2048,
    gamma=0.99,  # 折扣因子，3D任务需稍大
    verbose=1,
    device=device,
    tensorboard_log=os.path.join(CURRENT_DIR, "tensorboard_logs_3d/"),
    # 针对连续动作的优化
    policy_kwargs=dict(
        net_arch=[64, 64],  # 更大的网络适配3D任务
        activation_fn=torch.nn.Tanh
    )
)

# ====================== 5. 训练模型 ======================
model.learn(
    total_timesteps=500000,  # 3D任务需要更多训练步数
    callback=eval_callback,
    tb_log_name="cartpole3d_ppo_gpu"
)

# 保存模型（使用绝对路径）
model.save(os.path.join(CURRENT_DIR, "cartpole3d_ppo_mujoco"))

# ====================== 6. 验证训练效果 ======================
# 加载最优模型（可选）
# model = PPO.load(os.path.join(CURRENT_DIR, "best_model_3d/best_model"))

# 创建可视化环境
eval_env = gym.make("CartPole3D-v0", render_mode="human")

# 评估模型
mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
print(f"3D CartPole 平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")

# 可视化测试
episodes = 5
for ep in range(episodes):
    obs, info = eval_env.reset()
    done = False
    total_reward = 0
    while not done:
        action, _states = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = eval_env.step(action)
        total_reward += reward
        done = terminated or truncated
    print(f"Episode {ep+1}: 总奖励 = {total_reward:.2f}")

# 关闭环境
eval_env.close()
env.close()
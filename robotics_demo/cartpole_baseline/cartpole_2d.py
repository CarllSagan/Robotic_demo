import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
import matplotlib.pyplot as plt

# ====================== 1. 创建环境 ======================
# 并行环境（加速训练），指定渲染模式为human（训练后可视化用）
env = make_vec_env("CartPole-v1", n_envs=4)

# ====================== 2. 定义 PPO 模型 ======================
# policy：神经网络策略（MlpPolicy=多层感知机）
# env：训练环境
# learning_rate：学习率（控制参数更新幅度）
# n_steps：每次更新前收集的步数
# batch_size：批次大小
# verbose=1：打印训练日志
model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    n_steps=2048,
    batch_size=64,
    verbose=1
)

# ====================== 3. 训练模型 ======================
# total_timesteps：总训练步数（越多效果越好，但耗时更长）
model.learn(total_timesteps=100000)

# 保存训练好的模型（后续可直接加载，无需重新训练）
model.save("cartpole_ppo_mujoco")

# ====================== 4. 验证训练效果 ======================
# 加载模型（可选，训练后可直接用model）
model = PPO.load("cartpole_ppo_mujoco")

# 创建单环境用于可视化验证
eval_env = gym.make("CartPole-v1", render_mode="human")

# 评估模型（返回平均奖励和标准差）
mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=10)
print(f"平均奖励: {mean_reward:.2f} ± {std_reward:.2f}")

# 可视化测试（运行5个episode，观察摆杆是否平衡）
episodes = 5
for ep in range(episodes):
    obs, info = eval_env.reset()
    done = False
    total_reward = 0
    while not done:
        action, _states = model.predict(obs, deterministic=True)  # 模型预测动作
        obs, reward, terminated, truncated, info = eval_env.step(action)
        total_reward += reward
        eval_env.render()  # 显示可视化窗口
        done = terminated or truncated
    print(f"Episode {ep+1}: 总奖励 = {total_reward}")

# 关闭环境
eval_env.close()
env.close()
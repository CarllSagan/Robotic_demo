import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

# -------------------------- 1. 自定义回调函数：记录Reward --------------------------
class RewardLogger(BaseCallback):
    """
    自定义回调函数，用于记录每一步的奖励和平均奖励
    """
    def __init__(self, check_freq: int, log_dir: str, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq  # 记录频率
        self.log_dir = log_dir        # 日志保存目录
        self.ep_rewards = []          # 存储每个episode的总奖励
        self.ep_lengths = []          # 存储每个episode的长度
        self.total_timesteps = 0      # 累计训练步数

    def _on_step(self) -> bool:
        # 累计步数
        self.total_timesteps += 1
        
        # 检查是否完成一个episode
        if self.locals["dones"][0]:
            ep_reward = self.locals["infos"][0].get("episode", {}).get("r", 0)
            ep_length = self.locals["infos"][0].get("episode", {}).get("l", 0)
            self.ep_rewards.append(ep_reward)
            self.ep_lengths.append(ep_length)
            
            # 每check_freq步打印进度
            if self.verbose > 0 and len(self.ep_rewards) % self.check_freq == 0:
                avg_reward = np.mean(self.ep_rewards[-100:])  # 最近100个episode的平均奖励
                print(f"步数: {self.total_timesteps} | "
                      f"已完成Episode数: {len(self.ep_rewards)} | "
                      f"最近100个Episode平均奖励: {avg_reward:.2f}")
        return True

# -------------------------- 2. 训练PPO模型 --------------------------
def train_cartpole_ppo(total_timesteps=50000):
    # 创建CartPole环境（向量化环境提升训练效率）
    env = make_vec_env("CartPole-v1", n_envs=1)
    
    # 初始化PPO模型
    model = PPO(
        policy="MlpPolicy",       # 多层感知机策略网络
        env=env,                  # 训练环境
        learning_rate=3e-4,       # 学习率
        n_steps=2048,             # 每批次收集的步数
        batch_size=64,            # 批次大小
        n_epochs=10,              # 每批次的迭代次数
        gamma=0.99,               # 折扣因子
        gae_lambda=0.95,          # GAE系数
        clip_range=0.2,           # PPO核心：裁剪系数
        verbose=1                 # 打印训练信息
    )
    
    # 初始化奖励日志回调
    reward_logger = RewardLogger(check_freq=50, log_dir="./cartpole_logs/")
    
    # 开始训练
    print("开始训练PPO模型（50000步）...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=reward_logger,
        progress_bar=True  # 显示进度条
    )
    
    # 保存模型
    model.save("cartpole_ppo_model")
    print("模型已保存为: cartpole_ppo_model")
    
    # 评估训练后的模型
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=100)
    print(f"评估结果（100个Episode）：平均奖励={mean_reward:.2f}，标准差={std_reward:.2f}")
    
    env.close()
    return reward_logger.ep_rewards

# -------------------------- 3. 绘制并保存Reward曲线 --------------------------
def plot_reward_curve(ep_rewards, save_path="cartpole_ppo_reward_curve.png"):
    # 计算滑动平均（窗口大小100），让曲线更平滑
    window_size = 100
    if len(ep_rewards) >= window_size:
        moving_avg = np.convolve(ep_rewards, np.ones(window_size)/window_size, mode="valid")
    else:
        moving_avg = ep_rewards
    
    # 绘图
    plt.figure(figsize=(12, 6))
    # 原始奖励曲线（透明）
    plt.plot(ep_rewards, alpha=0.3, label="原始Reward", color="lightblue")
    # 滑动平均奖励曲线（重点）
    plt.plot(moving_avg, label=f"滑动平均Reward（窗口{window_size}）", color="blue", linewidth=2)
    
    # 图表美化
    plt.title("CartPole PPO 训练 Reward 曲线", fontsize=14)
    plt.xlabel("Episode 数", fontsize=12)
    plt.ylabel("Reward", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.ylim(0, 550)  # CartPole-v1的最大Reward是500
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Reward曲线已保存为: {save_path}")
    plt.show()

# -------------------------- 4. 主程序执行 --------------------------
if __name__ == "__main__":
    # 训练模型并获取奖励数据
    ep_rewards = train_cartpole_ppo(total_timesteps=50000)
    
    # 绘制并保存Reward曲线
    plot_reward_curve(ep_rewards)
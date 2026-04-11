"""
二自由度机械臂滑模控制集成仿真系统
=====================================
包含：动力学建模、滑模控制器、轨迹规划、可视化分析
"""

import numpy as np
from numpy.linalg import inv, det, norm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
from matplotlib.animation import FuncAnimation
from dataclasses import dataclass
from typing import Tuple, List, Callable, Optional
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


@dataclass
class RobotParameters:
    """机械臂物理参数"""
    m1: float = 1.0      # 连杆1质量 (kg)
    m2: float = 0.8      # 连杆2质量 (kg)
    l1: float = 0.5      # 连杆1长度 (m)
    l2: float = 0.4      # 连杆2长度 (m)
    v2: float = 0.2      # 关节2阻尼系数 (N·m·s/rad)
    g: float = 9.81      # 重力加速度 (m/s²)


@dataclass
class SMCParameters:
    """滑模控制参数"""
    Lambda: np.ndarray = None    # 滑模面斜率 (2x2对角阵)
    K: np.ndarray = None         # 切换增益 (2x2对角阵)
    phi: float = 0.05            # 边界层厚度
    mode: str = 'sat'            # 切换函数: 'sat', 'tanh', 'sign'
    
    def __post_init__(self):
        if self.Lambda is None:
            self.Lambda = np.diag([10.0, 10.0])
        if self.K is None:
            self.K = np.diag([50.0, 30.0])


class TwoLinkRobot:
    """
    二自由度机械臂动力学模型
    动力学方程: M(q)*ddq + C(q,dq)*dq = tau
    """
    
    def __init__(self, params: RobotParameters):
        self.params = params
        
    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """计算质量矩阵 M(q)"""
        p = self.params
        M = np.array([
            [p.m1 * p.l1**2 + p.m2 * p.l2**2, p.m2 * p.l2**2],
            [p.m2 * p.l2**2, p.m2 * p.l2**2]
        ])
        return M
    
    def coriolis_matrix(self, q: np.ndarray, dq: np.ndarray) -> np.ndarray:
        """
        计算科氏力和离心力矩阵 C(q,dq)
        满足: M_dot - 2C 是斜对称矩阵
        """
        p = self.params
        # 根据给定的动力学方程形式
        C = np.array([
            [p.m1 * p.l2 * dq[1], 0],
            [0, p.v2]
        ])
        return C
    
    def forward_kinematics(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        正运动学: 计算末端位置
        返回: (joint1_pos, joint2_pos) 相对于基坐标系
        """
        p = self.params
        theta1, theta2 = q[0], q[1]
        
        # 关节1位置
        x1 = p.l1 * np.cos(theta1)
        y1 = p.l1 * np.sin(theta1)
        joint1 = np.array([x1, y1])
        
        # 关节2（末端）位置
        x2 = x1 + p.l2 * np.cos(theta1 + theta2)
        y2 = y1 + p.l2 * np.sin(theta1 + theta2)
        joint2 = np.array([x2, y2])
        
        return joint1, joint2
    
    def jacobian(self, q: np.ndarray) -> np.ndarray:
        """计算雅可比矩阵"""
        p = self.params
        theta1, theta2 = q[0], q[1]
        
        J = np.array([
            [-p.l1*np.sin(theta1) - p.l2*np.sin(theta1+theta2), 
             -p.l2*np.sin(theta1+theta2)],
            [p.l1*np.cos(theta1) + p.l2*np.cos(theta1+theta2), 
             p.l2*np.cos(theta1+theta2)]
        ])
        return J
    
    def dynamics(self, q: np.ndarray, dq: np.ndarray, tau: np.ndarray, 
                 tau_ext: Optional[np.ndarray] = None) -> np.ndarray:
        """
        计算加速度: ddq = M^{-1} * (tau - C*dq + tau_ext)
        """
        M = self.mass_matrix(q)
        C = self.coriolis_matrix(q, dq)
        
        if tau_ext is None:
            tau_ext = np.zeros(2)
        
        # 计算加速度
        ddq = inv(M) @ (tau - C @ dq + tau_ext)
        return ddq


class SlidingModeController:
    """
    滑模控制器实现
    支持多种切换函数和趋近律
    """
    
    def __init__(self, robot: TwoLinkRobot, smc_params: SMCParameters):
        self.robot = robot
        self.params = smc_params
        
        # 存储历史数据用于分析
        self.history = {
            't': [], 'q': [], 'dq': [], 'tau': [], 's': [],
            'tau_eq': [], 'tau_sw': [], 'e': [], 'de': [],
            'sw_func': []  # 添加 sw_func 到历史记录
        }
    
    def compute_sliding_surface(self, e: np.ndarray, de: np.ndarray) -> np.ndarray:
        """计算滑模变量: s = de + Lambda * e"""
        s = de + self.params.Lambda @ e
        return s
    
    def switching_function(self, s: np.ndarray) -> np.ndarray:
        """
        切换函数实现
        """
        mode = self.params.mode
        phi = self.params.phi
        
        if mode == 'sign':
            # 理想符号函数（有抖振）
            return np.sign(s)
        
        elif mode == 'sat':
            # 饱和函数（连续）
            return np.clip(s / phi, -1, 1)
        
        elif mode == 'tanh':
            # 双曲正切（光滑）
            return np.tanh(s / phi)
        
        elif mode == 'sigmoid':
            # Sigmoid函数
            return s / (np.abs(s) + phi)
        
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def compute_control(self, q: np.ndarray, dq: np.ndarray,
                       q_d: np.ndarray, dq_d: np.ndarray, ddq_d: np.ndarray,
                       t: float = 0) -> Tuple[np.ndarray, dict]:
        """
        计算控制扭矩
        
        返回: (tau, info_dict)
        """
        # ===== 步骤1: 计算误差 =====
        e = q - q_d           # 位置误差
        de = dq - dq_d        # 速度误差
        
        # ===== 步骤2: 计算滑模变量 =====
        s = self.compute_sliding_surface(e, de)
        
        # ===== 步骤3: 计算修正参考轨迹 =====
        dq_r = dq_d - self.params.Lambda @ e      # 修正速度
        ddq_r = ddq_d - self.params.Lambda @ de   # 修正加速度
        
        # ===== 步骤4: 计算等效控制 =====
        M = self.robot.mass_matrix(q)
        C = self.robot.coriolis_matrix(q, dq)
        
        tau_eq = M @ ddq_r + C @ dq_r
        
        # ===== 步骤5: 计算切换控制 =====
        sw_func = self.switching_function(s)
        tau_sw = -self.params.K @ sw_func
        
        # ===== 步骤6: 总控制律 =====
        tau = tau_eq + tau_sw
        
        # 记录信息
        info = {
            'e': e, 'de': de, 's': s,
            'tau_eq': tau_eq, 'tau_sw': tau_sw,
            'dq_r': dq_r, 'ddq_r': ddq_r,
            'sw_func': sw_func
        }
        
        return tau, info
    
    def record(self, t: float, q: np.ndarray, dq: np.ndarray, 
               tau: np.ndarray, info: dict):
        """记录历史数据"""
        self.history['t'].append(t)
        self.history['q'].append(q.copy())
        self.history['dq'].append(dq.copy())
        self.history['tau'].append(tau.copy())
        self.history['s'].append(info['s'].copy())
        self.history['tau_eq'].append(info['tau_eq'].copy())
        self.history['tau_sw'].append(info['tau_sw'].copy())
        self.history['e'].append(info['e'].copy())
        self.history['de'].append(info['de'].copy())
        self.history['sw_func'].append(info['sw_func'].copy())  # 保存 sw_func
    
    def get_history(self) -> dict:
        """获取历史数据为numpy数组"""
        return {k: np.array(v) for k, v in self.history.items()}


class TrajectoryPlanner:
    """轨迹规划器"""
    
    @staticmethod
    def circular(t: float, radius: float = 0.3, freq: float = 0.5) -> Tuple[np.ndarray, ...]:
        """
        圆形轨迹（工作空间）
        通过逆运动学映射到关节空间
        """
        # 工作空间圆形轨迹
        x = radius * np.cos(2 * np.pi * freq * t)
        y = radius * np.sin(2 * np.pi * freq * t) + 0.5
        
        # 简化为关节空间正弦轨迹（假设已解逆运动学）
        q_d = np.array([0.5 * np.sin(2*np.pi*0.3*t), 
                       0.3 * np.cos(2*np.pi*0.3*t)])
        dq_d = np.array([0.5 * 2*np.pi*0.3 * np.cos(2*np.pi*0.3*t),
                        -0.3 * 2*np.pi*0.3 * np.sin(2*np.pi*0.3*t)])
        ddq_d = np.array([-0.5 * (2*np.pi*0.3)**2 * np.sin(2*np.pi*0.3*t),
                         -0.3 * (2*np.pi*0.3)**2 * np.cos(2*np.pi*0.3*t)])
        
        return q_d, dq_d, ddq_d
    
    @staticmethod
    def polynomial(t: float, t_f: float = 5.0, 
                   q0: np.ndarray = None,
                   qf: np.ndarray = None) -> Tuple[np.ndarray, ...]:
        """
        三次多项式轨迹（点到点运动）
        """
        if q0 is None:
            q0 = np.array([0.0, 0.0])
        if qf is None:
            qf = np.array([np.pi/2, np.pi/3])
            
        if t > t_f:
            t = t_f
        
        # 归一化时间
        tau = t / t_f
        
        # 三次多项式系数（满足边界条件: 初末速度为0）
        a0 = q0
        a1 = np.zeros(2)
        a2 = 3 * (qf - q0)
        a3 = -2 * (qf - q0)
        
        # 位置
        q_d = a0 + a1*tau + a2*tau**2 + a3*tau**3
        
        # 速度（对时间求导）
        dq_d = (a1 + 2*a2*tau + 3*a3*tau**2) / t_f
        
        # 加速度
        ddq_d = (2*a2 + 6*a3*tau) / t_f**2
        
        return q_d, dq_d, ddq_d
    
    @staticmethod
    def lissajous(t: float, A1: float = 0.5, A2: float = 0.3,
                  w1: float = 1.0, w2: float = 2.0) -> Tuple[np.ndarray, ...]:
        """Lissajous曲线（复杂轨迹测试）"""
        q_d = np.array([A1 * np.sin(w1 * t), 
                       A2 * np.sin(w2 * t)])
        dq_d = np.array([A1 * w1 * np.cos(w1 * t),
                        A2 * w2 * np.cos(w2 * t)])
        ddq_d = np.array([-A1 * w1**2 * np.sin(w1 * t),
                         -A2 * w2**2 * np.sin(w2 * t)])
        
        return q_d, dq_d, ddq_d


class Simulator:
    """集成仿真器"""
    
    def __init__(self, robot: TwoLinkRobot, controller: SlidingModeController,
                 dt: float = 0.001):
        self.robot = robot
        self.controller = controller
        self.dt = dt
        
    def run(self, trajectory_func: Callable, t_span: Tuple[float, float],
            q0: np.ndarray = None, 
            dq0: np.ndarray = None,
            disturbance: bool = True) -> dict:
        """
        运行仿真
        
        参数:
            trajectory_func: 轨迹规划函数
            t_span: (t_start, t_end)
            q0, dq0: 初始状态
            disturbance: 是否添加外部干扰
        """
        # 修复：确保初始状态为浮点数组
        if q0 is None:
            q0 = np.array([0.1, 0.1], dtype=np.float64)
        else:
            q0 = np.array(q0, dtype=np.float64)
            
        if dq0 is None:
            dq0 = np.array([0.0, 0.0], dtype=np.float64)
        else:
            dq0 = np.array(dq0, dtype=np.float64)
        
        t_start, t_end = t_span
        t = float(t_start)
        
        # 初始状态
        q = q0.copy()
        dq = dq0.copy()
        
        # 存储轨迹
        times = [t]
        states = [np.concatenate([q, dq])]
        controls = []
        desired = []
        
        print(f"开始仿真: t={t_start} 到 t={t_end}, dt={self.dt}")
        
        step = 0
        while t < t_end:
            # 获取期望轨迹
            q_d, dq_d, ddq_d = trajectory_func(t)
            desired.append(np.concatenate([q_d, dq_d, ddq_d]))
            
            # 计算控制
            tau, info = self.controller.compute_control(q, dq, q_d, dq_d, ddq_d, t)
            
            # 添加外部干扰（测试鲁棒性）
            if disturbance:
                # 周期性干扰 + 随机噪声
                tau_d = np.array([
                    0.5 * np.sin(2 * t) + 0.1 * np.sin(10 * t),
                    0.3 * np.cos(3 * t) + 0.05 * np.random.randn()
                ])
            else:
                tau_d = np.zeros(2)
            
            # 记录控制信息
            self.controller.record(t, q, dq, tau, info)
            controls.append(np.concatenate([tau, tau_d]))
            
            # 数值积分（Runge-Kutta 4阶）
            k1 = self._dynamics(q, dq, tau, tau_d)
            k2 = self._dynamics(q + 0.5*self.dt*k1[0:2], 
                               dq + 0.5*self.dt*k1[2:4], tau, tau_d)
            k3 = self._dynamics(q + 0.5*self.dt*k2[0:2], 
                               dq + 0.5*self.dt*k2[2:4], tau, tau_d)
            k4 = self._dynamics(q + self.dt*k3[0:2], 
                               dq + self.dt*k3[2:4], tau, tau_d)
            
            # 更新状态（确保浮点运算）
            q = q + self.dt * (k1[0:2] + 2*k2[0:2] + 2*k3[0:2] + k4[0:2]) / 6.0
            dq = dq + self.dt * (k1[2:4] + 2*k2[2:4] + 2*k3[2:4] + k4[2:4]) / 6.0
            
            # 更新时间和存储
            t += self.dt
            step += 1
            
            if step % 1000 == 0:
                print(f"  进度: t={t:.2f}s, ||e||={norm(info['e']):.4f}")
            
            times.append(t)
            states.append(np.concatenate([q, dq]))
        
        print(f"仿真完成: 共{step}步")
        
        return {
            't': np.array(times),
            'state': np.array(states),
            'control': np.array(controls),
            'desired': np.array(desired)
        }
    
    def _dynamics(self, q: np.ndarray, dq: np.ndarray, 
                  tau: np.ndarray, tau_d: np.ndarray) -> np.ndarray:
        """计算状态导数 [dq; ddq]"""
        # 确保输入为浮点数
        q = np.array(q, dtype=np.float64)
        dq = np.array(dq, dtype=np.float64)
        ddq = self.robot.dynamics(q, dq, tau, tau_d)
        return np.concatenate([dq, ddq])


class Visualizer:
    """可视化分析工具"""
    
    def __init__(self, robot: TwoLinkRobot):
        self.robot = robot
    
    def plot_comprehensive(self, sim_data: dict, ctrl_data: dict, 
                          save_path: str = None):
        """综合性能分析图"""
        
        t = sim_data['t'][:-1]  # 控制数据少一个点
        state = sim_data['state'][:-1]
        control = sim_data['control']
        desired = sim_data['desired']
        
        q = state[:, 0:2]
        dq = state[:, 2:4]
        q_d = desired[:, 0:2]
        dq_d = desired[:, 2:4]
        ddq_d = desired[:, 4:6]
        
        tau = control[:, 0:2]
        tau_d = control[:, 2:4]
        
        e = q - q_d
        de = dq - dq_d
        
        # 滑模变量
        Lambda_mat = np.diag([10, 10])
        s_all = de + (Lambda_mat @ e.T).T
        
        fig = plt.figure(figsize=(20, 16))
        
        # 1. 关节位置跟踪
        ax1 = plt.subplot(4, 4, 1)
        ax1.plot(t, q[:, 0], 'b-', linewidth=2, label=r'$\theta_1$ actual')
        ax1.plot(t, q_d[:, 0], 'b--', linewidth=1.5, label=r'$\theta_{d1}$')
        ax1.plot(t, q[:, 1], 'r-', linewidth=2, label=r'$\theta_2$ actual')
        ax1.plot(t, q_d[:, 1], 'r--', linewidth=1.5, label=r'$\theta_{d2}$')
        ax1.set_xlabel('Time [s]', fontsize=10)
        ax1.set_ylabel('Angle [rad]', fontsize=10)
        ax1.legend(loc='upper right')
        ax1.set_title('Joint Position Tracking', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # 2. 跟踪误差
        ax2 = plt.subplot(4, 4, 2)
        ax2.semilogy(t, np.abs(e[:, 0]), 'b-', linewidth=2, label=r'$|e_1|$')
        ax2.semilogy(t, np.abs(e[:, 1]), 'r-', linewidth=2, label=r'$|e_2|$')
        ax2.axhline(y=0.01, color='g', linestyle='--', alpha=0.7, label='1% tolerance')
        ax2.set_xlabel('Time [s]', fontsize=10)
        ax2.set_ylabel('|Error| [rad] (log)', fontsize=10)
        ax2.legend(loc='upper right')
        ax2.set_title('Tracking Error (Log Scale)', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, which='both')
        
        # 3. 滑模变量
        ax3 = plt.subplot(4, 4, 3)
        ax3.plot(t, s_all[:, 0], 'b-', linewidth=1.5, label=r'$s_1$', alpha=0.8)
        ax3.plot(t, s_all[:, 1], 'r-', linewidth=1.5, label=r'$s_2$', alpha=0.8)
        ax3.axhline(y=0.05, color='g', linestyle='--', alpha=0.5, label='Boundary layer')
        ax3.axhline(y=-0.05, color='g', linestyle='--', alpha=0.5)
        ax3.fill_between(t, -0.05, 0.05, alpha=0.1, color='green')
        ax3.set_xlabel('Time [s]', fontsize=10)
        ax3.set_ylabel('Sliding Variable', fontsize=10)
        ax3.legend(loc='upper right')
        ax3.set_title('Sliding Variables', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. 相平面图 (e1 vs de1)
        ax4 = plt.subplot(4, 4, 4)
        ax4.plot(e[:, 0], de[:, 0], 'b-', linewidth=1, alpha=0.7)
        ax4.scatter(e[0, 0], de[0, 0], color='green', s=100, marker='o', 
                   label='Start', zorder=5)
        ax4.scatter(e[-1, 0], de[-1, 0], color='red', s=100, marker='*', 
                   label='End', zorder=5)
        # 绘制滑模面 s=0
        e_range = np.linspace(min(e[:, 0]), max(e[:, 0]), 100)
        ax4.plot(e_range, -10*e_range, 'g--', linewidth=2, label='Sliding surface')
        ax4.set_xlabel(r'$e_1$ [rad]', fontsize=10)
        ax4.set_ylabel(r'$\dot{e}_1$ [rad/s]', fontsize=10)
        ax4.legend(loc='upper right')
        ax4.set_title('Phase Portrait (Joint 1)', fontsize=12, fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # 5. 控制扭矩分解
        ax5 = plt.subplot(4, 4, 5)
        tau_eq = ctrl_data['tau_eq']
        tau_sw = ctrl_data['tau_sw']
        ax5.plot(t, tau[:, 0], 'k-', linewidth=2, label=r'$\tau_1$ total')
        ax5.plot(t, tau_eq[:, 0], 'b--', linewidth=1.5, label=r'$\tau_{eq1}$', alpha=0.7)
        ax5.plot(t, tau_sw[:, 0], 'r:', linewidth=1.5, label=r'$\tau_{sw1}$', alpha=0.7)
        ax5.set_xlabel('Time [s]', fontsize=10)
        ax5.set_ylabel('Torque [Nm]', fontsize=10)
        ax5.legend(loc='upper right')
        ax5.set_title('Control Torque Decomposition (Joint 1)', fontsize=12, fontweight='bold')
        ax5.grid(True, alpha=0.3)
        
        # 6. 控制扭矩 (Joint 2)
        ax6 = plt.subplot(4, 4, 6)
        ax6.plot(t, tau[:, 1], 'k-', linewidth=2, label=r'$\tau_2$ total')
        ax6.plot(t, tau_eq[:, 1], 'b--', linewidth=1.5, label=r'$\tau_{eq2}$', alpha=0.7)
        ax6.plot(t, tau_sw[:, 1], 'r:', linewidth=1.5, label=r'$\tau_{sw2}$', alpha=0.7)
        ax6.set_xlabel('Time [s]', fontsize=10)
        ax6.set_ylabel('Torque [Nm]', fontsize=10)
        ax6.legend(loc='upper right')
        ax6.set_title('Control Torque Decomposition (Joint 2)', fontsize=12, fontweight='bold')
        ax6.grid(True, alpha=0.3)
        
        # 7. 外部干扰
        ax7 = plt.subplot(4, 4, 7)
        ax7.plot(t, tau_d[:, 0], 'b-', linewidth=1.5, label=r'$\tau_{d1}$', alpha=0.7)
        ax7.plot(t, tau_d[:, 1], 'r-', linewidth=1.5, label=r'$\tau_{d2}$', alpha=0.7)
        ax7.set_xlabel('Time [s]', fontsize=10)
        ax7.set_ylabel('Disturbance [Nm]', fontsize=10)
        ax7.legend(loc='upper right')
        ax7.set_title('External Disturbance', fontsize=12, fontweight='bold')
        ax7.grid(True, alpha=0.3)
        
        # 8. 切换函数输出
        ax8 = plt.subplot(4, 4, 8)
        sw_func = ctrl_data['sw_func']  # 现在可以正常访问了
        ax8.plot(t, sw_func[:, 0], 'b-', linewidth=1.5, label=r'$sat(s_1/\phi)$', alpha=0.8)
        ax8.plot(t, sw_func[:, 1], 'r-', linewidth=1.5, label=r'$sat(s_2/\phi)$', alpha=0.8)
        ax8.axhline(y=1, color='g', linestyle='--', alpha=0.3)
        ax8.axhline(y=-1, color='g', linestyle='--', alpha=0.3)
        ax8.set_xlabel('Time [s]', fontsize=10)
        ax8.set_ylabel('Switching Function', fontsize=10)
        ax8.legend(loc='upper right')
        ax8.set_title('Switching Function Output', fontsize=12, fontweight='bold')
        ax8.grid(True, alpha=0.3)
        
        # 9. 机械臂动画帧 (t=0)
        ax9 = plt.subplot(4, 4, 9)
        self._draw_robot(ax9, q[0], q_d[0], 'Initial Configuration')
        
        # 10. 机械臂动画帧 (t=t_end/2)
        ax10 = plt.subplot(4, 4, 10)
        mid_idx = len(t) // 2
        self._draw_robot(ax10, q[mid_idx], q_d[mid_idx], 'Middle Configuration')
        
        # 11. 机械臂动画帧 (t=t_end)
        ax11 = plt.subplot(4, 4, 11)
        self._draw_robot(ax11, q[-1], q_d[-1], 'Final Configuration')
        
        # 12. 末端轨迹跟踪
        ax12 = plt.subplot(4, 4, 12)
        # 计算末端位置
        end_effector = np.array([self.robot.forward_kinematics(qi)[1] for qi in q])
        end_effector_d = np.array([self.robot.forward_kinematics(qi)[1] for qi in q_d])
        ax12.plot(end_effector[:, 0], end_effector[:, 1], 'b-', linewidth=2, 
                 label='Actual', alpha=0.8)
        ax12.plot(end_effector_d[:, 0], end_effector_d[:, 1], 'r--', linewidth=2, 
                 label='Desired', alpha=0.8)
        ax12.scatter(end_effector[0, 0], end_effector[0, 1], color='green', 
                    s=100, marker='o', label='Start', zorder=5)
        ax12.scatter(end_effector[-1, 0], end_effector[-1, 1], color='red', 
                    s=100, marker='*', label='End', zorder=5)
        ax12.set_xlabel('X [m]', fontsize=10)
        ax12.set_ylabel('Y [m]', fontsize=10)
        ax12.legend(loc='upper right')
        ax12.set_title('End-Effector Trajectory', fontsize=12, fontweight='bold')
        ax12.axis('equal')
        ax12.grid(True, alpha=0.3)
        
        # 13. 速度跟踪
        ax13 = plt.subplot(4, 4, 13)
        ax13.plot(t, dq[:, 0], 'b-', linewidth=2, label=r'$\dot{\theta}_1$ actual')
        ax13.plot(t, dq_d[:, 0], 'b--', linewidth=1.5, label=r'$\dot{\theta}_{d1}$')
        ax13.plot(t, dq[:, 1], 'r-', linewidth=2, label=r'$\dot{\theta}_2$ actual')
        ax13.plot(t, dq_d[:, 1], 'r--', linewidth=1.5, label=r'$\dot{\theta}_{d2}$')
        ax13.set_xlabel('Time [s]', fontsize=10)
        ax13.set_ylabel('Velocity [rad/s]', fontsize=10)
        ax13.legend(loc='upper right')
        ax13.set_title('Joint Velocity Tracking', fontsize=12, fontweight='bold')
        ax13.grid(True, alpha=0.3)
        
        # 14. 加速度
        ax14 = plt.subplot(4, 4, 14)
        ddq = np.gradient(dq, t, axis=0)
        ax14.plot(t, ddq[:, 0], 'b-', linewidth=1.5, label=r'$\ddot{\theta}_1$', alpha=0.8)
        ax14.plot(t, ddq[:, 1], 'r-', linewidth=1.5, label=r'$\ddot{\theta}_2$', alpha=0.8)
        ax14.plot(t, ddq_d[:, 0], 'b--', linewidth=1.5, label=r'$\ddot{\theta}_{d1}$', alpha=0.5)
        ax14.plot(t, ddq_d[:, 1], 'r--', linewidth=1.5, label=r'$\ddot{\theta}_{d2}$', alpha=0.5)
        ax14.set_xlabel('Time [s]', fontsize=10)
        ax14.set_ylabel('Acceleration [rad/s²]', fontsize=10)
        ax14.legend(loc='upper right')
        ax14.set_title('Joint Acceleration', fontsize=12, fontweight='bold')
        ax14.grid(True, alpha=0.3)
        
        # 15. 控制能量
        ax15 = plt.subplot(4, 4, 15)
        energy = np.cumsum(np.sum(tau**2, axis=1)) * (t[1] - t[0])
        ax15.plot(t, energy, 'k-', linewidth=2)
        ax15.set_xlabel('Time [s]', fontsize=10)
        ax15.set_ylabel('Control Energy [N²m²s]', fontsize=10)
        ax15.set_title('Cumulative Control Energy', fontsize=12, fontweight='bold')
        ax15.grid(True, alpha=0.3)
        
        # 16. 性能指标总结
        ax16 = plt.subplot(4, 4, 16)
        ax16.axis('off')
        
        # 计算性能指标
        max_e = np.max(np.abs(e), axis=0)
        rmse_e = np.sqrt(np.mean(e**2, axis=0))
        max_tau = np.max(np.abs(tau), axis=0)
        
        summary_text = f"""
        PERFORMANCE METRICS
        ===================
        
        Tracking Error:
          Max |e₁|: {max_e[0]:.4f} rad
          Max |e₂|: {max_e[1]:.4f} rad
          RMSE e₁:  {rmse_e[0]:.4f} rad
          RMSE e₂:  {rmse_e[1]:.4f} rad
        
        Control Effort:
          Max |τ₁|: {max_tau[0]:.2f} Nm
          Max |τ₂|: {max_tau[1]:.2f} Nm
          Total Energy: {energy[-1]:.2f} N²m²s
        
        Sliding Mode:
          Max |s₁|: {np.max(np.abs(s_all[:, 0])):.4f}
          Max |s₂|: {np.max(np.abs(s_all[:, 1])):.4f}
        
        Parameters:
          Λ = diag({10}, {10})
          K = diag({50}, {30})
          φ = {0.05}
        """
        
        ax16.text(0.1, 0.5, summary_text, transform=ax16.transAxes,
                 fontsize=10, verticalalignment='center',
                 fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
        
        return fig
    
    def _draw_robot(self, ax, q, q_d, title):
        """绘制机械臂构型"""
        # 实际机械臂
        joint1, joint2 = self.robot.forward_kinematics(q)
        
        # 期望机械臂（虚线）
        joint1_d, joint2_d = self.robot.forward_kinematics(q_d)
        
        # 绘制实际机械臂
        ax.plot([0, joint1[0]], [0, joint1[1]], 'b-', linewidth=4, alpha=0.8)
        ax.plot([joint1[0], joint2[0]], [joint1[1], joint2[1]], 'b-', linewidth=4, alpha=0.8)
        
        # 绘制期望机械臂（虚线）
        ax.plot([0, joint1_d[0]], [0, joint1_d[1]], 'r--', linewidth=2, alpha=0.5)
        ax.plot([joint1_d[0], joint2_d[0]], [joint1_d[1], joint2_d[1]], 'r--', linewidth=2, alpha=0.5)
        
        # 标记关节
        ax.scatter([0, joint1[0]], [0, joint1[1]], color='blue', s=100, zorder=5)
        ax.scatter([joint2[0]], [joint2[1]], color='red', s=150, marker='*', zorder=5)
        ax.scatter([joint2_d[0]], [joint2_d[1]], color='green', s=100, marker='o', zorder=5)
        
        # 设置坐标轴
        l1, l2 = self.robot.params.l1, self.robot.params.l2
        ax.set_xlim(-(l1+l2)*1.2, (l1+l2)*1.2)
        ax.set_ylim(-(l1+l2)*0.5, (l1+l2)*1.2)
        ax.set_aspect('equal')
        ax.set_xlabel('X [m]', fontsize=9)
        ax.set_ylabel('Y [m]', fontsize=9)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(['Actual', 'Desired'], loc='upper right', fontsize=8)


def parameter_sweep_analysis():
    """参数扫描分析：研究Lambda和K对性能的影响"""
    
    print("=" * 60)
    print("参数扫描分析")
    print("=" * 60)
    
    # 基础参数
    robot_params = RobotParameters()
    robot = TwoLinkRobot(robot_params)
    
    # 测试不同Lambda值
    lambda_values = [5, 10, 20, 50]
    results = []
    
    for lam in lambda_values:
        print(f"\n测试 Lambda = {lam}")
        
        smc_params = SMCParameters(
            Lambda=np.diag([lam, lam]),
            K=np.diag([50, 30]),
            phi=0.05,
            mode='sat'
        )
        
        controller = SlidingModeController(robot, smc_params)
        simulator = Simulator(robot, controller, dt=0.001)
        
        # 运行仿真
        sim_data = simulator.run(
            trajectory_func=lambda t: TrajectoryPlanner.circular(t, radius=0.3, freq=0.5),
            t_span=(0, 3),
            disturbance=True
        )
        
        # 计算性能指标
        ctrl_data = controller.get_history()
        e = ctrl_data['e']
        tau = ctrl_data['tau']
        
        max_error = np.max(np.abs(e))
        rmse_error = np.sqrt(np.mean(e**2))
        max_torque = np.max(np.abs(tau))
        
        results.append({
            'lambda': lam,
            'max_error': max_error,
            'rmse_error': rmse_error,
            'max_torque': max_torque
        })
        
        print(f"  Max Error: {max_error:.4f}, RMSE: {rmse_error:.4f}, Max Torque: {max_torque:.2f}")
    
    # 绘制参数影响
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    lambdas = [r['lambda'] for r in results]
    max_errors = [r['max_error'] for r in results]
    rmse_errors = [r['rmse_error'] for r in results]
    max_torques = [r['max_torque'] for r in results]
    
    axes[0].semilogy(lambdas, max_errors, 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Lambda', fontsize=12)
    axes[0].set_ylabel('Max Tracking Error [rad]', fontsize=12)
    axes[0].set_title('Effect of Lambda on Max Error', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(lambdas, rmse_errors, 'rs-', linewidth=2, markersize=8)
    axes[1].set_xlabel('Lambda', fontsize=12)
    axes[1].set_ylabel('RMSE [rad]', fontsize=12)
    axes[1].set_title('Effect of Lambda on RMSE', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(lambdas, max_torques, 'g^-', linewidth=2, markersize=8)
    axes[2].set_xlabel('Lambda', fontsize=12)
    axes[2].set_ylabel('Max Control Torque [Nm]', fontsize=12)
    axes[2].set_title('Effect of Lambda on Control Effort', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('parameter_sweep.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n参数扫描完成，图表已保存")


def compare_switching_functions():
    """比较不同切换函数的效果"""
    
    print("=" * 60)
    print("切换函数对比分析")
    print("=" * 60)
    
    robot_params = RobotParameters()
    robot = TwoLinkRobot(robot_params)
    
    modes = ['sign', 'sat', 'tanh']
    colors = ['red', 'blue', 'green']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for idx, (mode, color) in enumerate(zip(modes, colors)):
        print(f"\n测试模式: {mode}")
        
        smc_params = SMCParameters(
            Lambda=np.diag([10, 10]),
            K=np.diag([50, 30]),
            phi=0.05,
            mode=mode
        )
        
        controller = SlidingModeController(robot, smc_params)
        simulator = Simulator(robot, controller, dt=0.001)
        
        sim_data = simulator.run(
            trajectory_func=lambda t: TrajectoryPlanner.lissajous(t),
            t_span=(0, 2),
            disturbance=True
        )
        
        ctrl_data = controller.get_history()
        t = ctrl_data['t']
        e = ctrl_data['e']
        tau = ctrl_data['tau']
        s = ctrl_data['s']
        
        # 绘制误差
        axes[0, idx].semilogy(t, np.abs(e[:, 0]), color=color, linewidth=1.5, label='Joint 1')
        axes[0, idx].semilogy(t, np.abs(e[:, 1]), color=color, linewidth=1.5, 
                             linestyle='--', alpha=0.7, label='Joint 2')
        axes[0, idx].set_title(f'Mode: {mode}', fontsize=12, fontweight='bold')
        axes[0, idx].set_xlabel('Time [s]')
        axes[0, idx].set_ylabel('|Error| [rad]')
        axes[0, idx].legend()
        axes[0, idx].grid(True, alpha=0.3)
        
        # 绘制控制扭矩
        axes[1, idx].plot(t, tau[:, 0], color=color, linewidth=1.5, label='Joint 1')
        axes[1, idx].plot(t, tau[:, 1], color=color, linewidth=1.5, 
                         linestyle='--', alpha=0.7, label='Joint 2')
        axes[1, idx].set_title(f'Control Torque ({mode})', fontsize=12, fontweight='bold')
        axes[1, idx].set_xlabel('Time [s]')
        axes[1, idx].set_ylabel('Torque [Nm]')
        axes[1, idx].legend()
        axes[1, idx].grid(True, alpha=0.3)
        
        # 计算抖振指标（扭矩变化率的标准差）
        dtau = np.diff(tau, axis=0)
        chattering_index = np.std(dtau)
        print(f"  抖振指标 (扭矩变化率std): {chattering_index:.4f}")
    
    plt.tight_layout()
    plt.savefig('switching_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n切换函数对比完成")


# ==================== 主程序 ====================

def main():
    """主仿真程序"""
    
    print("=" * 70)
    print("   二自由度机械臂滑模控制集成仿真系统")
    print("=" * 70)
    
    # 1. 创建系统组件
    print("\n[1] 初始化系统...")
    robot_params = RobotParameters(
        m1=1.0, m2=0.8, 
        l1=0.5, l2=0.4, 
        v2=0.2
    )
    robot = TwoLinkRobot(robot_params)
    
    smc_params = SMCParameters(
        Lambda=np.diag([10.0, 10.0]),
        K=np.diag([50.0, 30.0]),
        phi=0.05,
        mode='sat'  # 使用饱和函数避免抖振
    )
    controller = SlidingModeController(robot, smc_params)
    simulator = Simulator(robot, controller, dt=0.001)
    visualizer = Visualizer(robot)
    
    print(f"   机器人参数: m1={robot_params.m1}, m2={robot_params.m2}, "
          f"l1={robot_params.l1}, l2={robot_params.l2}")
    print(f"   控制参数: Lambda=diag({10}, {10}), K=diag({50}, {30}), phi={0.05}")
    
    # 2. 运行仿真
    print("\n[2] 运行轨迹跟踪仿真...")
    
    # 选择轨迹类型
    trajectory_type = 'circular'  # 可选: 'circular', 'polynomial', 'lissajous'
    
    if trajectory_type == 'circular':
        traj_func = lambda t: TrajectoryPlanner.circular(t, radius=0.3, freq=0.5)
        t_end = 5.0
    elif trajectory_type == 'polynomial':
        traj_func = TrajectoryPlanner.polynomial
        t_end = 5.0
    else:
        traj_func = TrajectoryPlanner.lissajous
        t_end = 5.0
    
    sim_data = simulator.run(
        trajectory_func=traj_func,
        t_span=(0, t_end),
        q0=np.array([0.2, 0.3], dtype=np.float64),
        dq0=np.array([0.0, 0.0], dtype=np.float64),
        disturbance=True
    )
    
    # 3. 可视化分析
    print("\n[3] 生成综合分析图表...")
    ctrl_data = controller.get_history()
    visualizer.plot_comprehensive(sim_data, ctrl_data, 
                                  save_path='smc_simulation_results.png')
    
    # 4. 参数扫描（可选）
    # print("\n[4] 参数敏感性分析...")
    # parameter_sweep_analysis()
    
    # 5. 切换函数对比（可选）
    # print("\n[5] 切换函数对比...")
    # compare_switching_functions()
    
    print("\n" + "=" * 70)
    print("仿真完成！所有结果已保存。")
    print("=" * 70)


if __name__ == "__main__":
    main()
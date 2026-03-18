
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

class Robot3DNavigator:
    """
    3D坐标转换程序
    - 当前位置 (x, y, z)
    - 当前朝向 (用旋转矩阵或欧拉角表示)
    - 局部移动指令：前进(forward)、左移(left)
    """
    
    def __init__(self):
        # 初始位置：原点
        self.position = np.array([0.0, 0.0, 0.0])
        # 初始朝向：面向X轴正方向 (旋转矩阵的X轴指向世界坐标X)
        self.rotation = np.eye(3)
        
        # 记录历史轨迹
        self.history = [self.position.copy()]
        
    def get_orientation_angles(self):
        """从旋转矩阵提取欧拉角 (ZYX顺序)"""
        # 提取Yaw (绕Z轴旋转)
        yaw = np.arctan2(self.rotation[1, 0], self.rotation[0, 0])
        return yaw
    
    def local_to_world(self, local_move):
        """
        将局部坐标系的移动指令转换为世界坐标系
        local_move: [forward, left, up] 在机体坐标系下的位移
        """
        # 机体坐标系的X轴是前进方向，Y轴是左移方向
        # 世界坐标系下的位移 = 旋转矩阵 @ 局部位移
        world_move = self.rotation @ np.array(local_move)
        return world_move
    
    def move(self, forward_dist, left_dist, up_dist=0):
        """
        执行局部移动指令
        forward_dist: 前进距离 (机体X轴)
        left_dist: 左移距离 (机体Y轴)  
        up_dist: 上升距离 (机体Z轴)
        """
        # 局部坐标系下的位移
        local_move = np.array([forward_dist, left_dist, up_dist])
        
        # 转换到世界坐标系并更新位置
        world_move = self.local_to_world(local_move)
        self.position = self.position + world_move
        
        # 记录轨迹
        self.history.append(self.position.copy())
        
        return self.position.copy()
    
    def rotate(self, yaw_angle):
        """
        绕机体Z轴旋转 (改变朝向)
        yaw_angle: 旋转角度 (弧度)
        """
        # 绕Z轴的旋转矩阵
        Rz = np.array([
            [np.cos(yaw_angle), -np.sin(yaw_angle), 0],
            [np.sin(yaw_angle), np.cos(yaw_angle), 0],
            [0, 0, 1]
        ])
        
        # 更新旋转矩阵
        self.rotation = self.rotation @ Rz
        
    def print_status(self, step_name=""):
        """打印当前状态"""
        yaw_deg = np.degrees(self.get_orientation_angles())
        print(f"{step_name:10s} | 位置: [{self.position[0]:7.2f}, {self.position[1]:7.2f}, {self.position[2]:7.2f}] | 朝向: {yaw_deg:6.1f}°")


def visualize_trajectory(navigator, title="机器人3D移动轨迹"):
    """可视化移动轨迹"""
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    history = np.array(navigator.history)
    
    # 绘制轨迹线
    ax.plot(history[:, 0], history[:, 1], history[:, 2], 
            'b-', linewidth=2, alpha=0.6, label='移动轨迹')
    
    # 绘制起点 (绿色大球)
    ax.scatter(*history[0], color='green', s=200, marker='o', 
               edgecolors='black', linewidth=2, label='起点 (0,0,0)', zorder=5)
    
    # 绘制终点 (红色大球)
    ax.scatter(*history[-1], color='red', s=200, marker='o', 
               edgecolors='black', linewidth=2, label=f'终点 {tuple(history[-1].round(2))}', zorder=5)
    
    # 绘制中间点 (小灰点)
    if len(history) > 2:
        ax.scatter(history[1:-1, 0], history[1:-1, 1], history[1:-1, 2], 
                  color='gray', s=50, alpha=0.5, zorder=3)
    
    # 添加序号标注
    for i, pos in enumerate(history):
        if i == 0:
            ax.text(pos[0], pos[1], pos[2], '  起点', fontsize=10, color='green', fontweight='bold')
        elif i == len(history) - 1:
            ax.text(pos[0], pos[1], pos[2], '  终点', fontsize=10, color='red', fontweight='bold')
        else:
            ax.text(pos[0], pos[1], pos[2], f'  {i}', fontsize=8, color='gray')
    
    # 设置坐标轴
    ax.set_xlabel('X (世界坐标)', fontsize=12)
    ax.set_ylabel('Y (世界坐标)', fontsize=12)
    ax.set_zlabel('Z (世界坐标)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # 设置等比例显示
    max_range = np.array([
        history[:, 0].max() - history[:, 0].min(),
        history[:, 1].max() - history[:, 1].min(),
        history[:, 2].max() - history[:, 2].min()
    ]).max() / 2.0
    
    mid_x = (history[:, 0].max() + history[:, 0].min()) * 0.5
    mid_y = (history[:, 1].max() + history[:, 1].min()) * 0.5
    mid_z = (history[:, 2].max() + history[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plt.show()
    
    return fig


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("=" * 70)
    print("三维坐标转换程序 - 机器人局部移动指令执行")
    print("=" * 70)
    print("\n坐标系定义:")
    print("- 机体坐标系: X=前进, Y=左移, Z=上升")
    print("- 世界坐标系: 固定坐标系")
    print("- 转换公式: 世界位移 = 旋转矩阵 × 局部位移")
    print()
    
    # 初始化机器人
    robot = Robot3DNavigator()
    
    print("初始状态:")
    robot.print_status("起点")
    print()
    
    # 设置随机种子以便复现
    np.random.seed(42)
    
    # 执行20次随机移动
    num_steps = 20
    
    print(f"开始执行 {num_steps} 次随机移动...")
    print("-" * 70)
    
    for i in range(num_steps):
        # 随机生成移动指令
        forward = np.random.uniform(-2.0, 3.0)   # 前进/后退距离
        left = np.random.uniform(-1.5, 1.5)      # 左移/右移距离
        up = np.random.uniform(-0.5, 1.0)        # 上升/下降距离
        
        # 随机旋转 (改变朝向)
        rotate_angle = np.random.uniform(-np.pi/3, np.pi/3)  # ±60度
        
        # 执行移动
        robot.move(forward, left, up)
        robot.rotate(rotate_angle)
        
        # 打印状态
        robot.print_status(f"Step {i+1:2d}")
    
    print("-" * 70)
    print("\n最终状态:")
    robot.print_status("终点")
    
    # 计算并显示统计信息
    history = np.array(robot.history)
    start_pos = history[0]
    end_pos = history[-1]
    total_distance = np.sum(np.sqrt(np.sum(np.diff(history, axis=0)**2, axis=1)))
    straight_line_dist = np.linalg.norm(end_pos - start_pos)
    
    print("\n" + "=" * 70)
    print("移动统计:")
    print(f"  起点位置: {tuple(start_pos.round(2))}")
    print(f"  终点位置: {tuple(end_pos.round(2))}")
    print(f"  直线距离: {straight_line_dist:.2f}")
    print(f"  总移动距离: {total_distance:.2f}")
    print(f"  位移效率: {straight_line_dist/total_distance*100:.1f}%")
    print("=" * 70)
    
    # 可视化轨迹
    print("\n生成可视化图表...")
    visualize_trajectory(robot, "机器人3D移动轨迹 (20次随机移动)")

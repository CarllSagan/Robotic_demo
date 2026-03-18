
# 修复后的完整代码，重点修复维度问题
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
plt.rcParams['font.family'] = 'SimHei'

class RobotPoseVisualizer:
    def __init__(self):
        self.fig = plt.figure(figsize=(14, 10))
        self.ax = self.fig.add_subplot(111, projection='3d')
        self.history_pos = []
        self.history_rot = []
        
    def draw_coordinate_frame(self, pos, rot, scale=0.3, alpha=1.0, linewidth=2):
        """绘制坐标系：X红、Y绿、Z蓝"""
        # 确保pos是1维数组
        origin = np.array(pos).flatten()
        
        # 旋转矩阵的列向量就是各轴在世界坐标系的方向
        x_axis = rot[:, 0] * scale
        y_axis = rot[:, 1] * scale
        z_axis = rot[:, 2] * scale
        
        # 绘制坐标轴
        for axis, color, label in [(x_axis, 'red', 'X'), 
                                    (y_axis, 'green', 'Y'), 
                                    (z_axis, 'blue', 'Z')]:
            self.ax.quiver(*origin, *axis, 
                          color=color, alpha=alpha, 
                          arrow_length_ratio=0.3, 
                          linewidth=linewidth)
            # 轴标签
            end_point = origin + axis
            self.ax.text(*end_point, label, color=color, fontsize=10, weight='bold')
    
    def update(self, pos, rot, step, total_steps):
        """更新可视化 - 修复维度问题"""
        # 确保存储的是flatten后的位置
        pos_flat = np.array(pos).flatten()
        self.history_pos.append(pos_flat)
        self.history_rot.append(rot.copy())
        
        # 每5步清一次，避免太乱
        if step % 5 == 0 or step == total_steps - 1 or step == 0:
            self.ax.clear()
            
            # 绘制历史坐标系（半透明）
            for i, (h_pos, h_rot) in enumerate(zip(self.history_pos[:-1], self.history_rot[:-1])):
                if i % 3 == 0 or i == len(self.history_pos) - 2:  # 每3步显示一个历史姿态
                    self.draw_coordinate_frame(h_pos, h_rot, scale=0.2, alpha=0.3, linewidth=1)
            
            # 绘制当前坐标系（醒目）
            self.draw_coordinate_frame(pos_flat, rot, scale=0.5, alpha=1.0, linewidth=3)
            
            # 绘制轨迹 - 修复：history_pos现在存储的是flatten后的数组
            if len(self.history_pos) > 1:
                positions = np.array(self.history_pos)  # 现在是 (N, 3) 形状
                self.ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
                            'k--', alpha=0.5, linewidth=1, label='轨迹')
                self.ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], 
                               c=range(len(positions)), cmap='viridis', s=30)
            
            # 设置图形属性
            self.ax.set_xlabel('X (世界坐标系)', fontsize=12)
            self.ax.set_ylabel('Y (世界坐标系)', fontsize=12)
            self.ax.set_zlabel('Z (世界坐标系)', fontsize=12)
            self.ax.set_title(f'机器人位姿变换可视化 - 第 {step+1}/{total_steps} 步', fontsize=14)
            
            # 自动调整视角范围 - 关键修复：positions已经是2D数组
            if len(self.history_pos) > 0:
                positions = np.array(self.history_pos)
                margin = 1.0
                
                # 现在positions是 (N, 3)，可以直接用 [:, 0] 等
                x_min, x_max = positions[:, 0].min(), positions[:, 0].max()
                y_min, y_max = positions[:, 1].min(), positions[:, 1].max()
                z_min, z_max = positions[:, 2].min(), positions[:, 2].max()
                
                # 确保范围不为0（避免所有点在同一位置时显示问题）
                if x_max - x_min < 0.1: x_min, x_max = x_min - 0.5, x_max + 0.5
                if y_max - y_min < 0.1: y_min, y_max = y_min - 0.5, y_max + 0.5
                if z_max - z_min < 0.1: z_min, z_max = z_min - 0.5, z_max + 0.5
                
                self.ax.set_xlim([x_min - margin, x_max + margin])
                self.ax.set_ylim([y_min - margin, y_max + margin])
                self.ax.set_zlim([z_min - margin, z_max + margin])
            
            plt.draw()
            plt.pause(0.3)  # 增加暂停时间便于观察
        
        return self.fig


#============================================================================
# 测试用例
#============================================================================
def test_pure_translation():
    """测试纯平移"""
    print("\n" + "="*50)
    print("测试1: 纯平移验证")
    print("="*50)
    
    pos = np.zeros((3, 1))
    rot = np.eye(3)
    
    body_move = np.array([[1.0], [0], [0]])
    body_rot = np.eye(3)
    
    print(f"初始位置: {pos.flatten()}")
    print(f"机体坐标系位移: {body_move.flatten()}")
    
    pos = pos + rot @ body_move
    rot = rot @ body_rot
    
    print(f"最终位置: {pos.flatten()}")
    assert np.allclose(pos.flatten(), [1, 0, 0]), "纯平移测试失败"
    print("✅ 纯平移测试通过")

def test_pure_rotation():
    """测试纯旋转"""
    print("\n" + "="*50)
    print("测试2: 纯旋转验证")
    print("="*50)
    
    pos = np.array([[1.0], [0], [0]])
    rot = np.eye(3)
    
    theta = np.pi/2
    body_rot = np.array([
        [np.cos(theta), -np.sin(theta), 0],
        [np.sin(theta), np.cos(theta), 0],
        [0, 0, 1]
    ])
    body_move = np.zeros((3, 1))
    
    print(f"初始位置: {pos.flatten()}")
    print(f"绕Z轴旋转90度")
    
    new_pos = pos + rot @ body_move
    new_rot = rot @ body_rot
    
    print(f"最终位置: {new_pos.flatten()}")
    x_axis = new_rot[:, 0]
    print(f"新X轴方向: {x_axis}")
    assert np.allclose(x_axis, [0, 1, 0], atol=1e-10), "纯旋转测试失败"
    print("✅ 纯旋转测试通过")

#============================================================================
# 主程序
#============================================================================
if __name__ == "__main__":
    # 先运行测试
    test_pure_translation()
    test_pure_rotation()
    
    print("\n" + "="*50)
    print("开始可视化...")
    print("="*50)
    
    # 初始化
    visualizer = RobotPoseVisualizer()
    current_pos = np.zeros((3, 1))
    current_rot = np.eye(3)
    np.random.seed(42)
    
    # 执行随机移动
    steps = 15
    for i in range(steps):
        # 随机生成机体坐标系下的位移和旋转
        body_move = np.random.randn(3, 1) * 0.5
        
        theta_x = np.random.uniform(-np.pi/3, np.pi/3)
        theta_y = np.random.uniform(-np.pi/3, np.pi/3)
        theta_z = np.random.uniform(-np.pi/3, np.pi/3)
        
        Rx = np.array([[1,0,0],
                       [0,np.cos(theta_x), -np.sin(theta_x)],
                       [0,np.sin(theta_x), np.cos(theta_x)]])
        Ry = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                       [0,1,0],
                       [-np.sin(theta_y), 0, np.cos(theta_y)]])
        Rz = np.array([[np.cos(theta_z), -np.sin(theta_z), 0],
                       [np.sin(theta_z), np.cos(theta_z), 0],
                       [0,0,1]])
        
        body_rotation = Rz @ Ry @ Rx
        
        # 执行变换
        current_pos = current_pos + current_rot @ body_move
        current_rot = current_rot @ body_rotation
        
        # 可视化更新
        visualizer.update(current_pos, current_rot, i, steps)
        
        print(f"Step {i+1}: Pos=[{current_pos[0,0]:.2f}, {current_pos[1,0]:.2f}, {current_pos[2,0]:.2f}]")
    
    plt.ioff()
    plt.show()
    print("\n可视化完成！")

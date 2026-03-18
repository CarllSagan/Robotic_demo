
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def axis_to_matrix(axis, theta):
    # 将坐标系z轴变换到axis上
    # 产生一个垂直于axis的单位向量
    axis = np.array(axis).flatten()
    axis = axis / np.linalg.norm(axis)
    
    # 避免除零错误
    if abs(axis[2]) < 1e-6:
        u = np.array([0, 0, 1])
    else:
        u = np.array([1, 1, (-1*axis[0]+-1*axis[1])/axis[2]])
    u = u/np.linalg.norm(u)
    #通过叉乘得到一个垂直于axis的向量
    v = np.cross(axis, u)
    v = v/np.linalg.norm(v)
    # 构造旋转矩阵
    R_Aa = np.array([u, v, axis])
    Rz =  np.array([[np.cos(theta), np.sin(theta), 0],
                            [-np.sin(theta), np.cos(theta), 0],
                            [0, 0, 1]])
    R = R_Aa.T @ Rz @ R_Aa
    return R

def matrix_to_axis(R):
    cos_theta = (R[0,0]+R[1,1]+R[2,2]-1)/2
    sin_theta = np.sqrt((R[2,1]-R[1,2])**2+(R[0,2]-R[2,0])**2+(R[1,0]-R[0,1])**2)/2
    theta = np.arctan2(sin_theta, cos_theta)
    if abs(sin_theta) < 1e-6:
        axis = np.array([0, 0, 1])
    else:
        axis = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])/(2*sin_theta)
    return axis, theta

def plot_rotation(axis, theta, show_original=True):
    """
    可视化轴角旋转：显示旋转轴和旋转前后的坐标系
    """
    R = axis_to_matrix(axis, theta)
    axis = np.array(axis).flatten()
    axis = axis / np.linalg.norm(axis)
    
    fig = plt.figure(figsize=(12, 5))
    
    # 左图：3D视图
    ax1 = fig.add_subplot(121, projection='3d')
    
    # 原始坐标系（可选）
    if show_original:
        origin = np.array([0, 0, 0])
        ax1.quiver(*origin, 1, 0, 0, color='gray', alpha=0.3, arrow_length_ratio=0.1, linewidth=2)
        ax1.quiver(*origin, 0, 1, 0, color='gray', alpha=0.3, arrow_length_ratio=0.1, linewidth=2)
        ax1.quiver(*origin, 0, 0, 1, color='gray', alpha=0.3, arrow_length_ratio=0.1, linewidth=2)
        ax1.text(1.1, 0, 0, 'X₀', color='gray', fontsize=10)
        ax1.text(0, 1.1, 0, 'Y₀', color='gray', fontsize=10)
        ax1.text(0, 0, 1.1, 'Z₀', color='gray', fontsize=10)
    
    # 旋转后的坐标系
    ex, ey, ez = R @ np.array([1, 0, 0]), R @ np.array([0, 1, 0]), R @ np.array([0, 0, 1])
    ax1.quiver(*origin, *ex, color='red', arrow_length_ratio=0.1, linewidth=3)
    ax1.quiver(*origin, *ey, color='green', arrow_length_ratio=0.1, linewidth=3)
    ax1.quiver(*origin, *ez, color='blue', arrow_length_ratio=0.1, linewidth=3)
    ax1.text(*(ex*1.1), 'X', color='red', fontsize=12, weight='bold')
    ax1.text(*(ey*1.1), 'Y', color='green', fontsize=12, weight='bold')
    ax1.text(*(ez*1.1), 'Z', color='blue', fontsize=12, weight='bold')
    
    # 旋转轴
    ax1.quiver(*origin, *(axis*1.5), color='purple', arrow_length_ratio=0.1, linewidth=4, linestyle='--')
    ax1.text(*(axis*1.6), 'Axis', color='purple', fontsize=12, weight='bold')
    
    # 绘制旋转弧线
    if abs(theta) > 0.01:
        t = np.linspace(0, theta, 50)
        # 在XY平面画弧然后旋转到轴周围
        circle_pts = np.array([np.cos(t), np.sin(t), np.zeros_like(t)])
        arc_pts = R @ circle_pts
        ax1.plot(arc_pts[0], arc_pts[1], arc_pts[2], 'orange', linewidth=3, label=f'θ={np.degrees(theta):.1f}°')
    
    ax1.set_xlim([-1.5, 1.5])
    ax1.set_ylim([-1.5, 1.5])
    ax1.set_zlim([-1.5, 1.5])
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title(f'3D Rotation View\nAxis: [{axis[0]:.2f}, {axis[1]:.2f}, {axis[2]:.2f}], θ={np.degrees(theta):.1f}°')
    ax1.legend()
    
    # 右图：旋转矩阵热力图
    ax2 = fig.add_subplot(122)
    im = ax2.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
    ax2.set_xticks([0, 1, 2])
    ax2.set_yticks([0, 1, 2])
    ax2.set_xticklabels(['X', 'Y', 'Z'])
    ax2.set_yticklabels(['X\'', 'Y\'', 'Z\''])
    
    # 添加数值标注
    for i in range(3):
        for j in range(3):
            text = ax2.text(j, i, f'{R[i, j]:.3f}', ha="center", va="center", color="black", fontsize=12)
    
    plt.colorbar(im, ax=ax2, shrink=0.8)
    ax2.set_title('Rotation Matrix R')
    
    plt.tight_layout()
    plt.show()
    return fig

def plot_rotation_matrix(R, show_original=True):
    """
    从旋转矩阵可视化：显示对应的轴角和坐标系
    """
    axis, theta = matrix_to_axis(R)
    return plot_rotation(axis, theta, show_original)

def animate_rotation(axis, theta, steps=20):
    """
    创建旋转动画帧（返回多个图形）
    """
    axis = np.array(axis).flatten()
    axis = axis / np.linalg.norm(axis)
    
    figs = []
    for i, t in enumerate(np.linspace(0, theta, steps)):
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        R = axis_to_matrix(axis, t)
        origin = np.array([0, 0, 0])
        
        # 原始坐标系
        if i > 0:
            ax.quiver(*origin, 1, 0, 0, color='gray', alpha=0.2, arrow_length_ratio=0.1)
            ax.quiver(*origin, 0, 1, 0, color='gray', alpha=0.2, arrow_length_ratio=0.1)
            ax.quiver(*origin, 0, 0, 1, color='gray', alpha=0.2, arrow_length_ratio=0.1)
        
        # 当前旋转坐标系
        ex, ey, ez = R @ np.array([1, 0, 0]), R @ np.array([0, 1, 0]), R @ np.array([0, 0, 1])
        colors = ['red', 'green', 'blue']
        for vec, color, label in zip([ex, ey, ez], colors, ['X', 'Y', 'Z']):
            ax.quiver(*origin, *vec, color=color, arrow_length_ratio=0.1, linewidth=3)
            ax.text(*(vec*1.1), label, color=color, fontsize=12, weight='bold')
        
        # 旋转轴
        ax.quiver(*origin, *(axis*1.3), color='purple', arrow_length_ratio=0.1, linewidth=3, linestyle='--')
        
        ax.set_xlim([-1.5, 1.5])
        ax.set_ylim([-1.5, 1.5])
        ax.set_zlim([-1.5, 1.5])
        ax.set_title(f'Step {i+1}/{steps}: θ={np.degrees(t):.1f}°')
        
        figs.append(fig)
        plt.close(fig)
    
    return figs


if __name__ == "__main__":
    # 测试用例
    print("测试1: 绕Z轴旋转90度")
    axis1 = np.array([0, 0, 1])
    theta1 = np.pi/2
    R1 = axis_to_matrix(axis1, theta1)
    print("旋转矩阵:\n", R1)
    axis_back, theta_back = matrix_to_axis(R1)
    print(f"还原的轴: {axis_back}, 角度: {np.degrees(theta_back):.1f}°")
    plot_rotation(axis1, theta1)
    
    print("\n测试2: 绕任意轴旋转")
    axis2 = np.array([1, 1, 1])
    theta2 = np.pi/3
    plot_rotation(axis2, theta2)
    
    print("\n测试3: 从旋转矩阵可视化")
    R_test = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])  # 90度绕Z轴
    plot_rotation_matrix(R_test)

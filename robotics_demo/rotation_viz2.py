
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# def axis_to_matrix(axis, theta):
#     """
#     将轴角表示转换为旋转矩阵
#     使用右手定则：大拇指指向axis方向，四指弯曲方向为旋转正方向（逆时针）
#     """
#     axis = np.array(axis).flatten()
#     axis = axis / np.linalg.norm(axis)
    
#     # 罗德里格斯旋转公式 (Rodrigues' rotation formula)
#     # 这是标准的右手定则旋转矩阵
#     K = np.array([[0, -axis[2], axis[1]],
#                   [axis[2], 0, -axis[0]],
#                   [-axis[1], axis[0], 0]])  # 反对称矩阵 (axis的叉乘矩阵)
    
#     # R = I + sin(theta)*K + (1-cos(theta))*K^2
#     R = np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)
#     return R

# def matrix_to_axis(R):
#     """
#     从旋转矩阵提取轴角表示
#     返回的theta范围: [0, pi] (通常约定)
#     """
#     # 计算旋转角度
#     cos_theta = (np.trace(R) - 1) / 2
#     cos_theta = np.clip(cos_theta, -1, 1)  # 防止数值误差
#     theta = np.arccos(cos_theta)
    
#     # 计算旋转轴
#     if np.abs(theta) < 1e-6:
#         # 无旋转或极小旋转，轴不确定，默认Z轴
#         axis = np.array([0, 0, 1])
#     elif np.abs(theta - np.pi) < 1e-6:
#         # 180度旋转，需要特殊处理
#         # R = I + 2*K^2 (当theta=pi时，sin(theta)=0)
#         # 对角线元素: R[ii] = 1 + 2*(axis[i]^2 - 1) = 2*axis[i]^2 - 1
#         axis = np.sqrt((np.diag(R) + 1) / 2)
#         # 确定符号
#         if R[0, 1] < 0: axis[0] = -axis[0]
#         if R[0, 2] < 0: axis[2] = -axis[2]
#         if axis[0] * axis[1] * R[0, 1] < 0: axis[1] = -axis[1]
#     else:
#         # 一般情况
#         axis = np.array([R[2, 1] - R[1, 2],
#                         R[0, 2] - R[2, 0],
#                         R[1, 0] - R[0, 1]])
#         axis = axis / (2 * np.sin(theta))
    
#     return axis, theta

def axis_to_matrix(axis, theta):
    # 将坐标系z轴变换到axis上
    # 产生一个垂直于axis的单位向量
    axis = np.array(axis).flatten()
    axis = axis / np.linalg.norm(axis)
    
    # 避免除零错误
    if abs(axis[2]) < 1e-6:
        u = np.array([0, 0, 1])
    else:
        #在以axis为法向量的平面中随机生成一个向量
        u = np.array([1, 1, (-1*axis[0]+-1*axis[1])/axis[2]])
    
    u = u/np.linalg.norm(u)
    #通过叉乘得到一个垂直于axis的向量
    v = np.cross(axis, u)
    v = v/np.linalg.norm(v)
    # 构造旋转矩阵
    R_Aa = np.array([u, v, axis]).T
    Rz =  np.array([[np.cos(theta), -1*np.sin(theta), 0],
                            [np.sin(theta), np.cos(theta), 0],
                            [0, 0, 1]])
    R = R_Aa @ Rz @ R_Aa.T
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
    使用右手定则：大拇指指向axis，四指弯曲方向为旋转正方向
    """
    R = axis_to_matrix(axis, theta)
    axis = np.array(axis).flatten()
    axis = axis / np.linalg.norm(axis)
    
    fig = plt.figure(figsize=(14, 6))
    
    # 左图：3D视图
    ax1 = fig.add_subplot(131, projection='3d')
    origin = np.array([0, 0, 0])
    
    # 原始坐标系（可选）
    if show_original:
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
    
    # 旋转轴（紫色，带双向箭头表示旋转方向）
    ax1.quiver(*origin, *(axis*1.5), color='purple', arrow_length_ratio=0.1, linewidth=4)
    ax1.text(*(axis*1.6), f'Axis\n[{axis[0]:.2f}, {axis[1]:.2f}, {axis[2]:.2f}]', 
             color='purple', fontsize=10, weight='bold')
    
    # 绘制旋转弧线 - 显示旋转方向
    if abs(theta) > 0.01:
        # 在垂直于axis的平面内绘制圆弧
        # 选择一个不与axis平行的向量作为起点
        if abs(axis[2]) < 0.9:
            ref_vec = np.array([0, 0, 1])
        else:
            ref_vec = np.array([0, 1, 0])
        
        # 在垂直于axis的平面内构造圆
        u = np.cross(axis, ref_vec)
        u = u / np.linalg.norm(u)
        v = np.cross(axis, u)
        v = v / np.linalg.norm(v)
        
        # 绘制圆弧（从X轴开始旋转）
        t = np.linspace(0, theta, 50)
        # X轴在旋转过程中的轨迹
        x_start = np.array([1, 0, 0])
        # 将x_start投影到垂直于axis的平面
        x_perp = x_start - np.dot(x_start, axis) * axis
        if np.linalg.norm(x_perp) > 1e-6:
            x_perp = x_perp / np.linalg.norm(x_perp)
            # 构造圆弧
            arc_points = []
            for angle in t:
                # 在当前角度下的旋转
                R_temp = axis_to_matrix(axis, angle)
                point = R_temp @ x_start
                arc_points.append(point)
            arc_points = np.array(arc_points).T
            ax1.plot(arc_points[0], arc_points[1], arc_points[2], 
                    'orange', linewidth=3, label=f'θ={np.degrees(theta):.1f}° (CCW)')
            
            # 添加方向箭头
            mid_idx = len(t) // 2
            if mid_idx > 0 and mid_idx < len(t) - 1:
                mid_point = arc_points[:, mid_idx]
                next_point = arc_points[:, mid_idx + 1]
                direction = next_point - mid_point
                ax1.quiver(*mid_point, *direction*3, color='orange', 
                          arrow_length_ratio=0.3, linewidth=2)
    
    ax1.set_xlim([-1.5, 1.5])
    ax1.set_ylim([-1.5, 1.5])
    ax1.set_zlim([-1.5, 1.5])
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title(f'3D Rotation View (Right-Hand Rule)\nAxis: [{axis[0]:.2f}, {axis[1]:.2f}, {axis[2]:.2f}], θ={np.degrees(theta):.1f}°')
    ax1.legend()
    
    # 中图：旋转矩阵热力图
    ax2 = fig.add_subplot(132)
    im = ax2.imshow(R, cmap='RdBu_r', vmin=-1, vmax=1)
    ax2.set_xticks([0, 1, 2])
    ax2.set_yticks([0, 1, 2])
    ax2.set_xticklabels(['X', 'Y', 'Z'])
    ax2.set_yticklabels(['X\'', 'Y\'', 'Z\''])
    
    for i in range(3):
        for j in range(3):
            text = ax2.text(j, i, f'{R[i, j]:.3f}', ha="center", va="center", 
                          color="white" if abs(R[i,j]) > 0.5 else "black", fontsize=11, weight='bold')
    
    plt.colorbar(im, ax=ax2, shrink=0.8)
    ax2.set_title('Rotation Matrix R')
    
    # 右图：右手定则示意图
    ax3 = fig.add_subplot(133, projection='3d')
    ax3.set_title('Right-Hand Rule\n(Thumb=Axis, Fingers=Rotation Direction)')
    
    # 绘制右手坐标系
    ax3.quiver(0, 0, 0, 1, 0, 0, color='red', arrow_length_ratio=0.1, linewidth=2)
    ax3.quiver(0, 0, 0, 0, 1, 0, color='green', arrow_length_ratio=0.1, linewidth=2)
    ax3.quiver(0, 0, 0, 0, 0, 1, color='blue', arrow_length_ratio=0.1, linewidth=2)
    
    # 绘制旋转轴和旋转方向示意
    ax3.quiver(0, 0, 0, *(axis*1.2), color='purple', arrow_length_ratio=0.1, linewidth=4)
    
    # 绘制旋转方向的圆弧（简化示意）
    if abs(theta) > 0.01:
        theta_arc = np.linspace(0, min(theta, np.pi), 30)
        # 在XY平面绘制示意圆弧
        r = 0.8
        if abs(axis[2]) > 0.9:  # 如果轴接近Z轴，在XY平面画圆
            x_arc = r * np.cos(theta_arc)
            y_arc = r * np.sin(theta_arc)
            z_arc = np.zeros_like(theta_arc)
        else:  # 否则在垂直于axis的平面画示意
            x_arc = r * np.cos(theta_arc) * 0.5
            y_arc = r * np.sin(theta_arc) * 0.5
            z_arc = np.ones_like(theta_arc) * 0.5
        
        ax3.plot(x_arc, y_arc, z_arc, 'orange', linewidth=3)
        # 方向箭头
        if len(theta_arc) > 5:
            idx = len(theta_arc) // 2
            dx = -r * np.sin(theta_arc[idx]) * 0.3
            dy = r * np.cos(theta_arc[idx]) * 0.3
            dz = 0
            ax3.quiver(x_arc[idx], y_arc[idx], z_arc[idx], dx, dy, dz, 
                      color='orange', arrow_length_ratio=0.5, linewidth=2)
    
    ax3.set_xlim([-1.2, 1.2])
    ax3.set_ylim([-1.2, 1.2])
    ax3.set_zlim([-1.2, 1.2])
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_zlabel('Z')
    
    plt.tight_layout()
    plt.show()
    return fig

def plot_rotation_matrix(R, show_original=True):
    """
    从旋转矩阵可视化：显示对应的轴角和坐标系
    """
    axis, theta = matrix_to_axis(R)
    return plot_rotation(axis, theta, show_original)


if __name__ == "__main__":
    print("=" * 60)
    print("测试右手定则：大拇指指向轴方向，四指弯曲为旋转方向")
    print("=" * 60)
    
    # 测试1: 绕Z轴正方向旋转90度（从Z轴正方向看向原点，应该是逆时针）
    print("\n测试1: 绕Z轴旋转+90度")
    print("预期：X轴转向Y轴（逆时针）")
    axis1 = np.array([0, 0, 1])
    theta1 = np.pi/2
    R1 = axis_to_matrix(axis1, theta1)
    print("旋转矩阵 R:\n", np.round(R1, 6))
    print("R @ [1,0,0] =", np.round(R1 @ [1, 0, 0], 6), "(应该接近 [0, 1, 0])")
    print("R @ [0,1,0] =", np.round(R1 @ [0, 1, 0], 6), "(应该接近 [-1, 0, 0])")
    axis_back, theta_back = matrix_to_axis(R1)
    print(f"还原的轴: [{axis_back[0]:.4f}, {axis_back[1]:.4f}, {axis_back[2]:.4f}]")
    print(f"还原的角度: {np.degrees(theta_back):.1f}°")
    plot_rotation(axis1, theta1)
    
    # 测试2: 绕Z轴负方向旋转（顺时针）
    print("\n测试2: 绕Z轴旋转-90度（顺时针）")
    theta2 = -np.pi/2
    R2 = axis_to_matrix(axis1, theta2)
    print("旋转矩阵 R:\n", np.round(R2, 6))
    print("R @ [1,0,0] =", np.round(R2 @ [1, 0, 0], 6), "(应该接近 [0, -1, 0])")
    plot_rotation(axis1, theta2)
    
    # 测试3: 绕X轴旋转
    print("\n测试3: 绕X轴旋转+90度")
    print("预期：Y轴转向Z轴（从X轴正方向看向原点，逆时针）")
    axis3 = np.array([1, 0, 0])
    theta3 = np.pi/2
    R3 = axis_to_matrix(axis3, theta3)
    print("旋转矩阵 R:\n", np.round(R3, 6))
    print("R @ [0,1,0] =", np.round(R3 @ [0, 1, 0], 6), "(应该接近 [0, 0, 1])")
    plot_rotation(axis3, theta3)
    
    # 测试4: 绕任意轴
    print("\n测试4: 绕[1,1,1]轴旋转120度")
    axis4 = np.array([1, 1, 1])
    theta4 = 2*np.pi/3
    R4 = axis_to_matrix(axis4, theta4)
    print("旋转矩阵 R:\n", np.round(R4, 6))
    plot_rotation(axis4, theta4)

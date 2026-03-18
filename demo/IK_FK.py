import numpy as np
import matplotlib.pyplot as plt

# -------------------------- 1. 定义机械臂参数和核心函数 --------------------------
# 连杆长度（可根据需要调整）
L1 = 2.0  # 第一连杆长度
L2 = 1.5  # 第二连杆长度

def forward_kinematics(theta1, theta2):
    """
    正运动学计算：根据两个关节角度，计算末端执行器的坐标
    :param theta1: 关节1角度（弧度）
    :param theta2: 关节2角度（弧度）
    :return: 末端坐标 (x, y)
    """
    # 正运动学公式（两连杆）
    x = L1 * np.cos(theta1) + L2 * np.cos(theta1 + theta2)
    y = L1 * np.sin(theta1) + L2 * np.sin(theta1 + theta2)
    return x, y

def inverse_kinematics_search(target_x, target_y, step=1):
    """
    搜索法求解逆运动学：遍历角度找误差最小的解
    :param target_x: 目标点x坐标
    :param target_y: 目标点y坐标
    :param step: 角度遍历步长（度数），步长越小精度越高，速度越慢
    :return: 最优解1、最优解2、最小误差、是否可达
    """
    # 角度遍历范围（关节1：0~360°，关节2：-180~180°，符合机械臂实际运动范围）
    theta1_range = np.arange(0, 360, step)
    theta2_range = np.arange(-180, 180, step)
    
    min_error = float('inf')  # 初始化最小误差
    best_theta1 = 0.0
    best_theta2 = 0.0
    error_list = []  # 存储所有角度组合的误差，用于找第二个解
    
    # 遍历所有角度组合
    for theta1_deg in theta1_range:
        for theta2_deg in theta2_range:
            # 角度转弧度
            theta1_rad = np.radians(theta1_deg)
            theta2_rad = np.radians(theta2_deg)
            
            # 计算末端位置
            x, y = forward_kinematics(theta1_rad, theta2_rad)
            
            # 计算与目标点的欧氏距离（误差）
            error = np.sqrt((x - target_x)**2 + (y - target_y)**2)
            error_list.append((error, theta1_deg, theta2_deg))
            
            # 更新最优解
            if error < min_error:
                min_error = min_error = error
                best_theta1 = theta1_deg
                best_theta2 = theta2_deg
    
    # 判断是否可达（误差阈值：步长对应的精度，这里取0.1）
    reachable = min_error < 0.1
    
    # 找第二个解（误差第二小，且与最优解角度差大于30°，避免重复）
    error_list.sort(key=lambda item: item[0])
    second_theta1, second_theta2 = 0, 0
    if len(error_list) > 1:
        for item in error_list[1:]:
            err, t1, t2 = item
            # 与最优解角度差足够大，且误差接近最小误差
            if (abs(t1 - best_theta1) > 30 or abs(t2 - best_theta2) > 30) and err < min_error + 0.1:
                second_theta1 = t1
                second_theta2 = t2
                break
    
    return (best_theta1, best_theta2), (second_theta1, second_theta2), min_error, reachable

def plot_arm(theta1_deg, theta2_deg, target_x, target_y, title):
    """
    绘制机械臂和目标点
    :param theta1_deg: 关节1角度（度数）
    :param theta2_deg: 关节2角度（度数）
    :param target_x: 目标点x
    :param target_y: 目标点y
    :param title: 图表标题
    """
    # 角度转弧度
    theta1 = np.radians(theta1_deg)
    theta2 = np.radians(theta2_deg)
    
    # 计算各关节坐标
    joint1_x = 0.0
    joint1_y = 0.0
    joint2_x = L1 * np.cos(theta1)
    joint2_y = L1 * np.sin(theta1)
    end_x = joint2_x + L2 * np.cos(theta1 + theta2)
    end_y = joint2_y + L2 * np.sin(theta1 + theta2)
    
    # 绘图
    plt.figure(figsize=(8, 8))
    # 绘制机械臂连杆
    plt.plot([joint1_x, joint2_x], [joint1_y, joint2_y], 'b-', linewidth=5, label='连杆1')
    plt.plot([joint2_x, end_x], [joint2_y, end_y], 'r-', linewidth=5, label='连杆2')
    # 绘制关节点
    plt.scatter([joint1_x, joint2_x, end_x], [joint1_y, joint2_y, end_y], 
                c='black', s=100, zorder=5, label='关节/末端')
    # 绘制目标点
    plt.scatter(target_x, target_y, c='red', marker='*', s=200, zorder=4, label='目标点')
    
    # 设置坐标系
    plt.xlim(-(L1+L2+0.5), L1+L2+0.5)
    plt.ylim(-(L1+L2+0.5), L1+L2+0.5)
    plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
    plt.grid(True)
    plt.axis('equal')
    plt.title(title, fontsize=12)
    plt.legend()
    plt.show()

# -------------------------- 2. 主程序执行 --------------------------
if __name__ == "__main__":
    # 输入目标点（可修改）
    target_x = 2.5
    target_y = 1.5
    
    # 搜索逆运动学解（步长1°，精度和速度平衡）
    best_sol, second_sol, min_error, reachable = inverse_kinematics_search(target_x, target_y)
    
    # 输出结果
    print("="*50)
    print(f"目标点坐标：({target_x}, {target_y})")
    if reachable:
        print(f"最小误差：{min_error:.6f}")
        print(f"最优解（角度1，角度2）：({best_sol[0]:.1f}°, {best_sol[1]:.1f}°)")
        # 绘制最优解机械臂
        plot_arm(best_sol[0], best_sol[1], target_x, target_y, 
                 f"最优解：θ1={best_sol[0]:.1f}°, θ2={best_sol[1]:.1f}° 误差={min_error:.6f}")
        
        # 输出并绘制第二个解（如果存在）
        if second_sol != (0, 0):
            second_error = np.sqrt((forward_kinematics(np.radians(second_sol[0]), np.radians(second_sol[1]))[0] - target_x)**2 + 
                                   (forward_kinematics(np.radians(second_sol[0]), np.radians(second_sol[1]))[1] - target_y)**2)
            print(f"第二个解（角度1，角度2）：({second_sol[0]:.1f}°, {second_sol[1]:.1f}°) 误差={second_error:.6f}")
            plot_arm(second_sol[0], second_sol[1], target_x, target_y, 
                     f"第二个解：θ1={second_sol[0]:.1f}°, θ2={second_sol[1]:.1f}° 误差={second_error:.6f}")
    else:
        print("超出工作空间！")
        print(f"最近可达点误差：{min_error:.6f}")
        # 绘制最近可达的机械臂
        plot_arm(best_sol[0], best_sol[1], target_x, target_y, 
                 f"超出工作空间 - 最近可达：θ1={best_sol[0]:.1f}°, θ2={best_sol[1]:.1f}° 误差={min_error:.6f}")
    print("="*50)
import numpy as np
import matplotlib.pyplot as plt



#机械臂定义
class RobotArm2D(object):
    def __init__(self, l1, l2,theta1,theta2, base = (0,0)):
        self.l1 = l1
        self.l2 = l2
        self.theta1 = theta1
        self.theta2 = theta2
        self.base = base
    
    #通过逆运动学求解角度 (搜索方法求取数值解)
    # def goto(self, x,y):
    #     alpha = np.random.uniform(0,2*np.pi)
    #     beta = np.random.uniform(0,2*np.pi)
    #     x_0,y_0 = (self.base[0] + self.l1 * np.cos(alpha)+self.l2*np.cos(beta), self.base[1] + self.l1 * np.sin(alpha)+self.l2*np.sin(beta))

    #     distance = (x_0 - x)**2 + (y_0 - y)**2 #为方便后续搜索，这里不取平方根
    #     learning_rate = 0.001 #学习率
    #     max_iter = 1000000
    #     #梯度下降
    #     for i in range(max_iter):
    #         alpha += learning_rate * (-1*self.l1 *np.sin(alpha)*(self.l1*np.cos(alpha)+self.l2*np.cos(beta)-x_0 )+self.l2*np.cos(alpha))
    #         beta += learning_rate * (-1*self.l2 *np.sin(beta)*(self.l1*np.cos(alpha)+self.l2*np.cos(beta)-x_0 )+self.l2*np.sin(beta))
    #         if abs(self.l1*np.cos(alpha)+self.l2*np.cos(beta)-x_0 ) < 0.01 and abs(self.l1*np.sin(alpha)+self.l2*np.sin(beta)-y_0 ) < 0.01:
    #             print("找到解")
    #             break
    #     else:
    #         print("未找到合适的解")
        
    #     self.theta1 = alpha
    #     self.theta2 = beta

    #     return (alpha, beta)
    
    def goto(self, x, y, learning_rate=0.001, max_iterations=10000, tolerance=0.001):
        # Target relative to base
        dx = x - self.base[0]
        dy = y - self.base[1]
        
        # Initialize angles from current state
        theta1 = self.theta1
        theta2 = self.theta2
        
        # Track convergence
        error_history = []
        
        for i in range(max_iterations):
            # Forward kinematics - current end position
            x_current = self.l1 * np.cos(theta1) + self.l2 * np.cos(theta1 + theta2)
            y_current = self.l1 * np.sin(theta1) + self.l2 * np.sin(theta1 + theta2)
            
            # Position error (THIS WAS THE BUG - should compare to target x,y not x_0,y_0)
            error_x = x_current - dx
            error_y = y_current - dy
            distance = np.sqrt(error_x**2 + error_y**2)
            
            # Track error for debugging
            error_history.append(distance)
            
            # Check convergence
            if distance < tolerance:
                print(f"✓ 找到解 at iteration {i}, error: {distance:.6f}")
                break
            
            # Compute Jacobian Matrix (partial derivatives)
            # J = [[∂x/∂θ1, ∂x/∂θ2], [∂y/∂θ1, ∂y/∂θ2]]
            J11 = -self.l1 * np.sin(theta1) - self.l2 * np.sin(theta1 + theta2)  # ∂x/∂θ1
            J12 = -self.l2 * np.sin(theta1 + theta2)                              # ∂x/∂θ2
            J21 = self.l1 * np.cos(theta1) + self.l2 * np.cos(theta1 + theta2)   # ∂y/∂θ1
            J22 = self.l2 * np.cos(theta1 + theta2)                               # ∂y/∂θ2
            
            # Gradient descent using Jacobian transpose method
            # Δθ = -α * J^T * error
            delta_theta1 = -learning_rate * (J11 * error_x + J21 * error_y)
            delta_theta2 = -learning_rate * (J12 * error_x + J22 * error_y)
            
            # Update angles
            theta1 += delta_theta1
            theta2 += delta_theta2
        else:
            print(f"✗ 未找到合适的解，最终 error: {distance:.6f}")
        
        # Store final angles
        self.theta1 = theta1
        self.theta2 = theta2
        
        # Verify solution
        final_pos = self.get_position()
        print(f"初始位置：({self.base[0]:.2f}, {self.base[1]:.2f})")
        print(f"目标位置：({x:.2f}, {y:.2f})")
        print(f"最终位置：({final_pos[0]:.4f}, {final_pos[1]:.4f})")
        print(f"关节角度：theta1={np.degrees(theta1):.2f}°, theta2={np.degrees(theta2):.2f}°")
        
        return (self.theta1, self.theta2)

    # 通过正运动学求解坐标
    def get_position(self):
        x = self.base[0] + self.l1 * np.cos(self.theta1) + self.l2 * np.cos(self.theta1 + self.theta2)
        y = self.base[1] + self.l1 * np.sin(self.theta1) + self.l2 * np.sin(self.theta1 + self.theta2)
        return (x, y)
    
class Visualizer:
    def __init__(self,ROBOT_ARM):
        self.fig = plt.figure(figsize=(14, 10))
        self.ax = self.fig.add_subplot(111)
        self.robot_arm = ROBOT_ARM
    def update(self, theta1, theta2):
        self.robot_arm.theta1 = theta1
        self.robot_arm.theta2 = theta2
        x = [self.robot_arm.base[0], self.robot_arm.base[0] + self.robot_arm.l1 * np.cos(theta1), self.robot_arm.base[0] + self.robot_arm.l1 * np.cos(theta1) + self.robot_arm.l2 * np.cos(theta1 + theta2)]
        y = [self.robot_arm.base[1], self.robot_arm.base[1] + self.robot_arm.l1 * np.sin(theta1), self.robot_arm.base[1] + self.robot_arm.l1 * np.sin(theta1) + self.robot_arm.l2 * np.sin(theta1 + theta2)]
        self.ax.clear()
        self.ax.plot(x, y, 'o-', linewidth=5, markersize=10)
        plt.xlim(-3, 3)
        plt.ylim(-3, 3)
        plt.grid()
        plt.pause(0.01)

    

if __name__ == "__main__":
    theta1 = np.pi / 2
    theta2 = np.pi / 2
    base = (0, 0)
    l1 = 1
    l2 = 1
    robot_arm = RobotArm2D(l1, l2, theta1, theta2, base)
    visual_window = Visualizer(robot_arm)

    for i in range(100):
        x = float(input("请输入目标x坐标: "))
        y = float(input("请输入目标y坐标: "))
        theta1, theta2 = robot_arm.goto(x, y)
        visual_window.update(theta1, theta2)
        
    
    
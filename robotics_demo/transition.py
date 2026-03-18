#==============================================================================
#机器人坐标系与位姿变换（三维）
#==============================================================================
import numpy as np

#位置变换
def pos_trans(p, q):
    return np.array(p) + np.array(q)
#旋转变换
def rot_trans(r, q):
    return r @ q
#综合变换
def trans(p, r, q):
    return p+ r @ q

#执行 20次连续移动
if __name__ == "__main__":
    current_pos_world = np.zeros((3,1))
    current_rot_world = np.array([[1,0,0],
                                [0,1,0],
                                [0,0,1]])
     #初始姿态为单位矩阵
     
    for i in range(20):
        #随机生成一个移动向量
        random_move_body = np.random.rand(3,1)

        theta_x = np.random.uniform(-np.pi, np.pi)
        theta_y = np.random.uniform(-np.pi, np.pi) 
        theta_z = np.random.uniform(-np.pi, np.pi)

        Rx = np.array([[1,0,0],
                       [0,np.cos(theta_x), -np.sin(theta_x)],
                       [0,np.sin(theta_x), np.cos(theta_x)]])
        Ry = np.array([[np.cos(theta_y), 0, np.sin(theta_y)],
                       [0,1,0],
                       [-np.sin(theta_y), 0, np.cos(theta_y)]])
        Rz = np.array([[np.cos(theta_z), -np.sin(theta_z), 0],
                       [np.sin(theta_z), np.cos(theta_z), 0],
                       [0,0,1]])
        random_rotation_body = Rz @ Ry @ Rx
        print("random_move:", random_move_body)
        print("random_rotation:", random_rotation_body)
        #执行变换
        
        
        current_pos_world =current_pos_world + current_rot_world @ random_move_body
        current_rot_world = current_rot_world @ random_rotation_body
         
        print("pos:",i,current_pos_world)
        print("rot:",i,current_rot_world)

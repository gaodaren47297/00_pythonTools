from math import sin,cos,pi,sqrt,acos,atan,atan2
import numpy as np
target_distance=100    #m
target_pitch=15        #度
target_yaw=25           #度

sight_obervation_distance=8
sight_obervation_pitch=45
sight_obervation_yaw=30

sight_current_pith=60
sight_current_yaw=18

#---------------
target_distance=100    #m
target_pitch=90        #度
target_yaw=0           #度

sight_obervation_distance=10
sight_obervation_pitch=90
sight_obervation_yaw=90

sight_current_pith=0
sight_current_yaw=90



#球坐标系转笛卡尔坐标
def pose_to_dikaer(pitch,yaw,distance=1):
    '''
    pitch:俯仰角；yaw：偏航角
    x = r *cos(pitch)*cos(yaw)
    y=r*cos(pitch)*sin(yaw)
    z=r*sin(pitch)
    或者
    x=r*sin(pitch)*cos（yaw）
    y=r*sin（pitch）*sin（yaw）
    z=r*cos（pitch）

    r:目标的距离
    pitch：俯仰角（从Z轴测量的角度）,垂直方向，从X轴正方向开始【0-180】
    yaw：偏航角（在xy平面内，水平方向，从x轴正方向到目标点的投影与x轴之间的夹角【0-360】

    '''
    #角度转弧度
    pitch=pitch/180*pi
    yaw=yaw/180*pi
    x=distance*cos(pitch)*cos(yaw)
    y=distance*cos(pitch)*sin(yaw)
    z=distance*sin(yaw)
    return np.array([x,y,z])

#笛卡尔坐标转球坐标
def dikaer_to_pose(x,y,z):
    '''
    r=sqrt(x**2+y**2+z**2)
    pitch=arctan(sqrt（x**2+y**2）/z)=arccos(z/r)=arcsin(z/r)
    yaw=arctan(y/x)
    '''
    r=sqrt(x*x+y*y+z*z)
    pitch=acos(z/r)
    pitch=pitch/pi*180

    yaw=atan(y/x)
    yaw=yaw/pi*180
    return pitch,yaw


def main():

    target_position = pose_to_dikaer(target_pitch, target_yaw, target_distance)
    sight_position=pose_to_dikaer(sight_obervation_pitch, sight_obervation_yaw, sight_obervation_distance)
    sight_target=target_position-sight_position    #瞄准镜到目标点的向量
    sight_target=sight_target/np.linalg.norm(sight_target)
    sight_target_dir=dikaer_to_pose(sight_target[0],sight_target[1],sight_target[2])
    delta_pitch=sight_target_dir[0]-sight_current_pith
    delta_yaw=sight_target_dir[1]-sight_current_yaw
    print('delta_pitch:',delta_pitch)
    print('delta_yaw:',delta_yaw)

if __name__ == '__main__':
    main()
    # print(sin(30/180*pi))

    degree=atan(100/(-10))
    degree2=atan2(100/(-10))
    print(degree)
    print(degree2)
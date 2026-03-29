

# compute a continuous trajectory between 2 points for execution on ROS2
import json
import math

import numpy as np

from helper_functions import sample_line, dls, fold_offset, lock_joint_1, lock_joint_2, lock_joint_3
from planar3R_reliability_maps_proposed_method import ik_2r_single
results = []


L=[0.4454,0.3143,0.2553]
CA=[(-33.11 * np.pi / 180, 33.11 * np.pi / 180), (-68.11* np.pi / 180, 36.98 * np.pi / 180),(-102.29 * np.pi / 180, 107.04 * np.pi / 180)]

#p1 = (0.6015959713, 0.2279385242)#y+=0.4
#p2 = (0.7384040287, -0.1479385242)
p1 = (0.4015959713, -0.4279385242)#y+=0.4
p2 = (0.5384040287, -0.7479385242)

sample_number=40 # mid_way_points number along traj
points = sample_line(p1, p2, sample_number)
#random_lock_time = np.random.randint(1, sample_number+2)
#print(random_lock_time)
random_lock_time= 35#7,14,21,28,35,
random_lock_joint = np.random.randint(0, 3)
random_lock_joint=2
#q = np.array([10*np.pi/180.0,10*np.pi/180.0,10*np.pi/180.0]).T.reshape((3, 1))
#print(forward_kinematics_3R(q, L))



initial_config = [np.random.uniform(low, high) for (low, high) in CA]
base=(0,0)
new_L=[]
reference_index=0
true_index=0
reference_angle=0
locked_angle=0
success=0
for index, tp in enumerate(points) :
    print(tp)
    (x, y)=tp
    if index==random_lock_time:
        match random_lock_joint:
            case 0:
                locked_angle=initial_config[0]
                new_L,new_base=lock_joint_1(locked_angle,L)
                base =new_base
                reference_index=1
                true_index=0
                reference_angle=initial_config[1]
            case 1:
                locked_angle = initial_config[1]
                new_L,new_base=lock_joint_2(locked_angle,L)
                base = new_base
                reference_index = 2
                true_index=1
                reference_angle = initial_config[2]
            case 2:
                locked_angle=initial_config[2]
                new_L,new_base=lock_joint_3(locked_angle,L)
                base = new_base
                reference_index = 1
                true_index=2
                reference_angle = initial_config[0]
    if index>=random_lock_time:
        print("-----------------------")
        print(f"joint {true_index} is locked at angle {locked_angle / np.pi * 180.0}")
        print("-----------------------")
        try:
            sol1, sol2 = ik_2r_single(
                x, y,
                new_L[0], new_L[1],
                base=base
            )
            #x_t,y_t=forward_kinematics_2R([theta1, theta2],new_L,base)
            #print(x_t)
            #print(y_t)
        except ValueError as e:
            print(f"IK failed at index {index}: {e}")
            break  # quit the loop
        match random_lock_joint:
            case 0:
                 theta10,theta20=sol1
                 theta11,theta21=sol2
                 test_config1=[locked_angle,theta10-locked_angle,theta20]
                 test_config2 = [locked_angle, theta11 - locked_angle, theta21]
                 previous=initial_config
                 initial_config = test_config2
                 if math.sqrt(sum((a - b) ** 2 for a, b in zip(test_config1, previous)))<math.sqrt(sum((a - b) ** 2 for a, b in zip(test_config2, previous))):
                     initial_config=test_config1
                 print(initial_config[0] / np.pi * 180.0)
                 print(initial_config[1] / np.pi * 180.0)
                 print(initial_config[2] / np.pi * 180.0)
                 joint1 = float(initial_config[0])
                 joint4 = float(initial_config[1])
                 joint6 = float(initial_config[2])

                 # Append full 7-joint configuration
                 full_config = [
                     joint1,  # joint 1
                     90.0 * np.pi / 180.0,  # joint 2 fixed at 90 deg
                     90.0 * np.pi / 180.0,  # joint 3 fixed at 90 deg
                     joint4,  # joint 4
                     0.0,  # joint 5 fixed at 0 deg
                     joint6,  # joint 6
                     180.0 * (np.pi-1e-3) / 180.0  # joint 7 fixed at 180 deg
                 ]
                 results.append(full_config)

            case 1:
                 phi2 = fold_offset(L[0], L[1], locked_angle)
                 theta10, theta20 = sol1
                 theta11, theta21 = sol2
                 test_config1 = [theta10 - phi2, locked_angle, theta20 - locked_angle + phi2]
                 test_config2 = [theta11 - phi2, locked_angle, theta21 - locked_angle + phi2]
                 previous = initial_config
                 initial_config = test_config2
                 if math.sqrt(sum((a - b) ** 2 for a, b in zip(test_config1, previous))) < math.sqrt(
                         sum((a - b) ** 2 for a, b in zip(test_config2, previous))):
                     initial_config = test_config1

                 print(initial_config[0]/ np.pi * 180.0)
                 print(initial_config[1] / np.pi * 180.0)
                 print(initial_config[2] / np.pi * 180.0)
                 joint1 = float(initial_config[0])
                 joint4 = float(initial_config[1])
                 joint6 = float(initial_config[2])

                 # Append full 7-joint configuration
                 full_config = [
                     joint1,  # joint 1
                     90.0 * np.pi / 180.0,  # joint 2 fixed at 90 deg
                     90.0 * np.pi / 180.0,  # joint 3 fixed at 90 deg
                     joint4,  # joint 4
                     0.0,  # joint 5 fixed at 0 deg
                     joint6,  # joint 6
                     180.0 * (np.pi-1e-3)/ 180.0  # joint 7 fixed at 180 deg
                 ]
                 results.append(full_config)

            case 2:
                 phi3 = fold_offset(L[1], L[2], locked_angle)
                 theta10, theta20 = sol1
                 theta11, theta21 = sol2
                 test_config1 = [theta10, theta20 - phi3, locked_angle]
                 test_config2 = [theta11, theta21 - phi3, locked_angle]
                 previous = initial_config
                 initial_config = test_config2
                 if math.sqrt(sum((a - b) ** 2 for a, b in zip(test_config1, previous))) < math.sqrt(
                         sum((a - b) ** 2 for a, b in zip(test_config2, previous))):
                     initial_config = test_config1

                 print(initial_config[0] / np.pi * 180.0)
                 print(initial_config[1] / np.pi * 180.0)
                 print(initial_config[2] / np.pi * 180.0)
                 joint1 = float(initial_config[0])
                 joint4 = float(initial_config[1])
                 joint6 = float(initial_config[2])

                 # Append full 7-joint configuration
                 full_config = [
                     joint1,  # joint 1
                     90.0 * np.pi / 180.0,  # joint 2 fixed at 90 deg
                     90.0 * np.pi / 180.0,  # joint 3 fixed at 90 deg
                     joint4,  # joint 4
                     0.0,  # joint 5 fixed at 0 deg
                     joint6,  # joint 6
                     180.0 * (np.pi-1e-3) / 180.0  # joint 7 fixed at 180 deg
                 ]
                 results.append(full_config)
                 #print(f'computed 2R position:{forward_kinematics_2R([theta1, theta2], new_L, base)}')
                 #print(f'computed 3R position:{forward_kinematics_3R(np.array(initial_config), L)}')
                 #print(f'true position:{tp}')
        print("-----------------------")
        success+=1
    else:
        sol = dls(np.array([x, y]).reshape((2, 1)), initial_config,L)
        while not all(low <= s <= high for s, (low, high) in zip(sol, CA)) or sol == []:
            initial_config = [np.random.uniform(low, high) for (low, high) in CA]
            sol = dls(np.array([x, y]).reshape((2, 1)), initial_config,L)
        initial_config=sol
        joint1 = float(initial_config[0])
        joint4 = float(initial_config[1])
        joint6 = float(initial_config[2])

        # Append full 7-joint configuration
        full_config = [
            joint1,  # joint 1
            90.0 * np.pi / 180.0,  # joint 2 fixed at 90 deg
            90.0 * np.pi / 180.0,  # joint 3 fixed at 90 deg
            joint4,  # joint 4
            0.0,  # joint 5 fixed at 0 deg
            joint6,  # joint 6
            180.0 * (np.pi-1e-3) / 180.0  # joint 7 fixed at 180 deg
        ]
        results.append(full_config)
        #if not all(low <= initial_config <= high for initial_config, (low, high) in zip(initial_config, CA)):print("At least one angle is out of range")
        for i in sol:
            print(i/np.pi*180.0)
        #print(sol)
        print("-----------------------")
        success+=1
if success == 42: print('task complete!')

DT = 0.5  # seconds between trajectory points

traj = {
    "joint_names": ["joint_1","joint_2","joint_3","joint_4","joint_5","joint_6","joint_7"],
    "points": []
}

for i, q in enumerate(results):
    sec = int(i * DT)
    nanosec = int((i * DT - sec) * 1e9)
    traj["points"].append({
        "positions": [float(x) for x in q],
        "time_from_start": {"sec": sec, "nanosec": nanosec}
    })

# Compact JSON payload
payload = json.dumps(traj, separators=(",", ":"))

# Compose the final ROS2 command (single-line, paste-ready)
ros_cmd = f"ros2 topic pub --once /joint_trajectory_controller/joint_trajectory trajectory_msgs/JointTrajectory '{payload}'"

 #Save it to a file
with open("ros2_trajectory_command.txt", "w") as f:
    f.write(ros_cmd)

print(f"✅ Saved ready-to-run ROS2 command to ros2_trajectory_command.txt")
print("➡  Open it and paste the entire command into your terminal to execute.")

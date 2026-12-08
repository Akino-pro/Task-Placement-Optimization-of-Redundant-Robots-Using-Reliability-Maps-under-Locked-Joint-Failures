import time

import numpy as np
from tqdm import tqdm
from scipy.linalg import null_space
from roboticstoolbox import DHRobot, RevoluteDH
import matplotlib.pyplot as plt
from spatialmath import SE3

from helper_functions import (
    intersect_angle_ranges, joint_rotation_ranges, periodic_angle_intervals,
    projection_covers_joint_limits,
)
from helper_functions import normalize_and_map_colors, sorted_indices, union_ranges, set_axes_equal, draw_sphere

proposed_sample_num=18
equivalent_side_sample=np.sqrt(proposed_sample_num*2)/2
random_sample_number=int(4*np.pi*np.power(equivalent_side_sample,3)/3)  #4pi*r^3/3    spherical volume

# ssm searching constant
step_size = 0.01
terminate_threshold = 9.0 / 5.0 * step_size
ssm_finding_num = 20
max_ssm = 4

# joint reliabilities
r1 = 0.5
r2 = 0.6
r3 = 0.7
r4 = 0.8

#dh parameters
CA= [(-2.7230509924079875, 2.84972212872483), (-2.132810502846054, 2.6970761140212343), (-1.1631868666402352, 2.37425292660108), (-1.5582901644890255, 1.9793610749708577)]
alpha = [85 * np.pi / 180, -53 * np.pi / 180, -89 * np.pi / 180, 68 * np.pi / 180]
d = [-0.29, 0, 0.05, 1]
l = [0.5, 0.48, 0.76, 0.95]

def reliability_computation(r1, r2, r3, r4):
    reliability_list = [r2 * r3 * r4, r1 * r3 * r4, r1 * r2 * r4, r1 * r2 * r3,
                        r1 * r3 * r4 + r2 * r3 * r4 - r1 * r2 * r3 * r4,
                        r1 * r2 * r4 + r2 * r3 * r4 - r1 * r2 * r3 * r4,
                        r1 * r2 * r3 + r2 * r3 * r4 - r1 * r2 * r3 * r4,
                        r1 * r2 * r4 + r1 * r3 * r4 - r1 * r2 * r3 * r4,
                        r1 * r2 * r3 + r1 * r3 * r4 - r1 * r2 * r3 * r4,
                        r1 * r2 * r3 + r1 * r2 * r4 - r1 * r2 * r3 * r4,
                        r1 * r2 * r4 + r1 * r3 * r4 + r2 * r3 * r4 - 2 * r1 * r2 * r3 * r4,
                        r1 * r2 * r3 + r1 * r3 * r4 + r2 * r3 * r4 - 2 * r1 * r2 * r3 * r4,
                        r1 * r2 * r3 + r1 * r2 * r4 + r2 * r3 * r4 - 2 * r1 * r2 * r3 * r4,
                        r1 * r2 * r3 + r1 * r2 * r4 + r1 * r3 * r4 - 2 * r1 * r2 * r3 * r4,
                        r1 * r2 * r3 + r1 * r2 * r4 + r1 * r3 * r4 + r2 * r3 * r4 - 3 * r1 * r2 * r3 * r4]
    # reliability_list = [r1 * r2 * r4 + r1 * r3 * r4 + r2 * r3 * r4 - 2 * r1 * r2 * r3 * r4,
    #                    r1 * r2 * r3 + r1 * r3 * r4 + r2 * r3 * r4 - 2 * r1 * r2 * r3 * r4,
    #                    r1 * r2 * r3 + r1 * r2 * r4 + r2 * r3 * r4 - 2 * r1 * r2 * r3 * r4,
    #                    r1 * r2 * r3 + r1 * r2 * r4 + r1 * r3 * r4 - 2 * r1 * r2 * r3 * r4,
    #                    r1 * r2 * r3 + r1 * r2 * r4 + r1 * r3 * r4 + r2 * r3 * r4 - 3 * r1 * r2 * r3 * r4]
    conditional_reliability_list = []
    for p in reliability_list:
        conditional_reliability_list.append(
            p /
            (r1 * r2 * r3 + r1 * r2 * r4 + r1 * r3 * r4 + r2 * r3 * r4 - 3 * r1 * r2 * r3 * r4))
    return conditional_reliability_list


cr_list = reliability_computation(r1, r2, r3, r4)
print(cr_list)
print(sorted_indices(cr_list))


def convert_to_C_dot_A(CA):
    """Represent the artificial limits as periodic principal-angle intervals."""
    return [periodic_angle_intervals(lo, hi) for lo, hi in CA]


def convert_plot_to_voxel_matrix(ax, grid_size=100, plot_range=(-4, 4)):
    """
    Convert a Matplotlib 3D plot to a binary 3D matrix (voxel grid) by checking if each voxel
    overlaps with the plot data in ax.

    Parameters:
    ax : Matplotlib 3D axis object that contains the 3D plot data.
    grid_size : The size of the 3D grid (number of voxels along each axis), default is 100x100x100.
    plot_range : Tuple representing the range of the plot along each axis.

    Returns:
    voxel_matrix : A binary 3D matrix (voxel grid) representing the 3D plot in ax.
    """
    # Initialize an empty voxel matrix with the given size (0 for empty, 1 for filled)
    voxel_matrix = np.zeros((grid_size, grid_size, grid_size), dtype=np.uint8)

    # Define the resolution for each axis based on plot range and grid size
    plot_min, plot_max = plot_range
    voxel_resolution = (plot_max - plot_min) / grid_size

    # Generate the center coordinates for each voxel in the grid
    x_coords = np.linspace(plot_min, plot_max, grid_size) + voxel_resolution / 2
    y_coords = np.linspace(plot_min, plot_max, grid_size) + voxel_resolution / 2
    z_coords = np.linspace(plot_min, plot_max, grid_size) + voxel_resolution / 2

    # Check each voxel position to see if it intersects with plot elements in ax
    for i, x in enumerate(x_coords):
        for j, y in enumerate(y_coords):
            for k, z in enumerate(z_coords):
                # Check if the voxel at (x, y, z) overlaps with any of the plot elements
                # ax contains function can check if a point lies within plotted data (example only)
                # Note: for precise checks, you'd need to develop custom intersection logic
                point_in_plot = any(collection.contains_point([x, y, z]) for collection in ax.collections)

                # Update the voxel matrix
                if point_in_plot:
                    voxel_matrix[i, j, k] = 1

    return voxel_matrix
def measure_time(func):
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        print(f"Function '{func.__name__}' took {end - start:.4f} seconds")
        return result

    return wrapper
def stepwise_ssm(theta, n_j, x_target, previous_n_j, robot):
    x = robot.fkine(theta.flatten())
    x = np.array(x)[:3, 3].T.reshape((3, 1))
    delta_x_step = x_target - x
    J_step = robot.jacob0(theta.flatten())[:3, :]
    J_step_plus = np.linalg.pinv(J_step)
    corrected_delta_theta = np.dot(J_step_plus, delta_x_step)
    dq = n_j + corrected_delta_theta
    dq /= np.linalg.norm(dq)
    theta_next = theta + dq * step_size
    # x_next = robot.fkine(theta_next.flatten())
    # print(x_next - x_target)
    for i in range(len(theta_next)):
        theta_next[i] %= 2 * np.pi
        if theta_next[i] > np.pi: theta_next[i] -= 2 * np.pi
        if theta_next[i] < -np.pi: theta_next[i] += 2 * np.pi
    new_J = robot.jacob0(theta_next.flatten())[:3, :]
    new_n_j = null_space(new_J)
    m, n = np.shape(new_n_j)
    if n == 2:
        print('special case')
        n_j_1 = new_n_j[:, 0]
        n_j_2 = new_n_j[:, 1]
        if np.dot(n_j_1, previous_n_j) > np.dot(n_j_2, previous_n_j):
            new_n_j = n_j_1
        else:
            new_n_j = n_j_2
    a = np.array(new_n_j).reshape(-1)  # Converts 4x1 to 1D array
    a_prime = np.array(-new_n_j).reshape(-1)
    b = np.array(previous_n_j).reshape(-1)
    dot_product = np.dot(a, b)
    dot_product_prime = np.dot(a_prime, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    norm_a_prime = np.linalg.norm(a_prime)
    cos_theta = dot_product / (norm_a * norm_b)
    cos_theta_prime = dot_product_prime / (norm_a_prime * norm_b)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    cos_theta_prime = np.clip(cos_theta_prime, -1.0, 1.0)
    angle_rad = np.arccos(cos_theta)
    angle_rad_prime = np.arccos(cos_theta_prime)
    if np.abs(angle_rad) > np.abs(angle_rad_prime):
        new_n_j = -new_n_j

    return theta_next, new_n_j, n_j
def find_intersection_points(ssm_theta_list, C_dot_A):
    tof = False
    counter = 0
    ip_ranges = []
    isin_list = []
    for theta_index in range(len(ssm_theta_list)):
        theta = ssm_theta_list[theta_index]
        theta_flatten = theta.flatten()
        if all(any(r[0] <= v <= r[1] for r in ranges) for v, ranges in zip(theta_flatten, C_dot_A)):
            isin_list.append(theta_index)
            tof = True
            counter += 1
    ip_index_ranges = []
    if len(isin_list) != 0: ip_index_ranges = find_ranges(isin_list)

    for index_range in ip_index_ranges:
        local_min_theta1 = 100
        local_max_theta1 = -100
        for i in range(index_range[0], index_range[1] + 1):
            if ssm_theta_list[i][0][0] < local_min_theta1:
                local_min_theta1 = ssm_theta_list[i][0][0]
            if ssm_theta_list[i][0][0] > local_max_theta1:
                local_max_theta1 = ssm_theta_list[i][0][0]
        if np.abs(local_min_theta1 + np.pi) <= 1e-2: local_min_theta1 = -np.pi
        if np.abs(local_min_theta1 - np.pi) <= 1e-2: local_min_theta1 = np.pi
        if np.abs(local_max_theta1 + np.pi) <= 1e-2: local_max_theta1 = -np.pi
        if np.abs(local_max_theta1 - np.pi) <= 1e-2: local_max_theta1 = np.pi
        ip_ranges.append([local_min_theta1, local_max_theta1])
        # print([local_min_theta1, local_max_theta1])
    return union_ranges(ip_ranges), tof
def find_ranges(nums):
    # Sort the input list
    nums = sorted(set(nums))
    ranges = []
    start = nums[0]

    for i_fr in range(1, len(nums)):
        # If the current number is not consecutive
        if nums[i_fr] != nums[i_fr - 1] + 1:
            ranges.append([start, nums[i_fr - 1]])
            start = nums[i_fr]

    # Append the last range
    ranges.append([start, nums[-1]])
    return ranges
def extend_ranges(unioned_ranges):
    extended_ranges = []
    has_negative_pi_range = None
    has_positive_pi_range = None
    for tr in unioned_ranges:
        if tr[0] == -np.pi and tr[1] == np.pi:
            return [[- np.pi, np.pi]]
        elif tr[0] == -np.pi:
            has_negative_pi_range = tr[1]
        elif tr[1] == np.pi:
            has_positive_pi_range = tr[0]
        else:
            extended_ranges.append(tr)

    if has_negative_pi_range is not None and has_positive_pi_range is not None:
        extended_ranges.append([has_positive_pi_range - 2 * np.pi, has_negative_pi_range])
        extended_ranges.append([has_positive_pi_range, has_negative_pi_range + 2 * np.pi])
    elif has_negative_pi_range is not None:
        extended_ranges.append([-np.pi, has_negative_pi_range])
    elif has_positive_pi_range is not None:
        extended_ranges.append([has_positive_pi_range, np.pi])
    return extended_ranges
def find_critical_points(ssm_theta_list):
    thetas_cp_range = [[np.inf, -np.inf], [np.inf, -np.inf], [np.inf, -np.inf], [np.inf, -np.inf]]
    thetas_cp_sum = [[], [], [], []]
    if len(ssm_theta_list) == 1:
        return ([ssm_theta_list[0][0][0], ssm_theta_list[0][0][0]]
                    , [ssm_theta_list[0][1][0], ssm_theta_list[0][1][0]]
                    , [ssm_theta_list[0][2][0], ssm_theta_list[0][2][0]]
                    , [ssm_theta_list[0][3][0], ssm_theta_list[0][3][0]])
    if ssm_theta_list:
        thetas_cp_range[0] = [ssm_theta_list[0][0][0], ssm_theta_list[0][0][0]]
        thetas_cp_range[1] = [ssm_theta_list[0][1][0], ssm_theta_list[0][1][0]]
        thetas_cp_range[2] = [ssm_theta_list[0][2][0], ssm_theta_list[0][2][0]]
        thetas_cp_range[3] = [ssm_theta_list[0][3][0], ssm_theta_list[0][3][0]]
        previous_theta = ssm_theta_list[0]
        for theta_index in range(1, len(ssm_theta_list)):
            theta = ssm_theta_list[theta_index]
            for i in range(4):
                # if i==3: print(theta[i][0])
                if np.abs(theta[i][0] - previous_theta[i][0]) > 3:
                    if theta[i][0] > previous_theta[i][0]:
                        thetas_cp_sum[i].append([-np.pi, thetas_cp_range[i][1]])
                        thetas_cp_range[i] = [theta[i][0], np.pi]
                    else:
                        thetas_cp_sum[i].append([thetas_cp_range[i][0], np.pi])
                        thetas_cp_range[i] = [-np.pi, theta[i][0]]
                elif theta[i][0] < thetas_cp_range[i][0]:
                    thetas_cp_range[i][0] = theta[i][0]
                elif theta[i][0] > thetas_cp_range[i][1]:
                    thetas_cp_range[i][1] = theta[i][0]
            previous_theta = theta
    for j in range(4):
        thetas_cp_sum[j].append(thetas_cp_range[j])
        thetas_cp_sum[j] = union_ranges(thetas_cp_sum[j])
        # if j == 0: print(thetas_cp_sum[j])
    # print(thetas_cp_sum)
    return thetas_cp_sum
def find_single_intersection(ssm_theta_list, limits=None):
    ranges_by_joint = [periodic_angle_intervals(lo, hi) for lo, hi in (CA if limits is None else limits)]
    tof = False
    for theta_index in range(len(ssm_theta_list)):
        theta_flatten = ssm_theta_list[theta_index].flatten()
        if all(any(lo <= v <= hi for lo, hi in ranges)
               for v, ranges in zip(theta_flatten, ranges_by_joint)):
            tof = True

    return tof
def find_random_ssm(x_target, all_ssm_theta_list, robot, C_dot_A, limits=None):
    ssm_found = False
    q = np.array(np.random.uniform(low=-np.pi, high=np.pi, size=(4,))).T.reshape((4, 1))
    Tep = SE3(x_target)
    result = robot.ikine_LM(Tep, mask=[1, 1, 1, 0, 0, 0], q0=q)
    if not result.success: return result.success, [], [[], [], [], []], all_ssm_theta_list, ssm_found, False
    sol = result.q.T.reshape((4, 1))
    for configuration in all_ssm_theta_list:
        if np.linalg.norm(configuration - sol) <= terminate_threshold:
            # print('ssm already exists.')
            return True, [], [[], [], [], []], all_ssm_theta_list, ssm_found, False
    theta = sol
    theta_prime = theta.copy()

    J = robot.jacob0(theta.flatten())[:3, :]
    n_j = null_space(J)[:, 0].T.reshape((4, 1))
    old_n_j = n_j.copy()
    ssm_theta_list = [theta]
    num = 0
    threshold = 1
    lowest = step_size
    while True:
        num += 1
        if threshold <= terminate_threshold and num >= 4: break
        theta, new_n_j, old_n_j = stepwise_ssm(theta, n_j, x_target, old_n_j, robot)
        threshold = np.linalg.norm(theta - theta_prime)
        # print(threshold)
        if threshold < lowest: lowest = threshold

        if num == 100:
            # check if the searching has been guided to an searched smm in 100 steps.
            for configuration in all_ssm_theta_list:
                if np.linalg.norm(configuration - theta) <= terminate_threshold:
                    # print('ssm guided to wrong direction.')
                    return True, [], [[], [], [], []], all_ssm_theta_list, ssm_found, False
        n_j = new_n_j
        if num > 5000:
            print('stuck at a too small smm')
            theta_prime = theta
            num = 0
            ssm_theta_list = []
        ssm_theta_list.append(theta)

    """
    points = np.array(ssm_theta_list)

    plt.figure()
    plt.scatter(points[:, 0], points[:, 1], c='b', marker='o')

        # Set labels
    plt.xlabel('theta1')
    plt.ylabel('theta2')

        # Set plot limits for better visualization
    plt.xlim([-np.pi, np.pi])
    plt.ylim([-np.pi, np.pi])

    plt.show()

    plt.figure()
    plt.scatter(points[:, 1], points[:, 2], c='b', marker='o')

        # Set labels
    plt.xlabel('theta2')
    plt.ylabel('theta3')

        # Set plot limits for better visualization
    plt.xlim([-np.pi, np.pi])
    plt.ylim([-np.pi, np.pi])

    plt.show()

    plt.figure()
    plt.scatter(points[:, 2], points[:, 3], c='b', marker='o')

        # Set labels
    plt.xlabel('theta3')
    plt.ylabel('theta4')

        # Set plot limits for better visualization
    plt.xlim([-np.pi, np.pi])
    plt.ylim([-np.pi, np.pi])

    plt.show()

    plt.figure()
    plt.scatter(points[:, 3], points[:, 0], c='b', marker='o')

        # Set labels
    plt.xlabel('theta4')
    plt.ylabel('theta1')

        # Set plot limits for better visualization
    plt.xlim([-np.pi, np.pi])
    plt.ylim([-np.pi, np.pi])

    plt.show()
    """

    all_ssm_theta_list.extend(ssm_theta_list)
    # print(f'found a new ssm with {num} points.')
    ssm_found = True

    # Close the traced loop before extracting all intervals.
    ssm_theta_list.append(ssm_theta_list[0])
    ip_ranges, tof = find_intersection_points(ssm_theta_list, C_dot_A)
    cp_ranges = find_critical_points(ssm_theta_list)
    single_intersection_tf = find_single_intersection(ssm_theta_list, limits)
    return True, ip_ranges, cp_ranges, all_ssm_theta_list, ssm_found, single_intersection_tf
def compute_beta_range(x, y, z, robot, C_dot_A, CA):
    target_x = np.array([x, y, z]).T.reshape((3, 1))
    all_theta = []
    beta0_ranges = []
    theta1_ranges = []
    theta2_ranges = []
    theta3_ranges = []
    theta4_ranges = []
    find_count = 0
    ssm_found = 0
    while find_count < ssm_finding_num and ssm_found < max_ssm:
        ik, iprs, cp_ranges, all_theta, ssm_found_tf, _ = find_random_ssm(
            target_x, all_theta, robot, C_dot_A, limits=CA)
        if not ik and not ssm_found:
            break
        find_count += 1
        if not ik:
            continue
        iprs = extend_ranges(iprs)
        for intersection_range in iprs:
            beta0_lm = CA[0][0] - intersection_range[1]
            beta0_um = CA[0][1] - intersection_range[0]
            beta0_ranges.extend(periodic_angle_intervals(beta0_lm, beta0_um))
        if ssm_found_tf:  ssm_found += 1; find_count = 0
        for cp_range in cp_ranges[0]:
            if cp_range[0] > -np.inf: theta1_ranges.append(cp_range)
        for cp_range in cp_ranges[1]:
            if cp_range[0] > -np.inf: theta2_ranges.append(cp_range)
        for cp_range in cp_ranges[2]:
            if cp_range[0] > -np.inf: theta3_ranges.append(cp_range)
        for cp_range in cp_ranges[3]:
            if cp_range[0] > -np.inf: theta4_ranges.append(cp_range)

    other_joints_covered = all(
        projection_covers_joint_limits(projection, limits)
        for projection, limits in zip((theta2_ranges, theta3_ranges, theta4_ranges), CA[1:])
    )
    if not other_joints_covered:
        return []
    return intersect_angle_ranges(union_ranges(beta0_ranges), joint_rotation_ranges(theta1_ranges, CA[0]))


def compute_reliable_beta_range(x, y, z, robot, C_dot_A, CA, all_reliable_beta_ranges):
    target_x = np.array([x, y, z]).T.reshape((3, 1))
    all_theta = []
    beta0_ranges = []
    theta1_ranges = []
    theta2_ranges = []
    theta3_ranges = []
    theta4_ranges = []
    find_count = 0
    ssm_found = 0
    single_intersection_tf_all = False
    while find_count < ssm_finding_num and ssm_found < max_ssm:
        ik, iprs, cp_ranges, all_theta, ssm_found_tf, single_intersection_tf = find_random_ssm(
            target_x, all_theta, robot, C_dot_A, limits=CA)
        single_intersection_tf_all = single_intersection_tf_all or single_intersection_tf
        if not ik and not ssm_found:
            break
        find_count += 1
        if not ik:
            continue
        iprs = extend_ranges(iprs)
        for intersection_range in iprs:
            beta0_lm = CA[0][0] - intersection_range[1]
            beta0_um = CA[0][1] - intersection_range[0]
            beta0_ranges.extend(periodic_angle_intervals(beta0_lm, beta0_um))
        if ssm_found_tf:  ssm_found += 1; find_count = 0
        for cp_range in cp_ranges[0]:
            if cp_range[0] > -np.inf: theta1_ranges.append(cp_range)
        for cp_range in cp_ranges[1]:
            if cp_range[0] > -np.inf: theta2_ranges.append(cp_range)
        for cp_range in cp_ranges[2]:
            if cp_range[0] > -np.inf: theta3_ranges.append(cp_range)
        for cp_range in cp_ranges[3]:
            if cp_range[0] > -np.inf: theta4_ranges.append(cp_range)

    nominal = union_ranges(beta0_ranges)
    j1_shifts = joint_rotation_ranges(theta1_ranges, CA[0])
    j1 = any(lo <= 0 <= hi for lo, hi in j1_shifts)
    j2 = projection_covers_joint_limits(theta2_ranges, CA[1])
    j3 = projection_covers_joint_limits(theta3_ranges, CA[2])
    j4 = projection_covers_joint_limits(theta4_ranges, CA[3])
    j1_ranges = intersect_angle_ranges(nominal, j1_shifts)
    reliable_beta_ranges = [
        j1_ranges,
        nominal if j2 else [],
        nominal if j3 else [],
        nominal if j4 else [],
        j1_ranges if j2 else [],
        j1_ranges if j3 else [],
        j1_ranges if j4 else [],
        nominal if j2 and j3 else [],
        nominal if j2 and j4 else [],
        nominal if j3 and j4 else [],
        j1_ranges if j2 and j3 else [],
        j1_ranges if j2 and j4 else [],
        j1_ranges if j3 and j4 else [],
        nominal if j2 and j3 and j4 else [],
        j1_ranges if j2 and j3 and j4 else [],
        nominal,
    ]
    reference = (
        j1, j2, j3, j4, j1 and j2, j1 and j3, j1 and j4, j2 and j3,
        j2 and j4, j3 and j4, j1 and j2 and j3, j1 and j2 and j4,
        j1 and j3 and j4, j2 and j3 and j4, j1 and j2 and j3 and j4, True,
    )
    F_list = [single_intersection_tf_all and covers for covers in reference]
    for slot, ranges in zip(all_reliable_beta_ranges, reliable_beta_ranges):
        slot.append(ranges)
    return all_reliable_beta_ranges, F_list


# reliability
# @measure_time
def ssm_estimation(grid_sample_num, d, alpha, l, CA):
    C_dot_A = CA.copy()
    C_dot_A[0] = (-np.pi, np.pi)
    C_dot_A = convert_to_C_dot_A(C_dot_A)
    robot = DHRobot(
        [
            RevoluteDH(d=d[0], alpha=alpha[0], a=l[0], qlim=CA[0]),
            RevoluteDH(d=d[1], alpha=alpha[1], a=l[1], qlim=CA[1]),
            RevoluteDH(d=d[2], alpha=alpha[2], a=l[2], qlim=CA[2]),
            RevoluteDH(d=d[3], alpha=alpha[3], a=l[3], qlim=CA[3]),
        ], name="spatial 4R")

    max_length = 0
    for i in range(4):
        max_length += np.sqrt(np.power(d[i], 2) + np.power(l[i], 2))
    print(max_length)



    N = random_sample_number

    def sample_in_sphere(n, r, seed=None):
        rng = np.random.default_rng(seed)
        out = np.empty((n, 3), dtype=float)
        filled = 0
        r2 = r * r
        batch = max(4096, int(n * 1.2))

        while filled < n:
            pts = rng.uniform(-r, r, size=(batch, 3))  # totally random x,y,z in cube
            in_sphere = np.einsum('ij,ij->i', pts, pts) <= r2  # keep those inside sphere
            kept = pts[in_sphere]
            take = min(kept.shape[0], n - filled)
            if take:
                out[filled:filled + take] = kept[:take]
                filled += take
            if kept.shape[0] < batch // 4 and batch < 1_000_000:
                batch *= 2
        return out

    # 1) sample exactly 17,256 points inside the sphere
    points = sample_in_sphere(N, max_length, seed=None)  # set seed=int if you want reproducibility
    x_c, y_c, z_c = points.T

    # 2) mask for the four octants to EXCLUDE (your ranges)
    cut4 = ((x_c >= 0) & (y_c >= 0) & (z_c >= 0)) | \
           ((x_c <= 0) & (y_c >= 0) & (z_c <= 0)) | \
           ((x_c <= 0) & (y_c <= 0) & (z_c >= 0)) | \
           ((x_c <= 0) & (y_c >= 0) & (z_c >= 0))

    # 3) valid points are NOT in those ranges
    valid_mask = ~cut4
    grid_centers = points[valid_mask]
    side_length=max_length / equivalent_side_sample

    print("Sampled inside sphere:", N)
    print("Final number of valid points:", grid_centers.shape[0])


    all_reliable_beta_ranges = [[] for _ in range(16)]

    indices = sorted_indices(cr_list)
    cr_list.append(
        r1 * r2 * r3 * r4 / (r1 * r2 * r3 + r1 * r2 * r4 + r1 * r3 * r4 + r2 * r3 * r4 - 3 * r1 * r2 * r3 * r4))
    color_list, sm = normalize_and_map_colors(cr_list)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')


    start = time.perf_counter()

    for i, center in tqdm(enumerate(grid_centers), total=len(grid_centers), desc="Processing grid centers"):
        all_reliable_beta_ranges, F_list = compute_reliable_beta_range(
            center[0], center[1], center[2], robot, C_dot_A, CA, all_reliable_beta_ranges
        )

        last_true = None

        if F_list[-1]:
            last_true = -1
        for you in indices:  # indices is ascending
            if F_list[you]:
                last_true = you

        if last_true is not None:
            color = color_list[last_true]
            draw_sphere(ax, center, side_length, color) #random

    end = time.perf_counter()
    print(f"Loop took {end - start:.6f} seconds")

    with open("my_list.txt", "w") as file:
        file.write(str(all_reliable_beta_ranges))

    R = max_length
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_zlim(-R, R)
    set_axes_equal(ax)

    ax.set_box_aspect([1, 1, 1])  # forces equal aspect

    axis_length = max_length * 1.2  # extend beyond the shape for visibility
    ax.quiver(0, 0, 0, axis_length, 0, 0, color='k', arrow_length_ratio=0.1, linewidth=1.5)  # X-axis
    ax.quiver(0, 0, 0, 0, axis_length, 0, color='k', arrow_length_ratio=0.1, linewidth=1.5)  # Y-axis
    ax.quiver(0, 0, 0, 0, 0, axis_length, color='k', arrow_length_ratio=0.1, linewidth=1.5)  # Z-axis

    # Add axis labels near arrow tips
    ax.text(axis_length, 0, 0, r"$x$", fontsize=14, color='k')
    ax.text(0, axis_length, 0, r"$y$", fontsize=14, color='k')
    ax.text(0, 0, axis_length, r"$z$", fontsize=14, color='k')

    ax.set_xlabel("x", fontsize=25)
    ax.set_ylabel("y", fontsize=25)
    ax.set_zlabel("z", fontsize=25)
    tick_positions = [-3,-2, -1, 0, 1, 2,3]
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_zticks(tick_positions)
    ax.tick_params(axis='x', labelsize=18)  # Increase font size for X-axis ticks
    ax.tick_params(axis='y', labelsize=18)
    ax.tick_params(axis='z', labelsize=18)
    ax.view_init(elev=35, azim=146, roll=-111)
    plt.show()


ap = ssm_estimation(proposed_sample_num, d, alpha, l, CA)
print(ap)


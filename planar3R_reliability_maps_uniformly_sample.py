import json
import time

import numpy as np
from matplotlib.patches import Rectangle
from scipy.linalg import null_space
import matplotlib.pyplot as plt

from helper_functions import normalize_and_map_colors, sorted_indices, reliability_computation, forward_kinematics_3R, Jacobian_3R, union_ranges

step_size = 0.01
# terminate_threshold = step_size / 2.0
terminate_threshold = 9.0 / 5.0 * step_size
ssm_finding_num = 20
max_ssm = 2
proposed_sample_num= 32

#joint reliabilities
r1 = 0.9
r2 = 0.9
r3 = 0.5



L = [1, 1, 1]
CA = [[-3.10567309825358, 3.10567309825358], [-2.2823870365553507, 2.723116465162326],
      [-0.38499180251357207, 0.49457526971108656]]

print(np.sum(L))

C_dot_A = CA.copy()
C_dot_A[0] = (-np.pi, np.pi)



cr_list = reliability_computation(r1, r2, r3)
print(cr_list)
indices = sorted_indices(cr_list)
cr_list.append(r1 * r2 * r3 / (r1 * r2 + r1 * r3 + r2 * r3 - 2 * r1 * r2 * r3))
print(cr_list)
print(indices)



def stepwise_ssm(theta, n_j, x_target, previous_n_j):
    a = np.array(n_j).reshape(-1)  # Converts 3x1 to 1D array
    b = np.array(previous_n_j).reshape(-1)
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    cos_theta = dot_product / (norm_a * norm_b)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    angle_rad = np.arccos(cos_theta)
    if np.abs(angle_rad) > np.pi / 2:
        n_j = -n_j

    x = forward_kinematics_3R(theta, L)
    delta_x_step = x_target - x
    J_step = Jacobian_3R(theta, L)
    J_step_plus = np.linalg.pinv(J_step)
    corrected_delta_theta = np.dot(J_step_plus, delta_x_step)
    dq = n_j + corrected_delta_theta
    dq /= np.linalg.norm(dq)
    theta_next = theta + step_size * dq
    for i in range(len(theta_next)):
        theta_next[i] %= 2 * np.pi
        if theta_next[i] > np.pi: theta_next[i] -= 2 * np.pi
        if theta_next[i] < -np.pi: theta_next[i] += 2 * np.pi
    new_J = Jacobian_3R(theta_next, L)

    new_n_j = null_space(new_J)
    return theta_next, new_n_j, n_j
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
def extend_ranges(union_ranges):
    extended_ranges = []
    has_negative_pi_range = None
    has_positive_pi_range = None
    for tr in union_ranges:
        if tr[0] == -np.pi and tr[1] == np.pi:
            return [[-np.pi,
                     np.pi]]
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
def find_intersection_points(ssm_theta_list):
    tof = False
    counter = 0
    ip_ranges = []
    isin_list = []
    for theta_index in range(len(ssm_theta_list)):
        theta = ssm_theta_list[theta_index]
        theta_flatten = theta.flatten()
        if all(r[0] <= v <= r[1] for v, r in zip(theta_flatten, C_dot_A)):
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
        if np.abs(local_min_theta1 + np.pi) <= 1e-3: local_min_theta1 = -np.pi
        if np.abs(local_min_theta1 - np.pi) <= 1e-3: local_min_theta1 = np.pi
        if np.abs(local_max_theta1 + np.pi) <= 1e-3: local_max_theta1 = -np.pi
        if np.abs(local_max_theta1 - np.pi) <= 1e-3: local_max_theta1 = np.pi
        ip_ranges.append([local_min_theta1, local_max_theta1])
    return ip_ranges, tof
def find_critical_points(ssm_theta_list):
    thetas_cp_range = [[np.inf, -np.inf], [np.inf, -np.inf], [np.inf, -np.inf]]
    thetas_cp_sum = [[], [], []]
    if len(ssm_theta_list) == 1:
        return ([ssm_theta_list[0][0][0], ssm_theta_list[0][0][0]]
                    , [ssm_theta_list[0][1][0], ssm_theta_list[0][1][0]]
                    , [ssm_theta_list[0][2][0], ssm_theta_list[0][2][0]])
    if ssm_theta_list:
        thetas_cp_range[0] = [ssm_theta_list[0][0][0], ssm_theta_list[0][0][0]]
        thetas_cp_range[1] = [ssm_theta_list[0][1][0], ssm_theta_list[0][1][0]]
        thetas_cp_range[2] = [ssm_theta_list[0][2][0], ssm_theta_list[0][2][0]]
        previous_theta = ssm_theta_list[0]
        for theta_index in range(1, len(ssm_theta_list)):
            theta = ssm_theta_list[theta_index]
            for i in range(3):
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
    for j in range(3):
        thetas_cp_sum[j].append(thetas_cp_range[j])
        # thetas_cp_sum[j] = union_ranges(thetas_cp_sum[j])
    return thetas_cp_sum
def find_single_intersection(ssm_theta_list):
    tof = False
    for theta_index in range(len(ssm_theta_list)):
        theta_flatten = ssm_theta_list[theta_index].flatten()
        if all(r[0] <= v <= r[1] for v, r in zip(theta_flatten, CA)):
            tof = True

    return tof
def find_random_ssm(x_target, all_ssm_theta_list):
    ssm_found = False
    q = np.array(np.random.uniform(low=-np.pi, high=np.pi, size=(3,))).T.reshape((3, 1))
    step_num = 0
    error_threshold = 1e-6
    error = 10
    ik = False
    while error > error_threshold:
        x_current = forward_kinematics_3R(q, L)
        delta_x = x_target - x_current
        error = np.linalg.norm(x_target - x_current)
        J = Jacobian_3R(q, L)
        J_plus = np.linalg.pinv(J)
        # correction = np.dot(J_plus, delta_x)
        correction = J.T @ np.linalg.inv(J @ J.T + 0.5 ** 2 * np.eye(2)) @ delta_x
        if np.linalg.norm(correction) <= 1e-9: return ik, [], [[], [], [], []], all_ssm_theta_list, ssm_found, False
        q = q + 0.1 * correction
        # correction=J.T @ np.linalg.inv(J @ J.T + 0.5**2 * np.eye(2)) @ delta_x
        # q = q + 0.1 * correction
        for i in range(len(q)):
            q[i] %= 2 * np.pi
            if q[i] > np.pi: q[i] -= 2 * np.pi
            if q[i] < -np.pi: q[i] += 2 * np.pi
        # iof, q = artificial_inverse_kinematics(q, x_target)
        # if not iof: return [], [[], [], [], []], all_ssm_theta_list, ssm_found
        step_num += 1
        # if step_num == 10000:
        #    print('IK failed or given position out of workspace')
        #    return [], [[], [], [], []], all_ssm_theta_list, ssm_found
        previous_x = x_current
        x_current = forward_kinematics_3R(q, L)
        consecutive_delta_x = np.linalg.norm(previous_x - x_current)
        if consecutive_delta_x < 1e-8:
            return ik, [], [[], [], [], []], all_ssm_theta_list, ssm_found, False
    ik = True
    sol = q

    for configuration in all_ssm_theta_list:
        if np.linalg.norm(configuration - sol) <= terminate_threshold:
            # print('ssm already exists.')
            return ik, [], [[], [], []], all_ssm_theta_list, ssm_found, False
    theta = sol
    theta_prime = theta.copy()

    J = Jacobian_3R(theta, L)
    n_j = null_space(J)
    old_n_j = n_j.copy()
    ssm_theta_list = [theta]
    num = 0
    threshold = 1
    lowest = step_size
    highest_delta_theta = -1000.0
    while True:
        if threshold <= terminate_threshold and num > 4: break
        old_theta = theta.copy()
        theta, new_n_j, old_n_j = stepwise_ssm(theta, n_j, x_target, old_n_j)
        threshold = np.linalg.norm(theta - theta_prime)
        d_theta = np.linalg.norm(theta - old_theta)
        if threshold < lowest: lowest = threshold
        if d_theta > highest_delta_theta: highest_delta_theta = d_theta
        if num == 100 and highest_delta_theta > 2 * step_size:
            # check if the searching has been guided to an searched smm in 100 steps.
            for configuration in all_ssm_theta_list:
                if np.linalg.norm(configuration - theta) <= terminate_threshold:
                    print('ssm guided to wrong direction.')
                    return ik, [], [[], [], []], all_ssm_theta_list, ssm_found, False
        n_j = new_n_j
        if num == 15000 and lowest > terminate_threshold:
            print('if you see this printed, then there are still spaces for efficiency improvement.')
            print('-------------------------------------------------------------------------------.')
            print('jump to another ssm for unknown reason, reassign starting point')
            theta_prime = theta
            for configuration in all_ssm_theta_list:
                if np.linalg.norm(configuration - theta) <= terminate_threshold:
                    # print('ssm already exists.')
                    return ik, [], [[], [], []], all_ssm_theta_list, ssm_found, False
            ssm_theta_list = [theta]
            num = -1
        num += 1
        ssm_theta_list.append(theta)
    all_ssm_theta_list.extend(ssm_theta_list)
    if x_target[0] == 1.96875 and x_target[1] == 0:
        list_of_lists = [arr.flatten().tolist() for arr in ssm_theta_list]  # Convert np.array to list
        with open('plot_list.txt', 'w') as file:
            json.dump(list_of_lists, file, indent=4)
    # print(f'found a new ssm with {num} points.')
    ssm_found = True

    # ip_ranges=[]
    # Close the traced loop before extracting all intervals.
    ssm_theta_list.append(ssm_theta_list[0])
    ip_ranges, tof = find_intersection_points(ssm_theta_list)
    single_intersection_tf = find_single_intersection(ssm_theta_list)
    # ip_ranges = union_ranges(ip_ranges)
    cp_ranges = find_critical_points(ssm_theta_list)
    # print(min_theta1, max_theta1)
    return ik, ip_ranges, cp_ranges, all_ssm_theta_list, ssm_found, single_intersection_tf
def compute_beta_range(x, y):
    F_list = [False] * (8)
    target_x = np.array([x, y]).T.reshape((2, 1))
    all_smm_beta_range = []
    reliable_beta_ranges = [[], [], [], [], [], [], [],
                            []]  # the last element for prefailure workspace(task space projection of artificial joint limits)
    all_theta = []
    beta0_ranges = []
    theta1_ranges = []
    theta2_ranges = []
    theta3_ranges = []
    find_count = 0
    ssm_found = 0
    single_intersection_tf_all = False
    while find_count < ssm_finding_num and ssm_found < max_ssm:
        ik, iprs, cp_ranges, all_theta, ssm_found_tf, single_intersection_tf = find_random_ssm(
            target_x, all_theta)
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
            # print(beta0_lm)
            # print(beta0_um)
            if beta0_um - beta0_lm >= 2 * np.pi:
                beta0_ranges.append([-np.pi, np.pi])
            elif beta0_lm < -np.pi:
                beta0_ranges.append([beta0_lm + 2 * np.pi, np.pi])
                beta0_ranges.append([-np.pi, beta0_um])
            elif beta0_um > np.pi:
                beta0_ranges.append([-np.pi, beta0_um - 2 * np.pi])
                beta0_ranges.append([beta0_lm, np.pi])
            else:
                beta0_ranges.append([beta0_lm, beta0_um])

        if ssm_found_tf:  ssm_found += 1; find_count = 0

        for cp_range in cp_ranges[0]:
            if cp_range[0] > -np.inf:
                theta1_ranges.append(cp_range)

        for cp_range in cp_ranges[1]:
            if cp_range[0] > -np.inf:
                theta2_ranges.append(cp_range)

        for cp_range in cp_ranges[2]:
            if cp_range[0] > -np.inf:
                theta3_ranges.append(cp_range)

    theta1_ranges_union = union_ranges(theta1_ranges)
    theta2_ranges_union = union_ranges(theta2_ranges)
    theta3_ranges_union = union_ranges(theta3_ranges)

    ion1 = False
    min_beta1 = 0
    max_beta1 = 0
    theta1_ranges_union = extend_ranges(theta1_ranges_union)
    for tr in theta1_ranges_union:
        if CA[0][0] >= tr[0] and CA[0][1] <= tr[1]:
            ion1 = True
            min_beta1 = CA[0][1] - tr[1]
            max_beta1 = CA[0][0] - tr[0]
            if (max_beta1 - min_beta1 >= 2 * np.pi) or (tr[0] == -np.pi and tr[1] == np.pi):
                max_beta1 = np.pi
                min_beta1 = -np.pi
    ion2 = False
    has_negative_pi_range = None
    has_positive_pi_range = None
    for tr in theta2_ranges_union:
        if tr[0] == -np.pi:
            has_negative_pi_range = tr[1]
        if tr[1] == np.pi:
            has_positive_pi_range = tr[0]
        if CA[1][0] >= tr[0] and CA[1][1] <= tr[1]:
            ion2 = True
    if CA[1][0] < -np.pi:
        if has_negative_pi_range is not None and has_positive_pi_range is not None:
            if CA[1][1] <= has_negative_pi_range and CA[1][0] + 2 * np.pi >= has_positive_pi_range:
                ion2 = True
    if CA[1][1] > np.pi:
        if has_negative_pi_range is not None and has_positive_pi_range is not None:
            if CA[1][1] - 2 * np.pi <= has_negative_pi_range and CA[1][0] >= has_positive_pi_range:
                ion2 = True
    min_beta2 = -np.pi
    max_beta2 = np.pi

    ion3 = False
    has_negative_pi_range = None
    has_positive_pi_range = None
    for tr in theta3_ranges_union:
        if tr[0] == -np.pi:
            has_negative_pi_range = tr[1]
        if tr[1] == np.pi:
            has_positive_pi_range = tr[0]
        if CA[2][0] >= tr[0] and CA[2][1] <= tr[1]:
            ion3 = True
    if CA[2][0] < -np.pi:
        if has_negative_pi_range is not None and has_positive_pi_range is not None:
            if CA[2][1] <= has_negative_pi_range and CA[2][0] + 2 * np.pi >= has_positive_pi_range:
                ion3 = True
    if CA[2][1] > np.pi:
        if has_negative_pi_range is not None and has_positive_pi_range is not None:
            if CA[2][1] - 2 * np.pi <= has_negative_pi_range and CA[2][0] >= has_positive_pi_range:
                ion3 = True
    min_beta3 = -np.pi
    max_beta3 = np.pi

    for index in range(len(beta0_ranges)):
        reliable_beta_ranges[-1].append(beta0_ranges[index])  # prefailure workspace
        min_beta0, max_beta0 = beta0_ranges[index][0], beta0_ranges[index][1]

        if single_intersection_tf_all: F_list[-1] = True
        if ion1:
            if single_intersection_tf_all: F_list[0] = True
            min_beta_f_1 = max(min_beta0, min_beta1)
            max_beta_f_1 = min(max_beta0, max_beta1)
            if min_beta_f_1 <= max_beta_f_1:
                reliable_beta_ranges[0].append([min_beta_f_1, max_beta_f_1])
        if ion2:
            if single_intersection_tf_all: F_list[1] = True
            min_beta_f_2 = max(min_beta0, min_beta2)
            max_beta_f_2 = min(max_beta0, max_beta2)
            if min_beta_f_2 <= max_beta_f_2:
                reliable_beta_ranges[1].append([min_beta_f_2, max_beta_f_2])
        if ion3:
            if single_intersection_tf_all: F_list[2] = True
            min_beta_f_3 = max(min_beta0, min_beta3)
            max_beta_f_3 = min(max_beta0, max_beta3)
            if min_beta_f_3 <= max_beta_f_3:
                reliable_beta_ranges[2].append([min_beta_f_3, max_beta_f_3])
        if ion1 and ion2:
            if single_intersection_tf_all: F_list[3] = True
            min_beta_f_12 = max(min_beta0, min_beta1, min_beta2)
            max_beta_f_12 = min(max_beta0, max_beta1, max_beta2)
            if min_beta_f_12 <= max_beta_f_12:
                reliable_beta_ranges[3].append([min_beta_f_12, max_beta_f_12])
        if ion1 and ion3:
            if single_intersection_tf_all: F_list[4] = True
            min_beta_f_13 = max(min_beta0, min_beta1, min_beta3)
            max_beta_f_13 = min(max_beta0, max_beta1, max_beta3)
            if min_beta_f_13 <= max_beta_f_13:
                reliable_beta_ranges[4].append([min_beta_f_13, max_beta_f_13])
        if ion2 and ion3:
            if single_intersection_tf_all: F_list[5] = True
            min_beta_f_23 = max(min_beta0, min_beta2, min_beta3)
            max_beta_f_23 = min(max_beta0, max_beta2, max_beta3)
            if min_beta_f_23 <= max_beta_f_23:
                reliable_beta_ranges[5].append([min_beta_f_23, max_beta_f_23])
        if ion1 and ion2 and ion3:
            if single_intersection_tf_all: F_list[6] = True
            min_beta_f_ftw = max(min_beta0, min_beta1, min_beta2, min_beta3)
            max_beta_f_ftw = min(max_beta0, max_beta1, max_beta2, max_beta3)

            if min_beta_f_ftw <= max_beta_f_ftw:
                all_smm_beta_range.append([min_beta_f_ftw, max_beta_f_ftw])
                reliable_beta_ranges[6].append([min_beta_f_ftw, max_beta_f_ftw])

    for rbr_index in range(len(reliable_beta_ranges)):
        reliable_beta_ranges[rbr_index] = union_ranges(reliable_beta_ranges[rbr_index])
    return union_ranges(all_smm_beta_range), reliable_beta_ranges, F_list

def main_function():

    cr_list.append(0)
    color_list, sm = normalize_and_map_colors(cr_list)

    workspace_radius = np.sum(L)
    d = workspace_radius / proposed_sample_num
    edges = np.arange(-workspace_radius, workspace_radius + 1e-6, d)
    n_cells = edges.size - 1             # cells per axis
    centers = np.linspace(-workspace_radius + d/2, workspace_radius - d/2, n_cells)
    x_c, y_c = np.meshgrid(centers, centers)
    mask = x_c**2 + y_c**2 <= workspace_radius ** 2
    x_values=x_c[mask]
    y_values=y_c[mask]
    points = np.column_stack((x_values, y_values))
    print(len(points))

    fig, ax = plt.subplots(figsize=(6, 6))

    start = time.perf_counter()
    for i in range(len(points)):
        point = points[i]
        x, y = point

        print(point)
        beta_ranges, reliable_beta_ranges, F_list = compute_beta_range(x, y)  # Get multiple beta ranges

        level = 0
        for b_r_index in indices:
            level += 1
            b_r = reliable_beta_ranges[b_r_index]

            color = color_list[b_r_index]

            f_to = F_list[b_r_index]
            if f_to:

                rect = Rectangle(
                    (x - d / 2, y - d / 2),
                    d, d,
                    facecolor=color,
                    edgecolor='none',
                    zorder=b_r_index + 1,
                    linewidth=0,
                    alpha=1.0
                )
                ax.add_patch(rect)

        f_to=F_list[-1]
        color = color_list[-2]
        if f_to:
            rect = Rectangle(
                    (x - d / 2, y - d / 2),
                    d, d,
                    facecolor=color,
                    edgecolor='none',
                    zorder=0,
                    linewidth=0,
                    alpha=1.0
                )
            ax.add_patch(rect)


    # draw grid lines
    for e in edges:
        ax.plot([edges[0], edges[-1]], [e, e], linewidth=1, alpha=1,zorder=8)  # horizontal
        ax.plot([e, e], [edges[0], edges[-1]], linewidth=1, alpha=1,zorder=8)  # vertical

    # plot kept centers in black
    ax.scatter(points[:, 0], points[:, 1], s=8, color='black', zorder=8)

    end = time.perf_counter()
    print(f"Loop took {end - start:.6f} seconds")

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(-workspace_radius, workspace_radius)
    ax.set_ylim(-workspace_radius, workspace_radius)
    ax.set_xlabel("x", fontsize=25)
    ax.set_ylabel("y", fontsize=25)
    tick_positions = [-workspace_radius / 3.0 * 2.0, -workspace_radius / 3.0, 0,
                      workspace_radius / 3.0, workspace_radius / 3.0 * 2.0]
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.tick_params(axis='x', labelsize=18)  # Increase font size for X-axis ticks
    ax.tick_params(axis='y', labelsize=18)  # Increase font size for Y-axis ticks
    plt.tight_layout()
    plt.show()
main_function()




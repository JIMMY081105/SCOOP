import numpy as np
from scipy import interpolate
from sympy import false
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D



# 从初始的几个点的wp，给插补到40个点的
def interpolate_traj(wps,traj_n=40, offset=[0,0,0,0], dim=4):
    #create spline function
    f, u = interpolate.splprep([wps[:,0],wps[:,1],wps[:,2]], s=0)
    xint,yint,zint= interpolate.splev(np.linspace(0, 1, traj_n), f)

    tck,u = interpolate.splprep([np.linspace(0,1,len(wps[:,3])), wps[:,3]])
    velint_x, velint = interpolate.splev(np.linspace(0, 1, traj_n), tck)
    if dim ==4:
        traj = np.stack([xint,yint,zint,velint],axis=1)+offset
    elif dim ==5:
        tck, u = interpolate.splprep([np.linspace(0, 1, len(wps[:, 4])), wps[:, 4]])
        stfint_x, stfint = interpolate.splev(np.linspace(0, 1, traj_n), tck)
        traj = np.stack([xint, yint, zint, velint,stfint], axis=1)

    return traj


# 是把traj和object放在一起norm的
# o的shape是[num_obj,dim]
# 之前这里的都写错了,正则化时候应该是-mean
# 这里和latte那里是不一样的,latte合成数据时候就是-min,所以正则化也奇怪了点,对于我这个就使用标准的正则化方法(x-mean)/norm
def norm_traj_and_objs(t, o, margin=0.45, dim=4):
    if o.shape[0] == 0:
        pts_ =t
    else:
        pts_ = np.concatenate([o,t])

    vel = pts_[:,3:4]
    pts = pts_[:,:3]

    vel_min = np.min(vel,axis = 0)
    vel_max = np.max(vel,axis = 0)
    vel_norm = np.max(np.abs(vel_max-vel_min)) # norm是同一个norm
    if vel_norm > 1e-10:
        vel = ((vel-(vel_max+vel_min)/2)/vel_norm)*(1-margin) # 这里使用的是 (x-mean)/norm  *  (1-margin) # 这里有一个正负的区间来着

    else:
        vel = vel-vel_min

    pts_min = np.min(pts,axis = 0)
    pts_max = np.max(pts,axis = 0)
    pts_norm = np.max(np.abs(pts_max-pts_min))

    # pts  = ((pts-pts_min)/pts_norm)*(1-margin)+margin/2-0.5
    pts  = ((pts-(pts_max+pts_min)/2)/pts_norm)*(1-margin)


    if dim ==5:
        stf = pts_[:, 4:5]
        stf_min = np.min(stf, axis=0)
        stf_max = np.max(stf, axis=0)
        stf_norm = np.max(np.abs(stf_max - stf_min))  # norm是同一个norm
        if stf_norm > 1e-10:
            stf = ((stf - (stf_max + stf_min) / 2) / stf_norm) * (
                        1 - margin)  # 这里使用的是 (x-mean)/norm  *  (1-margin) # 这里有一个正负的区间来着

        else:
            stf = stf - stf_min
        pts_new = np.concatenate([pts, vel,stf], axis=-1)
        o_new = pts_new[:o.shape[0], :] # 这里是自动计算了obj的数量
        t_new = pts_new[o.shape[0]:, :]
        return t_new, o_new, [pts_norm, (pts_max + pts_min) / 2, vel_norm, (vel_max + vel_min) / 2, stf_norm, (stf_max + stf_min) / 2, margin]
    elif dim ==4:
        pts_new = np.concatenate([pts, vel], axis=-1)
        o_new = pts_new[:o.shape[0], :]
        t_new = pts_new[o.shape[0]:, :]
        # obj 跟随这ptw一起norm了,我理解的是,在这里需要补充上新的dim,给stiffness,这里的margin起到了什么作用呢,设定stiffness这里还需要再思考一下
        # 注意上面的norm,是不是stiffness得有些变化呢

        return t_new, o_new, [pts_norm, (pts_max+pts_min)/2,vel_norm, (vel_max+vel_min)/2, margin]



# 这个也要改写成带dim的模式
def rescale(pts_, factor_list,dim=4):
    if dim ==4:
        vel = pts_[:,3:4]
        pts = pts_[:,:3]

        pts_norm, pts_avr,vel_norm, vel_avr, margin = factor_list
        pts = pts/(1-margin)*pts_norm+pts_avr
        vel = vel/(1-margin)*vel_norm+vel_avr
        pts_new= np.concatenate([pts,vel],axis=-1)

        return pts_new
    elif dim ==5:
        vel = pts_[:, 3:4]
        pts = pts_[:, :3]
        stf = pts_[:,4:5]

        pts_norm, pts_avr, vel_norm, vel_avr, stf_norm, stf_avr, margin = factor_list
        pts = pts / (1 - margin) * pts_norm + pts_avr
        vel = vel / (1 - margin) * vel_norm + vel_avr
        stf = stf / (1 - margin) * stf_norm + stf_avr
        pts_new = np.concatenate([pts, vel, stf], axis=-1)

        return pts_new


def np2data(input_traj, obj_names, obj_poses, text, output_traj=None, locality_factor=0.1, image_paths=None):
    data = []
    data.append({"input_traj": input_traj, "output_traj": output_traj, "text": text, "obj_names": obj_names,
                 "obj_poses": obj_poses, "locality_factor":locality_factor, "image_paths":image_paths})
    return data

# for yolo world
# import requests
# import base64
# import json
# from matplotlib import pyplot as plt
# from PIL import Image
# ## vision
# def draw_detections(image_path, detections, classes=None):
#     # 打开图片
#     image = Image.open(image_path)
#     plt.imshow(image)
#
#     # 绘制检测结果
#     for detection in detections:
#         x1, y1, x2, y2, score, class_name = detection
#         # 转换坐标为像素值
#         print(x1, y1, x2, y2)
#         x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
#         # 绘制边界框
#         plt.gca().add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color='red'))
#         # 添加标签
#         plt.gca().text(x1, y1 - 5, f'{score:.2f}', color='red', fontsize=10, backgroundcolor='none')
#
#     plt.show()
#
#     # 创建一个用于绘制多个子图的图形
#     num_detections = len(detections)
#     fig, axes = plt.subplots(1, num_detections, figsize=(15, 5))
#
#     # 遍历每个检测结果，裁剪并绘制到子图上
#     for i, detection in enumerate(detections):
#         x1, y1, x2, y2, score, class_name = detection
#
#         # 转换坐标为像素值
#         x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
#
#         # 裁剪图像
#         cropped_image = image.crop((x1, y1, x2, y2)) # 这里的类型是PIL image
#
#         # 在对应子图上绘制
#         axes[i].imshow(cropped_image)
#         axes[i].set_title(f"{classes[int(class_name)]} ({score:.2f})", fontsize=10)
#         axes[i].axis("off")
#
#     # 调整子图间距并显示结果
#     plt.tight_layout()
#
#     plt.show()
#
# def get_crop_images(image_path, detections, classes=None, show_=False):
#     # 打开图片
#     image = Image.open(image_path)
#
#     # 创建一个用于绘制多个子图的图形
#     num_detections = len(detections)
#     fig, axes = plt.subplots(1, num_detections, figsize=(15, 5))
#     cropped_images = [None for i in range(len(classes))]
#
#     # 遍历每个检测结果，裁剪并绘制到子图上
#     for i, detection in enumerate(detections):
#         x1, y1, x2, y2, score, class_name = detection
#
#         # 转换坐标为像素值
#         x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
#
#         # 裁剪图像
#         cropped_image = image.crop((x1, y1, x2, y2)) # 这里的类型是PIL image
#         cropped_image_array = np.array(cropped_image)
#         cropped_images[int(class_name)] = cropped_image_array
#
#         # 在对应子图上绘制
#         axes[int(class_name)].imshow(cropped_image)
#         axes[int(class_name)].set_title(f"{classes[int(class_name)]} ({score:.2f})", fontsize=10)
#         axes[int(class_name)].axis("off")
#
#     if show_:
#         # 调整子图间距并显示结果
#         plt.tight_layout()
#
#         plt.show()
#     return cropped_images
#
# # 这里还得针对realsense改一下来着，读取的这里在确定一下输入的类型是啥
# def send_detection_request(image_path, classes):
#     # 读取图片并转换为 Base64 编码
#     with open(image_path, 'rb') as image_file:
#         image_base64 = base64.b64encode(image_file.read()).decode('utf-8')
#
#     # 准备请求数据
#     data = {
#         'image': image_base64,
#         'classes': classes
#     }
#
#     # 发送 POST 请求
#     response = requests.post('http://127.0.0.1:5000/detect', json=data)
#
#     # 处理响应
#     if response.status_code == 200:
#         detections = response.json().get('detections', [])
#         print('Detections:', detections)
#         return detections
#     else:
#         print('Error:', response.text)
#         return []
from scipy.spatial.transform import Rotation as R
def transformation_to_pose_and_quaternion(T):
    """
    从变换矩阵提取末端执行器的位姿和四元数。

    :param T: 4x4 变换矩阵
    :return: 位姿 (position) 和四元数 (quaternion)
    """
    if T.shape != (4, 4):
        raise ValueError("输入的变换矩阵必须是 4x4 的形状。")

    # 提取位姿 (Position)
    position = T[:3, 3]  # 第四列前三个元素

    # 提取旋转矩阵 (Rotation Matrix)
    rotation_matrix = T[:3, :3]  # 左上角 3x3 子矩阵

    # 旋转矩阵转四元数
    rotation = R.from_matrix(rotation_matrix)
    quaternion = rotation.as_quat()  # 四元数表示 [x, y, z, w]

    return position, quaternion

def compute_initial_speed(traj, dt_original_traj):
    """
    根据轨迹计算每个点的初始速度和相邻点的差值向量。

    参数:
        traj (np.ndarray): 输入轨迹，形状为 (N, D)，其中 N 是轨迹点数，D 是每个点的维度。
        dt_original_traj (float): 轨迹点之间的时间间隔。

    返回:
        initial_speeds (np.ndarray): 每个轨迹点的速度估计，长度为 N。
        diff_original_traj (np.ndarray): 相邻轨迹点的差值，形状为 (N-1, D)。
    """
    traj = traj[:, :3] # 只取前三个维度
    traj_n = traj.shape[0]
    diff_original_traj = np.diff(traj, axis=0)  # 计算相邻点差值
    segment_lengths_original = np.linalg.norm(diff_original_traj, axis=1)  # 每段长度
    calculated_segment_speeds = segment_lengths_original / dt_original_traj  # 每段速度

    initial_speeds = np.zeros(traj_n)
    initial_speeds[:-1] = calculated_segment_speeds  # 为每个点赋值前一段的速度
    initial_speeds[-1] = calculated_segment_speeds[-1]  # 末尾速度补上最后一段速度

    return initial_speeds.reshape(-1, 1)


def incorporate_speed(wps, dt=0.1, N=50, speed_offset=0,use_stiffness=0):
    # create spline function
    wp_diff = wps[1:, :3] - wps[:-1, :3]
    len_diff = np.linalg.norm(wp_diff, axis=1)
    len_total = np.sum(len_diff)  # 总体运动的长度,在三个方向上面的模的累积

    # t_total = dt*wps.shape[0]

    speed = wps[:, 3] + speed_offset  # 在速度维度上面直接加的,相当于是补偿了一个量
    #####  下面这个是我新加的，避免初始时候的速度特别小，导致一直移动不到第二个waypoint,如果当前
    # 如果当前点的速度跨运行三次都跨不过去，那么就说明比例差的还是很多的，改为两次可以跨过去
    change = 0
    for i in range(20):
        if dt * speed[i] < len_diff[i]/3:
            speed[i] = len_diff[i]/(2*dt)
            change = 1
    print('changing the scale a little bit,avoiding too small initial speed')
    ######
    dist_covered = 0
    dist_profile = [0]
    time_covered = 0
    new_wps = wps[:1, :3] #第一个点是固定的来着
    i = 0
    idx_ = [0]
    for j, t in enumerate(range(N - 1)):
        # print(i)
        step_d = dt * speed[i]
        # print(len_total)
        # 这个if控制了总的走过的距离小于原本的距离,保证轨迹一点都不多走
        if step_d + dist_profile[-1] < len_total:
            # print(step_d+dist_profile[-1], dist_covered+len_diff[i])
            # 如果当前步大于下一个wp所需要的距离,那就再考虑一个再下一个
            # 这一步确定的是当前步落在了哪两个点之间,计算i的目的
            # dist_covered是已经探索完的距离,
            while step_d + dist_profile[-1] >= dist_covered + len_diff[i]:
                dist_covered += len_diff[i]
                i += 1

            # 是基于原本的轨迹做得调整:原有点+距离*方向
            # step_d+dist_profile[-1]-dist_covered计算的是在当前点上还要再偏移多少距离
            new_wp = wps[i, :3] + (step_d + dist_profile[-1] - dist_covered) * wp_diff[i]
        else:
            # print(j, "DONE")
            new_wp = wps[-1, :3]
        idx_.append(i+1)
        new_wps = np.append(new_wps, [new_wp], axis=0)
        dist_profile.append(step_d + dist_profile[-1])
    if use_stiffness:
        stiffness = wps[idx_, 4].reshape(-1, 1)
        zeros_column = np.zeros((len(idx_), 1))  # shape: (N, 1)
        new_wps = np.concatenate([new_wps, zeros_column, stiffness], axis=1)
    return new_wps


def interpolate_repeated_waypoints(traj: np.ndarray, tol: float = 1e-4, plot: bool = True) -> np.ndarray:
    """
    通过对连续的重复路径点进行线性插值来平滑3D轨迹。

    这个函数会查找连续的、位置坐标（XYZ）在公差（tol）范围内的点。
    如果这组点后面跟着一个新的、不同的点，它会在这组点的起点和新点之间
    进行线性插值。如果这组点位于轨迹的末尾，则不会修改。

    Args:
        traj (np.ndarray): 输入的轨迹数组, 形状为 (num_waypoints, dim),
                           其中前三列必须是 x, y, z 坐标。
        tol (float, optional): 用于判断两个点是否“重复”的距离公差。默认为 1e-4。
        plot (bool, optional): 是否绘制3D轨迹对比图。默认为 True。

    Returns:
        np.ndarray: 经过插值处理后的新轨迹数组，形状与输入相同。
    """
    if traj.shape[1] < 3:
        raise ValueError("输入轨迹的维度必须至少为3 (xyz)。")

    num_waypoints = traj.shape[0]
    # 创建一个副本进行修改
    traj_interpolated = traj.copy()

    i = 0
    while i < num_waypoints - 1:
        # 查找从i开始的连续重复序列
        j = i + 1
        while j < num_waypoints:
            # 计算当前点与序列起始点的距离
            dist = np.linalg.norm(traj_interpolated[j, :3] - traj_interpolated[i, :3])
            if dist > tol:
                # 找到了第一个不同的点
                break
            j += 1

        # 重复序列的长度
        sequence_len = j - i

        # 如果序列长度大于1，说明有重复点
        if sequence_len > 1:
            # 检查这不是一个尾部序列 (j必须在数组界内)
            if j < num_waypoints:
                start_point = traj_interpolated[i, :3]
                end_point = traj_interpolated[j, :3]

                # 在start_point和end_point之间生成`sequence_len`个插值点
                # 我们生成 `sequence_len + 1` 个点（包含终点），然后去掉最后一个
                interpolated_points = np.linspace(
                    start=start_point,
                    stop=end_point,
                    num=sequence_len + 1,
                    endpoint=True
                )[:-1]

                # 更新轨迹的XYZ坐标
                traj_interpolated[i:j, :3] = interpolated_points

            # 如果 j == num_waypoints，这是一个尾部序列，我们不做任何操作

            # 将主循环的索引跳过已处理的序列
            i = j
        else:
            # 没有重复，继续下一个点
            i += 1

    if plot:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        # 绘制原始轨迹点
        #ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], 'o--', label='original', markersize=4, alpha=0.6)

        # 绘制插值后的轨迹曲线
        ax.plot(traj_interpolated[:, 0], traj_interpolated[:, 1], traj_interpolated[:, 2], 'o-', label='after interp', markersize=4)

        ax.set_title('3D')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        lim = 0.5
        ax.set_xlim(-lim,lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.legend()
        ax.grid(True)
        plt.show()


    return traj_interpolated
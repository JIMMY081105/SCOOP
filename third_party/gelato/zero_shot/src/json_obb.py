import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors  # 导入
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import textwrap
from pathlib import Path

# --- 1. MockOrientedBoundingBox 类 (与之前相同) ---
class MockOrientedBoundingBox:
    def __init__(self, center, R, extent):
        self.center = np.array(center, dtype=np.float64)
        self.R = np.array(R, dtype=np.float64)
        self.extent = np.array(extent, dtype=np.float64)

    @property
    def half_extent(self):
        return self.extent / 2.0

    #这里的corner确实是一一对应的来着
    #需要的是前面四个点是一个平面,后面四个点也是一个平面,其中两个平面内点的排列顺序是一致的
    # 比如 前面平面是1,2,3,4 后面是5,6,7,8那么需要点1和5是在同一个平面上
    def get_corners(self):
        h_x, h_y, h_z = self.half_extent
        local_corners = np.array([
            [-h_x, -h_y, -h_z], [h_x, -h_y, -h_z], [h_x, h_y, -h_z], [-h_x, h_y, -h_z],
            [-h_x, -h_y, h_z], [h_x, -h_y, h_z], [h_x, h_y, h_z], [-h_x, h_y, h_z]
        ])
        global_corners = (self.R @ local_corners.T).T + self.center
        return global_corners

    def __repr__(self):
        return (f"OBB(center={self.center.tolist()}, "
                f"extent={self.extent.tolist()}, "
                f"R=\n{self.R.tolist()})")


def save_obb_to_json_registration(obj_dict, json_save_file):
    """
    Save OBB dictionary to json.

    obj_dict:
    {
        "white mug": ["cylinder", obb],
        "blue cup": ["cylinder", obb],
        ...
    }
    """

    json_data = []

    for obj_name, (object_type, obb) in obj_dict.items():

        item = {
            "obj_name": obj_name,
            "object_type": object_type,
            "center": np.asarray(obb.center).tolist(),
            "rotation_matrix": np.asarray(obb.R).tolist(),
            "extent": np.asarray(obb.extent).tolist()
        }

        json_data.append(item)

    with open(json_save_file, "w") as f:
        json.dump(json_data, f, indent=4)

    print(f"OBB saved to {json_save_file}")

    

def save_obb_to_json(file_name: str, all_obb: dict):
    """
    将obj_dict中包含OBB信息的对象数据保存到JSON文件。

    只保存字典中值为列表的条目，并从列表中提取对象类型及OBB信息。
    OBB信息包括中心点、旋转矩阵和范围。

    参数:
    file_name (str): 要保存的JSON文件的名称。
    all_obb (dict): 包含对象信息的字典，格式如：
                     {'bottle': ['cube', obb_object], 'wood': 'cube'}
                     其中 obb_object 是一个具有 center, R, extent 属性的对象。
    """
    data_to_save = []

    for obj_name, value in all_obb.items():
        if isinstance(value, list) and len(value) >= 2:
            object_type = value[0]
            obb = value[1] # 第二个元素应该是OBB对象

            center = obb.center.tolist() if isinstance(obb.center, np.ndarray) else list(obb.center)
            rotation_matrix = obb.R.tolist() if isinstance(obb.R, np.ndarray) else list(list(row) for row in obb.R)
            extent = obb.extent.tolist() if isinstance(obb.extent, np.ndarray) else list(obb.extent)

            obj_data = {
                'obj_name': obj_name,
                'object_type': object_type,
                'center': center,
                'rotation_matrix': rotation_matrix,
                'extent': extent
            }
            data_to_save.append(obj_data)

        # else:
            # print(f"信息: 对象 '{obj_name}' 的值不是列表或列表元素不足，已跳过。")


    try:
        with open(file_name, 'w', encoding='utf-8') as f:
            json.dump(data_to_save, f, indent=4, ensure_ascii=False)
        print(f"数据已成功保存到 {file_name}")
    except IOError:
        print(f"错误: 无法写入文件 {file_name}")
    except TypeError as e:
        print(f"错误: JSON序列化失败 - {e}")


# --- 2. 函数: 读取JSON并还原obj_dict (与之前相同) ---
def load_obbs_from_json(json_file_path: str) -> dict:
    obj_dict_reconstructed = {}
    try:
        with open(json_file_path, 'r', encoding='utf-8') as f:
            data_loaded = json.load(f)
        for item in data_loaded:
            obj_name = item['obj_name']
            object_type = item['object_type']
            center = np.array(item['center'])
            rotation_matrix = np.array(item['rotation_matrix'])
            extent = np.array(item['extent'])
            obb_object = MockOrientedBoundingBox(center, rotation_matrix, extent)
            obj_dict_reconstructed[obj_name] = [object_type, obb_object]
        print(f"数据已从 {json_file_path} 加载并还原。")
        return obj_dict_reconstructed
    except FileNotFoundError:
        print(f"错误: 文件 {json_file_path} 未找到。")
        return {}
    except json.JSONDecodeError:
        print(f"错误: 文件 {json_file_path} 不是有效的JSON格式。")
        return {}
    except KeyError as e:
        print(f"错误: JSON文件中缺少键 {e}。")
        return {}


# --- 3. 函数: 转换OBB到基座坐标系 (与之前相同) ---
def transform_obbs(obj_dict_camera: dict, T_cam2base: np.ndarray) -> dict:
    if T_cam2base.shape != (4, 4):
        raise ValueError("T_cam2base 必须是 4x4 的齐次变换矩阵。")
    obj_dict_base = {}
    R_cam2base = T_cam2base[:3, :3]
    t_cam2base = T_cam2base[:3, 3]
    for obj_name, value in obj_dict_camera.items():
        object_type = value[0]
        obb_camera = value[1]
        center_base = R_cam2base @ obb_camera.center + t_cam2base
        R_base = R_cam2base @ obb_camera.R
        ## set orientation to identity
        R_base = np.eye(3)
        extent_base = obb_camera.extent
        obb_base = MockOrientedBoundingBox(center_base, R_base, extent_base)
        obj_dict_base[obj_name] = [object_type, obb_base]
    print("OBB已转换到基座坐标系。")
    return obj_dict_base

# --- 4. 辅助函数: 绘制内接圆柱体 (与之前相同) ---
def plot_cylinder_in_obb(ax: plt.Axes, obb: MockOrientedBoundingBox, base_rgb_color, num_segments=20):
    extents = obb.extent
    diffs = [abs(extents[0] - extents[1]), abs(extents[0] - extents[2]), abs(extents[1] - extents[2])]
    min_diff_idx = np.argmin(diffs)

    if min_diff_idx == 0:  # Z-axis is height_axis
        radius, height, axis_direction = min(extents[0], extents[1]) / 2.0, extents[2], obb.R[:, 2]
        plane_v1, plane_v2 = obb.R[:, 0], obb.R[:, 1]
    elif min_diff_idx == 1:  # Y-axis is height_axis
        radius, height, axis_direction = min(extents[0], extents[2]) / 2.0, extents[1], obb.R[:, 1]
        plane_v1, plane_v2 = obb.R[:, 0], obb.R[:, 2]
    else:  # X-axis is height_axis
        radius, height, axis_direction = min(extents[1], extents[2]) / 2.0, extents[0], obb.R[:, 0]
        plane_v1, plane_v2 = obb.R[:, 1], obb.R[:, 2]

    axis_norm = np.linalg.norm(axis_direction);
    if axis_norm < 1e-9: return
    axis_direction /= axis_norm
    if radius <= 1e-6 or height <= 1e-6: return

    center_bottom = obb.center - axis_direction * (height / 2.0)
    center_top = obb.center + axis_direction * (height / 2.0)
    theta = np.linspace(0, 2 * np.pi, num_segments, endpoint=False)

    bottom_pts = np.array([center_bottom + radius * (np.cos(a) * plane_v1 + np.sin(a) * plane_v2) for a in theta])
    top_pts = np.array([center_top + radius * (np.cos(a) * plane_v1 + np.sin(a) * plane_v2) for a in theta])

    faces = [[bottom_pts[i], bottom_pts[(i + 1) % num_segments], top_pts[(i + 1) % num_segments], top_pts[i]] for i in
             range(num_segments)]
    faces.extend([bottom_pts.tolist(), top_pts.tolist()])

    ax.add_collection3d(
        Poly3DCollection(faces, facecolors=base_rgb_color, linewidths=0.5, edgecolors=np.array(base_rgb_color) * 0.7,
                         alpha=0.6))

# --- 5. 辅助函数: 绘制OBB的内接球体 (与之前相同) ---
def plot_inscribed_sphere(ax: plt.Axes, obb: MockOrientedBoundingBox, base_rgb_color, num_u_segments=20,
                          num_v_segments=15, alpha=0.6):
    center = obb.center
    radius = np.min(obb.extent) / 2.0
    if radius <= 1e-6: return
    u, v = np.linspace(0, 2 * np.pi, num_u_segments), np.linspace(0, np.pi, num_v_segments)
    x_offset = radius * np.outer(np.cos(u), np.sin(v))
    y_offset = radius * np.outer(np.sin(u), np.sin(v))
    z_offset = radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(center[0] + x_offset, center[1] + y_offset, center[2] + z_offset, color=base_rgb_color, alpha=alpha,
                    linewidth=0, antialiased=True)


# --- 6. 修改后的辅助函数: 根据OBB的8个角点绘制平面 ---
def plot_plane_from_obb(ax: plt.Axes, obb: MockOrientedBoundingBox, base_rgb_color, alpha=0.7):
    """
    根据OBB的8个角点，通过平均对应角点来计算并绘制其中间平面。
    平面的法向量是OBB的局部Z轴。
    """
    # 首先检查OBB的长度和宽度是否有效，如果过于退化则不绘制
    if obb.extent[0] <= 1e-6 or obb.extent[1] <= 1e-6:
        # print(f"警告: 平面OBB '{obb}' 的长度或宽度为零或接近零，跳过平面绘制。") # 可以取消注释以进行调试
        return

    obb_all_8_corners = obb.get_corners()  # 获取OBB在世界坐标系下的8个角点

    # OBB角点索引说明 (基于obb.get_corners()的输出顺序):
    # 底面角点索引: 0, 1, 2, 3
    # 顶面角点索引: 4, 5, 6, 7
    # 我们假设OBB的局部Z轴是连接底面和顶面的方向（即平面的法向）

    # 计算中间平面的4个角点，通过平均对应的顶面和底面角点
    plane_corners = np.array([
        (obb_all_8_corners[0] + obb_all_8_corners[4]) / 2.0,  # (底面角点0 + 顶面角点4) / 2
        (obb_all_8_corners[1] + obb_all_8_corners[5]) / 2.0,  # (底面角点1 + 顶面角点5) / 2
        (obb_all_8_corners[2] + obb_all_8_corners[6]) / 2.0,  # (底面角点2 + 顶面角点6) / 2
        (obb_all_8_corners[3] + obb_all_8_corners[7]) / 2.0  # (底面角点3 + 顶面角点7) / 2
    ])

    # Poly3DCollection 需要一个顶点列表的列表 (每个内部列表是一个面)
    # 这里我们只有一个面，即平面本身。角点顺序应保持一致以形成正确的矩形。
    faces = [plane_corners.tolist()]

    collection = Poly3DCollection(faces, facecolors=base_rgb_color,
                                  edgecolors=np.array(base_rgb_color) * 0.5,  # 边框颜色稍暗
                                  linewidths=1,
                                  alpha=alpha)
    ax.add_collection3d(collection)


# --- 7. 新增辅助函数: 绘制内接圆锥体 ---
def plot_cone_in_obb(ax: plt.Axes, obb: MockOrientedBoundingBox, base_rgb_color, num_segments=20, alpha=0.65):
    """
    在OBB内部绘制一个内接圆锥体。
    圆锥体的底面和高由OBB三个尺寸中最接近的两个尺寸和剩余尺寸确定。
    顶点（apex）将朝向可视化坐标系中Z值较大的方向。
    """
    extents = obb.extent
    # 确定底面半径、高、初始轴向以及构成底面平面的向量
    diffs = [abs(extents[0] - extents[1]), abs(extents[0] - extents[2]), abs(extents[1] - extents[2])]
    min_diff_idx = np.argmin(diffs)

    if min_diff_idx == 0:  # Z-axis of OBB is cone's height_axis
        base_radius, height, initial_axis_direction = min(extents[0], extents[1]) / 2.0, extents[2], obb.R[:, 2]
        plane_v1, plane_v2 = obb.R[:, 0], obb.R[:, 1]
    elif min_diff_idx == 1:  # Y-axis of OBB is cone's height_axis
        base_radius, height, initial_axis_direction = min(extents[0], extents[2]) / 2.0, extents[1], obb.R[:, 1]
        plane_v1, plane_v2 = obb.R[:, 0], obb.R[:, 2]
    else:  # X-axis of OBB is cone's height_axis
        base_radius, height, initial_axis_direction = min(extents[1], extents[2]) / 2.0, extents[0], obb.R[:, 0]
        plane_v1, plane_v2 = obb.R[:, 1], obb.R[:, 2]

    # 归一化初始轴向 (世界坐标系下)
    axis_norm = np.linalg.norm(initial_axis_direction)
    if axis_norm < 1e-9:  # 如果轴向向量为零向量，则无法绘制
        # print(f"警告: OBB '{obb}' 的圆锥轴向量范数过小。跳过圆锥体绘制。")
        return
    # 应该是使用这个就可以了,还有下面的两个顶点,注意方向
    current_axis_direction_world = initial_axis_direction / axis_norm

    if base_radius <= 1e-6 or height <= 1e-6:  # 退化圆锥
        # print(f"警告: 为OBB '{obb}' 计算的圆锥半径或高度过小。跳过绘制。")
        return

    obb_center_world = obb.center  # OBB的中心点 (世界坐标系下)

    # 计算沿轴向的两个端点
    p1 = obb_center_world - current_axis_direction_world * (height / 2.0)
    p2 = obb_center_world + current_axis_direction_world * (height / 2.0)

    # 根据世界Z坐标确定底面中心和顶点
    # 目标：顶点(apex_point_world)的Z值比底面中心(base_center_point_world)的Z值大
    if p1[2] < p2[2]:  # p2 在Z轴上更高
        base_center_point_world = p1
        apex_point_world = p2
    else:  # p1 在Z轴上更高，或者Z值相同 (例如水平放置的圆锥)
        base_center_point_world = p2
        apex_point_world = p1
        # 对于Z值相同的情况，这意味着圆锥是水平的。
        # 此时，顶点会指向 initial_axis_direction 的反方向（相对于OBB中心）。
        # 这是一个明确的定义，保证了一致性。

    theta = np.linspace(0, 2 * np.pi, num_segments, endpoint=False)
    # 计算底面圆周上的顶点 (世界坐标系下)
    base_vertices_world = np.array(
        [base_center_point_world + base_radius * (np.cos(angle) * plane_v1 + np.sin(angle) * plane_v2) for angle in
         theta])

    faces = []
    # 圆锥底面
    faces.append(base_vertices_world.tolist())  # Poly3DCollection需要列表的列表
    # 圆锥侧面 (由底边连接到顶点形成的三角形)
    for i in range(num_segments):
        faces.append([
            base_vertices_world[i],
            base_vertices_world[(i + 1) % num_segments],  # 确保最后一个三角形连接回第一个顶点
            apex_point_world  # 所有侧面三角形共享顶点
        ])

    edge_color_val = np.array(base_rgb_color) * 0.6  # 边框颜色稍暗
    collection = Poly3DCollection(faces, facecolors=base_rgb_color, linewidths=0.3,
                                  edgecolors=edge_color_val, alpha=alpha)
    ax.add_collection3d(collection)


# --- 8. 修改后的函数: 可视化OBBs (支持新的'plane'类型) ---
def visualize_obbs(obj_dict_to_visualize: dict, ax: plt.Axes, colors=None,
                   label_prefix: str = "",dynamic_limit=True):
    if colors is None:
        prop_cycle = plt.rcParams['axes.prop_cycle']
        default_colors = prop_cycle.by_key()['color']
    else:
        default_colors = colors

    all_plot_corners = []  # 用于自动调整坐标轴范围
    for i, (obj_name, value) in enumerate(obj_dict_to_visualize.items()):
        object_type = value[0]
        obb = value[1]
        current_color_name = default_colors[i % len(default_colors)]
        current_rgb_color = matplotlib.colors.to_rgb(current_color_name)

        obb_corners_for_scaling = obb.get_corners()  # OBB的8个角点用于坐标轴缩放
        all_plot_corners.extend(obb_corners_for_scaling)

        if object_type.lower() == 'cylinder':
            plot_cylinder_in_obb(ax, obb, current_rgb_color)
        elif object_type.lower() == 'sphere':
            plot_inscribed_sphere(ax, obb, current_rgb_color, alpha=0.6)
        elif object_type.lower() == 'plane':  # 新增对'plane'类型的处理
            plot_plane_from_obb(ax, obb, current_rgb_color, alpha=0.7)
        elif object_type.lower() == 'cone':
            plot_cone_in_obb(ax, obb, current_rgb_color, alpha=0.65)  # 调用圆锥函数
        else:  # 默认绘制为OBB (长方体)
            faces_indices = [
                [0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4],
                [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]
            ]
            poly3d_faces = [[obb_corners_for_scaling[idx] for idx in face] for face in faces_indices]
            collection = Poly3DCollection(poly3d_faces, facecolors=current_rgb_color, linewidths=1,
                                          edgecolors='k', alpha=0.35)
            ax.add_collection3d(collection)

        ax.text(obb.center[0], obb.center[1], obb.center[2],
                f"{label_prefix}{obj_name}", color='black',
                bbox=dict(facecolor='white', alpha=0.5, pad=0.1, edgecolor='none'))

    if all_plot_corners:
        all_corners_np = np.array(all_plot_corners)
        min_coords = all_corners_np.min(axis=0)
        max_coords = all_corners_np.max(axis=0)

        # 设置坐标轴范围，并增加一点边距
        if dynamic_limit:
            additional_space = 0.2 #原来是0.1
            ax.set_xlim([min_coords[0] - additional_space, max_coords[0] + additional_space])
            ax.set_ylim([min_coords[1] - additional_space, max_coords[1] + additional_space])
            ax.set_zlim([min_coords[2] - additional_space, max_coords[2] + additional_space])
        # else:
        #     limit = 0.7
        #     ax.set_xlim(-limit, limit)
        #     ax.set_ylim(-limit, limit)
        #     ax.set_zlim(-limit, limit)

        # 尝试设置较为均匀的坐标轴显示比例
        plot_extents = max_coords - min_coords
        # 防止除以零或无效值
        if plot_extents.max() > 1e-6:  # 检查最大范围是否有效
            ax.set_box_aspect(plot_extents / plot_extents.max())
        else:  # 如果范围太小，则使用默认的立方体比例
            ax.set_box_aspect((1, 1, 1))

    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_zlabel('Z axis')
    ax.set_box_aspect((1, 1, 1))

from src.geo_constrait import cubic_constraint,plane_constraint,sphere_constraint,cylinder_constraint,cone_constraint

def obb_2_constraint(obb_dic,lr):
    # line的就不写在这个里面了,单独画图时候搞就行
    constraint_dic ={}
    for key,value in obb_dic.items():
        obj_type = value[0]
        obb = value[1]
        if obj_type=='cube':
            obb_corners = obb.get_corners()
            constraint = cubic_constraint(obb_corners[0],obb_corners[1],obb_corners[2],obb_corners[3],obb_corners[4],obb_corners[5],obb_corners[6],obb_corners[7],lr)
        elif obj_type=='plane':
            # 这里是按照画图时候同样的处理方式
            # 取了八个角点两两的平均值
            obb_corners = obb.get_corners()
            plane_corners = np.array([
                (obb_corners[0] + obb_corners[4]) / 2.0,  # (底面角点0 + 顶面角点4) / 2
                (obb_corners[1] + obb_corners[5]) / 2.0,  # (底面角点1 + 顶面角点5) / 2
                (obb_corners[2] + obb_corners[6]) / 2.0,  # (底面角点2 + 顶面角点6) / 2
                (obb_corners[3] + obb_corners[7]) / 2.0  # (底面角点3 + 顶面角点7) / 2
            ])
            constraint = plane_constraint(plane_corners[0],plane_corners[1],plane_corners[2],plane_corners[3],lr)
        elif obj_type == 'sphere':
            # constraint的输入是:center point (3D vector), radius (1 scalar)
            center = obb.center
            radius = np.min(obb.extent) / 2.0
            constraint = sphere_constraint(center,radius,lr)
        elif obj_type == 'cylinder':
            extents = obb.extent
            diffs = [abs(extents[0] - extents[1]), abs(extents[0] - extents[2]), abs(extents[1] - extents[2])]
            min_diff_idx = np.argmin(diffs)

            if min_diff_idx == 0:  # Z-axis is height_axis
                radius, height, axis_direction = min(extents[0], extents[1]) / 2.0, extents[2], obb.R[:, 2]
            elif min_diff_idx == 1:  # Y-axis is height_axis
                radius, height, axis_direction = min(extents[0], extents[2]) / 2.0, extents[1], obb.R[:, 1]
            else:  # X-axis is height_axis
                radius, height, axis_direction = min(extents[1], extents[2]) / 2.0, extents[0], obb.R[:, 0]


            axis_norm = np.linalg.norm(axis_direction)
            axis_direction /= axis_norm
            center_bottom = obb.center - axis_direction * (height / 2.0)
            center_top = obb.center + axis_direction * (height / 2.0)
            constraint = cylinder_constraint(center_top, center_bottom, radius,lr)

        elif obj_type == 'cone':
            extents = obb.extent
            # 确定底面半径、高、初始轴向以及构成底面平面的向量
            diffs = [abs(extents[0] - extents[1]), abs(extents[0] - extents[2]), abs(extents[1] - extents[2])]
            min_diff_idx = np.argmin(diffs)

            if min_diff_idx == 0:  # Z-axis of OBB is cone's height_axis
                base_radius, height, initial_axis_direction = min(extents[0], extents[1]) / 2.0, extents[2], obb.R[:, 2]
                plane_v1, plane_v2 = obb.R[:, 0], obb.R[:, 1]
            elif min_diff_idx == 1:  # Y-axis of OBB is cone's height_axis
                base_radius, height, initial_axis_direction = min(extents[0], extents[2]) / 2.0, extents[1], obb.R[:, 1]
                plane_v1, plane_v2 = obb.R[:, 0], obb.R[:, 2]
            else:  # X-axis of OBB is cone's height_axis
                base_radius, height, initial_axis_direction = min(extents[1], extents[2]) / 2.0, extents[0], obb.R[:, 0]
                plane_v1, plane_v2 = obb.R[:, 1], obb.R[:, 2]

            # 归一化初始轴向 (世界坐标系下)
            axis_norm = np.linalg.norm(initial_axis_direction)
            if axis_norm < 1e-9:  # 如果轴向向量为零向量，则无法绘制
                # print(f"警告: OBB '{obb}' 的圆锥轴向量范数过小。跳过圆锥体绘制。")
                return
            # 应该是使用这个就可以了,还有下面的两个顶点,注意方向
            current_axis_direction_world = initial_axis_direction / axis_norm

            if base_radius <= 1e-6 or height <= 1e-6:  # 退化圆锥
                # print(f"警告: 为OBB '{obb}' 计算的圆锥半径或高度过小。跳过绘制。")
                return

            obb_center_world = obb.center  # OBB的中心点 (世界坐标系下)

            # 计算沿轴向的两个端点
            p1 = obb_center_world - current_axis_direction_world * (height / 2.0)
            p2 = obb_center_world + current_axis_direction_world * (height / 2.0)

            # 根据世界Z坐标确定底面中心和顶点
            # 目标：顶点(apex_point_world)的Z值比底面中心(base_center_point_world)的Z值大
            if p1[2] < p2[2]:  # p2 在Z轴上更高
                base_center_point_world = p1
                apex_point_world = p2
            else:  # p1 在Z轴上更高，或者Z值相同 (例如水平放置的圆锥)
                base_center_point_world = p2
                apex_point_world = p1
            constraint = cone_constraint(apex_point_world,base_center_point_world,base_radius,lr)
        else:
            constraint=None
            print('do not support this type of constraint')
        constraint_dic[key] = constraint
    return constraint_dic

def normalize_obj_dict(factor_list, obj_dict_base):
    """
    根据 factor_list 和 obj_dict_base 归一化物体的 OBB（Oriented Bounding Box）信息。

    参数：
    - factor_list: [pts_norm, pts_avr, ..., margin]，其中：
        - pts_norm 是归一化因子（标量）
        - pts_avr 是平均点坐标（numpy array）
        - margin 是缩放边距（标量，通常为 0~1 之间）
    - obj_dict_base: dict, 格式为 {obj_name: [obj_type, obb]}，其中 obb 有 center, R, extent 属性

    返回：
    - obj_dict_normalized: dict, 与 obj_dict_base 结构相同，中心和尺寸被归一化处理。
    """

    pts_norm, pts_avr, margin = factor_list[0], factor_list[1], factor_list[-1]
    effective_scale_factor = (1.0 - margin) / pts_norm

    obj_dict_normalized = {}
    for obj_name, (obj_type, obb) in obj_dict_base.items():
        normalized_center = (obb.center - pts_avr) * effective_scale_factor
        normalized_extent = obb.extent * effective_scale_factor
        normalized_obb = MockOrientedBoundingBox(normalized_center, obb.R, normalized_extent)
        obj_dict_normalized[obj_name] = [obj_type, normalized_obb]

    return obj_dict_normalized

def plot_catesian_markers(ax):

    fs=20
    dist = 1.0
    alpha = 0.2
    color = 'grey'
    ax.text(0,dist, 0, "right", 'x',color=color, alpha=alpha, fontsize=fs, ha='center', va='center')
    ax.text(-dist,0, 0, "back", 'y',color=color, alpha=alpha, fontsize=fs, ha='center', va='center')
    ax.text(0,0, -dist, "bottom", 'x',color=color, alpha=alpha, fontsize=fs, ha='center', va='center')


import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

import matplotlib.pyplot as plt
PLOT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output" / "zero_shot"
PLOT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams["savefig.directory"] = str(PLOT_OUTPUT_DIR)

def plot_obbs_and_trajectories(obj_dict, traj_list, label_list,text='OBBs in Base frame',marker='',dynamic_limit=True,file_path=None,show_plot=True,vis_stiffness=False, enlarge_speed=False):
    # 定义最多使用的五个颜色
    plt.close()
    default_colors = ['black', 'red', 'blue', 'green', 'orange']
    colors_base = ['cyan', 'magenta', 'yellow']

    # 创建图形与布局
    if vis_stiffness:
        fig = plt.figure(figsize=(9, 9.5))
    else:
        fig = plt.figure(figsize=(8, 7.5))

    word_l = 60
    w = textwrap.TextWrapper(width=word_l, break_long_words=False, replace_whitespace=False)
    wrapped_text = '\n'.join(w.wrap(text))
    fig.suptitle(wrapped_text, fontsize=16)
    if not vis_stiffness and enlarge_speed:
        gs = fig.add_gridspec(2, 1, height_ratios=[10, 2], hspace=0.1)
    else:
        gs = fig.add_gridspec(3, 1, height_ratios=[12, 1, 1], hspace=0.1)

    # === 3D 主图：OBB 和轨迹 ===
    ax3d = fig.add_subplot(gs[0, 0], projection='3d')
    visualize_obbs(obj_dict, ax3d, colors=colors_base, label_prefix="",dynamic_limit=dynamic_limit)

    for idx, traj in enumerate(traj_list):
        color = default_colors[idx % len(default_colors)]
        label = label_list[idx] if idx < len(label_list) else f"Traj {idx}"
        ax3d.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                  color=color, linestyle='-', linewidth=2.0, marker=marker,
                  markersize=4, label=label)
    ax3d.scatter(traj[0, 0], traj[0, 1], traj[0, 2],
                 color=color, marker='*', s=80, edgecolor='k')

    ax3d.legend(loc='upper left', bbox_to_anchor=(0.7, 1), fontsize=14)
    plot_catesian_markers(ax3d)

    # === 2D 子图 1：speed（维度 3）===
    ax_2d_1 = fig.add_subplot(gs[1, 0])
    #ax_2d_1.set_title('Speed (dim=3)')
    for idx, traj in enumerate(traj_list):
        color = default_colors[idx % len(default_colors)]
        label = label_list[idx] if idx < len(label_list) else f"Traj {idx}"
        # 下面逻辑处理ovita waypoint比较多的问题，只需要处理速度维度即可
        if len(traj) == 40:
            ax_2d_1.plot(traj[:, 3], linestyle='-', marker=marker, color=color, label=label)
        else:
            idx = np.linspace(0, len(traj) - 1, 40, dtype=int)
            traj_speed_down_sampled = traj[idx][:, 3]
            ax_2d_1.plot(traj_speed_down_sampled, linestyle='-', marker=marker, color=color, label=label)
    ax_2d_1.set_ylabel('Speed')

    # === 2D 子图 2：stiffness（维度 4）===
    if vis_stiffness:
        ax_2d_2 = fig.add_subplot(gs[2, 0], sharex=ax_2d_1)
        #ax_2d_2.set_title('Stiffness (dim=4)')
        for idx, traj in enumerate(traj_list):
            color = default_colors[idx % len(default_colors)]
            label = label_list[idx] if idx < len(label_list) else f"Traj {idx}"
            ax_2d_2.plot(traj[:, 4], linestyle='-', marker=marker, color=color, label=label)
        ax_2d_2.set_xlabel('Time Step')
        ax_2d_2.set_ylabel('Stiffness')

    plt.tight_layout()
    if file_path is not None:
        plt.savefig(file_path)  # 保存图像
    if show_plot:
        plt.show()

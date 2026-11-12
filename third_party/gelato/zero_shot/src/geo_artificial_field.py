import numpy as  np
from src.llm_function import distance_para,stiffness_para,speed_para,cartesian_para
from src.geo_constrait import line_closest_point,cubic_closest_point
MAX_OBJS = 3
MAX_REP_R = 40.0
CHANGE_WEIGHT = 100.0


# BASE_COST = 10.0
# Causality + Objects + Types of changes + Change intensity

# Types of changes:
#   distance from obstacles: closer / further away from, keep a distance from x (3)
#   Speed changes: faster, slower, reduce/increase the speed (4)
#   Cartesian direction: stay on/go to the left/right/front/back  (8)
#   Sharpness / smoothness: make sharper/smoother/open/close turns/curves (8)


# move closer to obj
# s 代表着方向，下面distance_change里面repel后面的那个数字就是 closer：-1 far：1
# w 来自于intensity verb
# F_ext = -s*w = s 所以最后输出力的方向和s同号，这个w是apply_force里面的-0.02,物理意义上面也可以解释closer产生力，将会缩小这两者的距离
# 这里虽然写了pts_raw但是实际是一轮论迭代后的pts了
def repel(pts_raw, args, s=1.0, p=None, w=1.0):
    # w是正得代表离得远一些，那么输出的F是dir的反方向
    # MAX_REP_R这个值是从locality里面来的
    MAX_REP_R = 0.6

    # if type(args) is dict and "max_r" in args.keys():
    #     MAX_REP_R = args["max_r"]  # 如果没有的话就用这个代替上，注意只限制了最大值，最小值是下面固定的
    if p is not None:
        MAX_REP_R = p.get_dist()

    MIN_REP_R = 0.03
    base_w = 0.005

    pts = pts_raw[:, :3]

    num = len(pts)
    closest_points = np.zeros((num, 3))
    for i in range(num):
        closest_points[i] = p.cal_closest_point(pts[i])
        if np.allclose(closest_points[i], np.zeros(3)) or np.allclose(closest_points[i], pts[i]):
            closest_points[i] = np.array([1000, 1000, 1000])  # 相当于设置了个极大值,避免出现dist=0的情况

    diff = pts - closest_points  # 所有航点想对于初始位置的变化
    ######
    # diff = pts - p
    #####

    dist = np.expand_dims(np.linalg.norm(diff, axis=1), -1)
    dir = np.divide(diff, dist, out=np.zeros_like(diff), where=dist != 0)

    # f = np.divide(-s*(MAX_REP_R-dist), MAX_REP_R, out=np.zeros_like(dist), where=dist<MAX_REP_R)
    # 对于dist>最小值，dist<最大值的地方记为-s/2,不然记为0  #因为s只有一，所以输出的数值就是一堆正负1/2和0
    f = np.divide(-s * (MAX_REP_R / 2), MAX_REP_R, out=np.zeros_like(dist),
                  where=(dist > MIN_REP_R) & (dist < MAX_REP_R))

    F = np.zeros_like(pts_raw)
    F[:, :3] = dir * f * w * base_w

    return F


# def repel(pts_raw, args, s=1.0, p=None, w=1.0):
#     # w是正得代表离得远一些，那么输出的F是dir的反方向
#     MAX_REP_R = 0.6
#
#     if type(args) is dict and "max_r" in args.keys():
#         MAX_REP_R = args["max_r"]  # 如果没有的话就用这个代替上，注意只限制了最大值，最小值是下面固定的
#
#     MIN_REP_R = 0.05
#     base_w = 0.005
#
#     pts = pts_raw[:, :3]
#     # p = line_closest_point(0.3, -0.3)
#     diff = pts - p  # 所有航点想对于初始位置的变化
#
#     dist = np.expand_dims(np.linalg.norm(diff, axis=1), -1)
#     dir = np.divide(diff, dist, out=np.zeros_like(diff), where=dist != 0)
#
#     # f = np.divide(-s*(MAX_REP_R-dist), MAX_REP_R, out=np.zeros_like(dist), where=dist<MAX_REP_R)
#     # 对于dist>最小值，dist<最大值的地方记为-s/2,不然记为0  #因为s只有一，所以输出的数值就是一堆正负1/2和0
#     f = np.divide(-s * (MAX_REP_R / 2), MAX_REP_R, out=np.zeros_like(dist),
#                   where=(dist > MIN_REP_R) & (dist < MAX_REP_R))
#
#     F = np.zeros_like(pts_raw)
#     F[:, :3] = dir * f * w * base_w
#
#     return F

# move left ...
# 这个没有涉及物体的位置来着，只设计到前后左右啥的
def cartesian_grad(pts_raw, args, dir=[1.0, 0.0, 0, 0], w=0.01):
    pts = pts_raw[:, :3]
    base_w = -0.2
    f = 1.0

    d = np.ones_like(pts) * dir
    F = np.zeros_like(pts_raw)  # 只是为了传递一下形状
    F[:, :3] = d * f * w * base_w
    return F


# move faster while near xxx  or move faster(without obj)
# faster 系数是1, slower是-1，s控制了改变的方向
# w 控制的是强度
# p 是obj position [3]
# 如果是faster的话，这里输出的F是负数， slower输出的F是正数
# 因为外卖ext还有个权重w=-0.02,所以加速的时候，F变正了，减速的时候哦F是负数
# F_ext = -s*w 最后与s同号
def speed(pts_raw, args, s=1.0, p=None, w=1.0):
    MAX_REP_R = 0.6
    if type(args) is dict and "max_r" in args.keys():
        MAX_REP_R = args["max_r"]
    MIN_REP_R = 0.05
    base_w = 0.005
    # print("v = ",value)

    if p is None:
        f = np.ones((pts_raw.shape[0], 1))  # 应该是[wp_n,1] # 如果没有物体的话就整体快一点
    else:
        pts = pts_raw[:, :3]  # 3D
        num = len(pts)
        closest_points = np.zeros((num, 3))
        for i in range(num):
            closest_points[i] = p.cal_closest_point(pts[i])
            if np.allclose(closest_points[i], np.zeros(3)) or np.allclose(closest_points[i], pts[i]):
                closest_points[i] = np.array([1000,1000,1000]) #相当于设置了个极大值,避免出现dist=0的情况

        diff = pts - closest_points  # 所有航点想对于初始位置的变化

        dist = np.expand_dims(np.linalg.norm(diff, axis=1), -1)  # 距离物体的标量距离
        #print(dist) #出现的问题是dist=0的情况

        # dir = np.divide(diff, dist, out=np.zeros_like(diff), where=dist!=0)
        # 对于dist<locality的部分才生效，不然就计算为0
        # 生效的部分也是计算了到底离物体有多远，离得越近f越大，下面的除法限制在了-s以内
        f = np.divide(-s * (MAX_REP_R - dist), MAX_REP_R, out=np.zeros_like(dist), where=dist < MAX_REP_R)

    F = np.zeros_like(pts_raw)
    F[:, 3:4] = f * w * base_w  # 这里不能简单的写F[:,3]= ... 不然这个地方会出现shape的问题，因为前半段[n_wp]后半段[n_wp,1]
    return F

# 有相应方向的位移的时候增减stiffness,比如说移动到下面了,这个时候没有相应方向的位移了,这个时候stiff会恢复原状
# 反正这里的输入值都有了，也有期望的dir，好像啥都不用修改来着，直接用就行 哈哈哈哈
# 这里写的是s，但是实际传进来的数值是force_intensity 里面的w，可能其中一个地方传错了
# 这里的基础系数看看是不是参照speed的呢
def force_cartesian_grad(pts_raw, args, dir=[1.0, 0.0, 0, 0], w=1.0, s=-1.0):
    pts = pts_raw[:, :3]
    wp_diff = pts[1:] - pts[:-1]
    wp_dist = np.expand_dims(np.linalg.norm(wp_diff, axis=1), -1)
    dir_wp = wp_diff / wp_dist  # 正则化到了每个方向的分量，确保是按照比例增加的stiffness # [n_wp-1,3]
    null_wp = [[0, 0, 0]]
    dir_wp = np.concatenate([null_wp, dir_wp], axis=0)  # 考虑一下这里的数值设定
    idx, dir_ = [(index, value) for index, value in enumerate(dir) if value != 0][
        0]  # 这个是为了选出来哪一个是有效的方向和维度，比如说dir=[1.0,0.0,0,0],这样的话是0和方向正

    base_w = 0.005  # reference from speed
    f = dir_wp[:, idx:idx + 1]
    f = np.where(np.sign(f) == np.sign(dir_), f, 0)  # 将所有符号和dir不一致的变为0
    f = np.abs(f)  # 这里f在获取完方向之后只保留其大小，真正的加减由下面的s控制
    F = np.zeros_like(pts_raw)
    F[:, 4:5] = -f * s * base_w * w
    # print('dir:', dir_, 'w:',w,'s:', s, 'max:',np.max(f),'np.min:', np.min(f), list(-f * s * base_w * w))
    return F








# 现在force参照了speed的设计，系数保持和speed一致
def force(pts_raw, args, s=1.0, p=None, w=1.0):
    MAX_REP_R = 0.6
    if type(args) is dict and "max_r" in args.keys():
        MAX_REP_R = args["max_r"]
    MIN_REP_R = 0.05
    base_w = 0.005
    # print("v = ",value)

    if p is None:
        f = np.ones((pts_raw.shape[0], 1))  # 应该是[wp_n,1] # 如果没有物体的话就整体快一点
    else:
        pts = pts_raw[:, :3]  # 3D
        num = len(pts)
        closest_points = np.zeros((num, 3))
        for i in range(num):
            closest_points[i] = p.cal_closest_point(pts[i])
            if np.allclose(closest_points[i], np.zeros(3)) or np.allclose(closest_points[i], pts[i]):
                closest_points[i] = np.array([1000,1000,1000]) #相当于设置了个极大值,避免出现dist=0的情况

        diff = pts - closest_points  # 所有航点想对于初始位置的变化

        dist = np.expand_dims(np.linalg.norm(diff, axis=1), -1)  # 距离物体的标量距离


        # dir = np.divide(diff, dist, out=np.zeros_like(diff), where=dist!=0)
        # 对于dist<locality的部分才生效，不然就计算为0
        # 生效的部分也是计算了到底离物体有多远，离得越近f越大，下面的除法限制在了-s以内
        f = np.divide(-s * (MAX_REP_R - dist), MAX_REP_R, out=np.zeros_like(dist), where=dist < MAX_REP_R)

    F = np.zeros_like(pts_raw)
    F[:, 4:5] = f * w * base_w  # 这里不能简单的写F[:,3]= ... 不然这个地方会出现shape的问题，因为前半段[n_wp]后半段[n_wp,1]
    return F



# 现在把这个写成一个dict
def get_map_cost_dic(f_dic):

    # a:{'max_r': 0.3}
    # 之前dir是没有key的,现在增添dir
    # 同时增添func这一项
    def map_cost(pt, a):
        cost = 1.0
        other_args = {k: v for k, v in f_dic.items() if k not in ('func', 'obj_name')}
        func = f_dic['func']
        cost *= func(pt, a, **other_args)  # pt是轨迹，a是locality，额外输入的那一项参数，然后是对应的输入值，比如上面key那两项，f[0]就是函数
                                           # 注意这里的写法*是取key,**是按照kv进行传参,可以控制顺序
        return cost * CHANGE_WEIGHT  # 1×100，为什么是一个固定的值

    return map_cost  # 第一次时候只是定义但是没有使用，转化成了一个函数

# def build_map_cost(
#     f_dic_l,
#     cons_dic,
#     get_map_cost_dic,
#     repel,
#     cartesian_grad,
#     speed,
#     force,
#     distance_para,
#     cartesian_para,
#     speed_para,
#     stiffness_para,
#     use_para=True,
#     importance_list=[],
#     output_f_dic=False
# ):
#     """
#     根据输入的函数字典列表，构造 map_cost_f_list。
#
#     参数：
#     - all_f_dic_l: 列表，包含多个函数字典
#     - cons_dic: 对象名到参数的映射字典
#     - get_map_cost_dic: 函数，用于生成 map_cost
#     - repel, cartesian_grad, speed, force: 用于判断类型的函数对象
#     - distance_para, cartesian_para, speed_para, stiffness_para: 参数字典
#     - use_para: 是否根据 func 设置权重参数
#
#     返回：
#     - map_cost_f_list: 生成的 map_cost 列表
#     """
#     if not importance_list:
#         importance_list = [1] * len(f_dic_l)
#
#     map_cost_f_list = []
#     for idx,f_dic in enumerate(f_dic_l):
#         if 'obj_name' in f_dic:
#             f_dic['p'] = cons_dic[f_dic['obj_name']]
#             # del f_dic['obj_name']  # 如果不需要可以取消注释
#         if use_para:
#             if f_dic['func'] is repel:
#                 para = distance_para
#             elif f_dic['func'] is cartesian_grad:
#                 para = cartesian_para
#             elif f_dic['func'] is speed:
#                 para = speed_para
#             elif f_dic['func'] is force:
#                 para = stiffness_para
#             else:
#                 para = {}
#             f_dic['w'] = para[f_dic['w']] * importance_list[idx]
#         map_cost = get_map_cost_dic(f_dic)
#         map_cost_f_list.append(map_cost)
#     if output_f_dic:
#         return f_dic_l
#     else:
#         return map_cost_f_list

def build_map_cost(
    f_dic_l,
    cons_dic,
    use_para=True,
    importance_list=[]
):
    """
    根据输入的函数字典列表，构造 map_cost_f_list。

    参数：
    - all_f_dic_l: 列表，包含多个函数字典
    - cons_dic: 对象名到参数的映射字典
    - get_map_cost_dic: 函数，用于生成 map_cost
    - repel, cartesian_grad, speed, force: 用于判断类型的函数对象
    - distance_para, cartesian_para, speed_para, stiffness_para: 参数字典
    - use_para: 是否根据 func 设置权重参数

    返回：
    - map_cost_f_list: 生成的 map_cost 列表
    """
    if not importance_list:
        importance_list = [1] * len(f_dic_l)

    # LLM 可能返回函数对象（repel）或函数名字符串（'repel'）。两种格式都接受，
    # 避免字符串因无法通过 ``is repel`` 判断而落入空参数表。
    function_by_name = {
        'repel': repel,
        'cartesian_grad': cartesian_grad,
        'speed': speed,
        'force': force,
    }

    map_cost_f_list = []
    for idx,f_dic in enumerate(f_dic_l):
        func = f_dic.get('func')
        if isinstance(func, str):
            try:
                func = function_by_name[func]
            except KeyError as exc:
                raise ValueError(
                    f"Unsupported trajectory function returned by LLM: {func!r}"
                ) from exc
            f_dic['func'] = func

        if 'obj_name' in f_dic:
            obj_name = f_dic['obj_name']
            if obj_name not in cons_dic:
                raise ValueError(
                    f"Unknown object returned by LLM: {obj_name!r}; "
                    f"available objects: {list(cons_dic)}"
                )
            f_dic['p'] = cons_dic[obj_name]
            # del f_dic['obj_name']  # 如果不需要可以取消注释
        if use_para:
            if func is repel:
                para = distance_para
            elif func is cartesian_grad:
                para = cartesian_para
            elif func is speed:
                para = speed_para
            elif func is force:
                para = stiffness_para
            else:
                raise ValueError(f"Unsupported trajectory function: {func!r}")
            intensity = f_dic['w']
            if intensity not in para:
                raise ValueError(
                    f"Invalid intensity {intensity!r}; expected one of {list(para)}"
                )
            f_dic['w'] = para[intensity]
        f_dic['w'] = f_dic['w'] * importance_list[idx]
        map_cost = get_map_cost_dic(f_dic)
        map_cost_f_list.append(map_cost)
    return map_cost_f_list



# dist：distance 注意其中好多都是一阶差分的模，代表了速度的方向
# diff：difference 做差
# dir： direction 方向
def apply_force(pts_raw, map_cost_f, att_points=[], locality_factor=1.0, dim=4,num_itr=1000,ffff=1 ,t_move=0.01):
    # [1,4],这个是位置和速度最后的点吧，这个名字起得有问题，但是这玩意压根没有用上
    init_vel = pts_raw[-1:]
    pad_dim = dim - 3  # 这里是下面需要额外补充的dim，对于dim=4来说只需要填充vel，对于dim=5来说还需要填充vel和stiffness
    num_wp = pts_raw.shape[0]
    pts = pts_raw.copy()
    wps = pts[:, :3]  # 所有的航点
    init_wps = wps.copy()  # first 3 dim

    wp_diff = wps[1:] - wps[:-1]  # 直接做差
    init_wp_dist = np.expand_dims(np.linalg.norm(wp_diff, axis=1), -1)  # 里面的是求范数压缩了维度，外面的是拓展一下维度变换为了[n_wp-1,1]

    wp_diff_2 = (wps[2:] - wps[:-2]) / 2  # 间隔一个做差 # 航点的二阶差分
    c = wp_diff_2 - wp_diff[:-1]  # c = (w3-w1)/2-(w2-w1) = (w3-w2)/2 - (w2-w1)/2
    init_c_dist = np.expand_dims(np.linalg.norm(c, axis=1), axis=-1)  # 又取了一次范数 # 应该是等效为加速度的模了

    # init_wp_ang_cos = np.array([np.dot(wp_dist[i-1,:]/init_wp_dist[i-1], wp_dist[i,:]/init_wp_dist[i]) for i in range(1,wp_diff.shape[0])])
    # init_wp_ang = np.arccos(init_wp_ang_cos)

    mean_dist = max(t_move, np.average(init_wp_dist))
    # print(mean_dist)
    k = -0.1
    k_ang = 0.5
    w = -0.02
    w_self = -0.05
    step = 1
    pts_H = []

    for i in range(num_itr):

        wps = pts[:, :3]  # 这一条轨迹是随着迭代一直变化的
        wp_diff = wps[1:] - wps[:-1]
        wp_dist = np.expand_dims(np.linalg.norm(wp_diff, axis=1), -1)
        # print(wp_dist.shape)
        # dir_wp = wp_diff/np.expand_dims(np.linalg.norm(wp_dist,axis=1),-1)
        dir_wp = wp_diff / wp_dist  # 这个当前wp的方向

        f_wp = (
                           wp_dist - init_wp_dist) * k * dir_wp  # （当前速度的模-初始的速度的模）×k ×当前的方向 ##由于速度而产生的运动方向上面的力么 #如果没有位移的话，那么这一项一直为0来着

        null_wp = [[0, 0, 0]]
        F_wp_l = np.concatenate([null_wp, f_wp], axis=0)  # 重新凑回了n_wp的长度，这边是正数
        F_wp_r = np.concatenate([-f_wp, null_wp], axis=0)  # 重新凑回了n_wp的长度，这边是负数

        F_wp = F_wp_l + F_wp_r  # 这里不全是0,注意上面错开了一位来着,除了第一个和最后一个保持了强大的数值，其他的数值较小（因为是两者做差了相当于是） # 初始是较大负数，#结尾是较小负数
        F_wp = np.concatenate([F_wp, np.zeros((num_wp,pad_dim))],
                              axis=-1)  # adds the speed component #恢复到了[n_wp,dim]  ## todo changed

        wp_diff_2 = (wps[2:] - wps[:-2]) / 2
        c = wp_diff_2 - wp_diff[:-1]  # c = (w3-w1)/2-(w2-w1) = (w3-w2)/2 - (w2-w1)/2, c相当于差的差，是不是可以理解为加速度
        c_dist = np.expand_dims(np.linalg.norm(c, axis=1), -1)  # 相当于加速度的模
        # 是element-wise的除法，如果 c_dist 中的某个元素为 0，则不会执行除法，并且 c_dir 中相应位置的值为 0（由于 out=np.zeros_like(c) 的初始设置）。
        c_dir = np.divide(c, c_dist, out=np.zeros_like(c), where=c_dist != 0)
        c_delta = (c_dist - init_c_dist)  # 计算了和初始加速度模的变化量

        F_ang = c_delta * k_ang * c_dir  # 加速度的模变化量×当前加速度的方向
        F_ang = np.concatenate([null_wp, F_ang, null_wp], axis=0)  # 补齐长度
        F_ang = np.concatenate([F_ang, np.zeros((num_wp,pad_dim))],
                               axis=-1)  # adds the speed component #填充为[n_wp,dim] ## todo changed

        # 这个名字应该是external
        F_ext = np.zeros_like(pts_raw)

        args = {"max_r": locality_factor}  # 额外添加了一个参数
        # 实际一个里面只有一个func # 下面的w是个负数
        # 每次输入进这个pts的轨迹是当前这一轮的轨迹来着
        # 修改这一个就行，应该
        for func in map_cost_f:
            F_ext += func(pts, args) * w

        self_diff = wps - init_wps  # 这一次的行点，减去最初的航点
        self_dist = np.expand_dims(np.linalg.norm(self_diff, axis=1), -1)
        dir_self = np.divide(self_diff, self_dist, out=np.zeros_like(self_diff), where=self_dist != 0)
        F_self = self_dist * dir_self * w_self
        F_self = np.concatenate([F_self, np.zeros((num_wp,pad_dim))],
                                axis=-1)  # adds the speed component  ## todo changed

        # 这里以：方向×加速度的模×相应的系数代表了力 （其实就是加速度代替了F，因为可以假设M是1）
        # （ext）： w=-0.02     ：施加由于语言产生的力，比较小来着，这个的正负号不先看了，因为涉及到func里面的符号，可能来回变化了几次
        # wp: k=-0.1           ：一个是wp本身保持初始和末尾值的力.
        # w_self：-0.05负数，较小     ：感觉是维持初始初始轨迹而产生的
        # w_ang: 0.5  正数，且比较大：进一步强化当前的轨迹的变化趋势
        # 直觉上来看的话，负数偏向于保持原有的，因为有一个巨大的正数来着
        delta = (F_ext + F_wp + F_self + F_ang) * mean_dist * ffff
        delta[0] = [0] * pts_raw.shape[-1]  # 初始第一个点保持不修改
        # delta[-1] = [0]*pts_raw.shape[-1]
        pts = pts + delta * step
        # if i % 30 == 0:
        #     pts_H.append(pts)
    pts_H.append(pts)  # 实际就一个元素
    return pts_H, F_wp  # 取了最后一次的F_wp

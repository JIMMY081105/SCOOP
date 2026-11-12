from openai import OpenAI
import ast
import os
from pathlib import Path


# deepseek_key.txt 位于当前工作区根目录；环境变量可覆盖本地 key 文件。
DEEPSEEK_KEY_FILE = Path(__file__).resolve().parents[2] / "deepseek_key.txt"
# 默认使用 DeepSeek V4 Flash；需要临时切换时可设置 DEEPSEEK_MODEL 环境变量。
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro") #flash


def load_deepseek_key():
    environment_key = os.getenv("DEEPSEEK_API_KEY")
    if environment_key:
        return environment_key.strip()
    if DEEPSEEK_KEY_FILE.is_file():
        file_key = DEEPSEEK_KEY_FILE.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise RuntimeError(f"DeepSeek key not found: {DEEPSEEK_KEY_FILE}")


# httpx 0.27 使用 socks5:// 协议名；兼容 socks:// 和 socks5h:// 写法。
# 同时检查大小写两套标准代理变量，避免某个变量残留不兼容协议。
for proxy_name in (
    "ALL_PROXY",
    "all_proxy",
    "HTTP_PROXY",
    "http_proxy",
    "HTTPS_PROXY",
    "https_proxy",
):
    proxy_value = os.getenv(proxy_name, "")
    for unsupported_scheme in ("socks://", "socks5h://"):
        if proxy_value.startswith(unsupported_scheme):
            os.environ[proxy_name] = (
                "socks5://" + proxy_value[len(unsupported_scheme):]
            )
            break


def _clean_code_response(code):
    """Remove an optional Markdown fence before the caller executes the assignment."""
    code = code.strip()
    if code.startswith("```") and code.endswith("```"):
        lines = code.splitlines()
        code = "\n".join(lines[1:-1]).strip()
    return code


def _assignment_issue(code):
    """Return why an LLM assignment cannot run, or None when it is self-contained."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"Python syntax error: {exc.msg}"

    assigned_names = {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    if "all_f_dic_l" not in assigned_names:
        return "all_f_dic_l is not assigned"

    loaded_f_dic_names = {
        node.id for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id.startswith("f_dic")
    }
    undefined_names = sorted(loaded_f_dic_names - assigned_names)
    if undefined_names:
        return f"undefined names: {', '.join(undefined_names)}"
    return None


def _complete_assignment(llm_client, template):
    """Request a self-contained assignment, retrying once for malformed shorthand."""
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": template},
    ]
    response = llm_client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=messages,
        stream=False,
    )
    code = _clean_code_response(response.choices[0].message.content)
    issue = _assignment_issue(code)
    if issue is None:
        return code

    messages.extend([
        {"role": "assistant", "content": code},
        {
            "role": "user",
            "content": (
                f"上一个回答无法独立执行（{issue}）。请重新输出完整的赋值；"
                "all_f_dic_l 列表中必须直接内联每个dict，禁止使用f_dic1、f_dic2等变量引用。"
            ),
        },
    ])
    response = llm_client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=messages,
        stream=False,
    )
    code = _clean_code_response(response.choices[0].message.content)
    issue = _assignment_issue(code)
    if issue is not None:
        raise ValueError(f"Invalid LLM assignment after one retry: {issue}; response: {code}")
    return code

# 同一个intensity可以使用不同的大小
# repel
distance_para = {
    1: 0.3,
    2: 0.5,
    3: 1,
    4: 1.2,
    5: 1.5,
    6: 1.8
}

# cartesian_grad
cartesian_para = {
    1: 0.7 * 0.01,
    2: 1 * 0.01,
    3: 1.3 * 0.01,
    4: 1.5 * 0.01,
    5: 1.7 * 0.01,
    6: 1.9 * 0.01
}

# speed
speed_para = {
    1: 0.7,
    2: 1,
    3: 1.3,
    4: 1.5,
    5: 1.7,
    6: 1.9
}

stiffness_para = {
    1: 0.7,
    2: 1,
    3: 1.3,
    4: 1.5,
    5: 1.7,
    6: 1.9
}
def get_obj_pose(obj_name='apple'):
    obj_ddd = {
        'bottle': [0.5, 0., 0.5],
        'box': [1., 0., -0.1, ]
    }

    return obj_ddd[obj_name]



class NlpConstraint:
    def __init__(self):
        self.llm_client = OpenAI(api_key=load_deepseek_key(), base_url="https://api.deepseek.com")
    def plan_from_llm(self, task, name_list=None):
        # no-geo 的语义和 GeoNlpConstraint 保持一致，区别是 func 必须输出为字符串，
        # 之后由 build_map_cost_nogeo 转换成 no-geo 版本的函数对象。
        template = '''你是一个机器人，你拥有的API如下,根据每个api的输入形成一个dict,key和value遵循函数设置,将所有的dict写在一个list里面,命名为all_f_dic_l:
                1. repel(s=±1,w=int,obj_name=str):根据输入指令,修改轨迹相较于物体的位置,s控制了距离增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
                2. cartesian_grad(dir=[±1,0,0],w=int):根据输入指令,修改轨迹,dir代表方向分别对应了(前后,左右,上下),其中向前,向右,向上为正方向,w是1到6的整数强度
                3. speed(s=±1,w=int,obj_name=str):根据输入指令,修改速度相较于物体的位置,s控制了速度增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
                4. force(s=±1,w=int,obj_name=str):根据输入指令,修改刚度相较于物体的位置,s控制了刚度增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
        请你遵循如下原则:
                1.根据adverbs of degree如 ['a little':1, 'a bit':1, 'much':3, 'a lot':3,'':2]选择1到6的整数intensity；没有程度副词时默认w=2。
                2.必须拆分command中由and、逗号等连接的每个独立动作，每个动作生成一个dict，不能遗漏任何动作，并保持原始顺序。
                3.被操作物体名字只能从obj_names里面完整选取。
                4.func的值必须是字符串，只能使用'repel'、'cartesian_grad'、'speed'或'force'。
                下面是一个示例:
                all_f_dic_l = [
                    {'func': 'repel', 's': 1, 'obj_name': 'wooden block', 'w': 1},
                    {'func': 'speed', 'obj_name': 'jar with colorful cubes', 'w': 1, 's': -1},
                    {'func': 'cartesian_grad', 'dir': [-1, 0, 0], 'w': 3}
                ]
                请你根据command=TTTT,和obj_names=NNNN。
                ps注意每条命令使用独立intensity，请你根据每个独立形容词前的adverbs of degree进行判断！只输出all_f_dic_l=[...]这一句赋值，不要输出其他内容。
        '''
        name_lis = repr(name_list or [])
        template = template.replace('NNNN', name_lis)
        template = template.replace('TTTT', task)

        return _complete_assignment(self.llm_client, template)

class GeoNlpConstraint:
    def __init__(self):
        self.llm_client = OpenAI(api_key=load_deepseek_key(), base_url="https://api.deepseek.com")
    def plan_from_llm(self, task,name_list=None,multi_agent=False):

        if multi_agent:
            template = '''你是一个机器人，你拥有的API如下,根据每个api的输入形成一个dict,key和value遵循函数设置,将所有的dict写在一个list里面,命名为all_f_dic_l:
                    1. repel(s=±1,w=int,obj_name=str):根据输入指令,修改轨迹相较于物体的位置,s控制了距离增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
	            		2. cartesian_grad(dir=[±1,0,0],w=int):根据输入指令,修改轨迹,dir代表方向分别对应了(前后,左右,上下),其中向前,向右,向上为正方向,w是1到6的整数强度
	            		3. speed(s=±1,w=int,obj_name=str):根据输入指令,修改速度相较于物体的位置,s控制了速度增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
	            		4. force(s=±1,w=int,obj_name=str):根据输入指令,修改刚度相较于物体的位置,s控制了刚度增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
            请你遵循如下原则:
                    1.根据adverbs of degree如 ['a little':1, 'a bit':1, 'much':3, 'a lot':3,'':2]选择1到6的整数intensity；没有程度副词时默认w=2。
                    2.必须拆分command中由and、逗号等连接的每个独立动作，每个动作生成一个dict，不能遗漏任何动作，并保持原始顺序。
                    3.被操作物体名字只能从obj_names里面完整选取。
                    4.func的值使用未加引号的函数名repel、cartesian_grad、speed或force。
	            	下面是一个示例，所有dict必须直接写在list中:
                    all_f_dic_l = [
                        {'func': repel, 's': 1, 'obj_name': 'wooden block', 'w': 1},
                        {'func': speed, 'obj_name': 'jar with colorful cubes', 'w': 1, 's': -1},
                        {'func': cartesian_grad, 'dir': [-1, 0, 0], 'w': 3}
                    ]
                    请你根据command=TTTT,和obj_names=NNNN。
                    根据物体的重要程度,比如越脆弱的物体,越贵重的物体优先级越高,来返回一个importance_list,给每条指令附加额外的系数,系数的取值范围是[0.5~2],注意这个只针对存在有obj_name的指令,没有的记为1,同时根据这个原则来返回额外的all_f_dic_pro,这个只是对上面all_f_dic_l的重排序
                    ps注意每条命令使用独立intensity，请你根据每个独立形容词前的adverbs of degree进行判断！只输出使用内联dict的all_f_dic_l=[{...}];importance_list=[];all_f_dic_pro=[{...}]，不要定义或引用f_dic1、f_dic2等变量，不要输出其他内容
                    '''
        else:
            # 这个保持不变
            template = '''你是一个机器人，你拥有的API如下,根据每个api的输入形成一个dict,key和value遵循函数设置,将所有的dict写在一个list里面,命名为all_f_dic_l:
                    1. repel(s=±1,w=int,obj_name=str):根据输入指令,修改轨迹相较于物体的位置,s控制了距离增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
	            		2. cartesian_grad(dir=[±1,0,0],w=int):根据输入指令,修改轨迹,dir代表方向分别对应了(前后,左右,上下),其中向前,向右,向上为正方向,w是1到6的整数强度
	            		3. speed(s=±1,w=int,obj_name=str):根据输入指令,修改速度相较于物体的位置,s控制了速度增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
	            		4. force(s=±1,w=int,obj_name=str):根据输入指令,修改刚度相较于物体的位置,s控制了刚度增加或减少,w是1到6的整数强度,将obj_name中str替换为被操作物体,如果没有则返回None
            请你遵循如下原则:
                    1.根据adverbs of degree如 ['a little':1, 'a bit':1, 'much':3, 'a lot':3,'':2]选择1到6的整数intensity；没有程度副词时默认w=2。
                    2.必须拆分command中由and、逗号等连接的每个独立动作，每个动作生成一个dict，不能遗漏任何动作，并保持原始顺序。
                    3.被操作物体名字只能从obj_names里面完整选取。
                    4.func的值使用未加引号的函数名repel、cartesian_grad、speed或force。
	            	下面是一个示例，所有dict必须直接写在list中:
                    all_f_dic_l = [
                        {'func': repel, 's': 1, 'obj_name': 'wooden block', 'w': 1},
                        {'func': speed, 'obj_name': 'jar with colorful cubes', 'w': 1, 's': -1},
                        {'func': cartesian_grad, 'dir': [-1, 0, 0], 'w': 3}
                    ]
                    请你根据command=TTTT,和obj_names=NNNN。
                    ps注意每条命令使用独立intensity，请你根据每个独立形容词前的adverbs of degree进行判断！只输出使用内联dict的all_f_dic_l=[{...}]这一句赋值，禁止定义或引用f_dic1、f_dic2等变量，不要输出其他内容
                    '''
        # move close to apple ,move faste when near banana
        # [wooden block,table,jar with colorful cubes]
        name_lis = repr(name_list or [])
        template = template.replace('NNNN', name_lis)
        template = template.replace('TTTT', task)
        return _complete_assignment(self.llm_client, template)

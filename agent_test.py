from openai import OpenAI
from typing import Callable
from dotenv import load_dotenv
from string import Template
import os
from prompt_template_v2 import react_system_prompt_template
import inspect
import re
from typing import Tuple, List
import ast
import platform
import subprocess
import click

load_dotenv()

class ReActAgent:

    def __init__(self, tools: list[Callable], model: str, project_directory: str):
        # 初始化工具映射表：以函数名作为键，函数对象作为值
        self.tools = { func.__name__: func for func in tools }
        
        # 存储项目根目录路径（用于列出文件、读写文件等操作）
        self.project_directory = project_directory

        self.model = model

        self.client = OpenAI(
            api_key=os.getenv("SILICONFLOW_API_KEY"),
            base_url="https://api.siliconflow.cn/v1"
        )
        # 系统提示模板
        self.react_system_prompt_template = react_system_prompt_template
    
    def run(self, user_input: str):

        messages=[
                {
                    "role": "system",
                    "content": self.render_system_prompt(self.react_system_prompt_template)
                },
                {
                    "role": "user",
                    "content": f"<question>{user_input}</question>"
                }
            ]

        while True:
            # 调用模型
            content = self._call_model(messages)

            # 检测 Thought
            thought_match = re.search(r"<thought>(.*)</thought>", content, re.DOTALL)
            if thought_match:
                thought = thought_match.group(1)
                print(f"\n\n💭 Thought: {thought}")

            # 检测模型是否输出 Final Answer，如果是的话，直接返回
            if "<final_answer>" in content:
                final_answer = re.search(r"<final_answer>(.*?)</final_answer>", content, re.DOTALL)
                return final_answer.group(1)

            # 检测 Action
            action_match = re.search(r"<action>(.*?)</action>", content, re.DOTALL)
            if not action_match:
                raise RuntimeError("模型未输出 <action>")
            action = action_match.group(1)
            tool_name, args = self.parse_action(action)

            print(f"\n\n🔧 Action: {tool_name}({', '.join(args)})")
            # 只有终端命令才需要询问用户，其他的工具直接执行
            should_continue = input(f"\n\n是否继续？（Y/N）") if tool_name == "run_terminal_command" else "y"
            if should_continue.lower() != 'y':
                print("\n\n操作已取消。")
                return "操作被用户取消"

            try:
                observation = self.tools[tool_name](*args)
            except Exception as e:
                observation = f"工具执行错误：{str(e)}"
            print(f"\n\n🔍 Observation：{observation}")
            obs_msg = f"<observation>{observation}</observation>"
            messages.append({"role": "user", "content": obs_msg})
            # 继续循环，等待模型基于新的 observation 进行下一步
            continue

    def get_tool_list(self) -> str:
        """ 获取工具列表 """
        tool_descriptions = [] # 工具描述列表
        for func in self.tools.values(): # 遍历工具列表
            name = func.__name__ # 工具名称
            signature = str(inspect.signature(func)) # 工具签名
            doc = inspect.getdoc(func) # 工具文档
            tool_descriptions.append(f"- {name}{signature}: {doc}") # 工具描述
        return "\n".join(tool_descriptions) # 工具描述列表拼接成字符串

    def render_system_prompt(self, system_prompt_template: str) -> str:
        """ 渲染系统提示词, 替换变量 """
        tool_list = self.get_tool_list()
        file_list = ", ".join(
            os.path.abspath(os.path.join(self.project_directory, f)) # 获取文件绝对路径
            for f in os.listdir(self.project_directory) # 遍历项目目录下的所有文件
        ) # 项目目录下的所有文件拼接成字符串

        return Template(system_prompt_template).substitute(
            operating_system=self.get_operating_system_name(),
            tool_list=tool_list,
            file_list=file_list
        )

    def _call_model(self, messages: list[dict]):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=True
        )
        content_text = ""
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if getattr(delta, "content", None):
                content_text += delta.content
            if getattr(delta, "reasoning_content", None):
                content_text += delta.reasoning_content
        return content_text

    def parse_action(self, code_str: str) -> Tuple[str, List[str]]:
        """ 解析代码字符串, 返回工具名称和参数列表 """
        # 使用正则表达式匹配工具名称和参数列表
        match = re.match(r'(\w+)\((.*)\)', code_str, re.DOTALL) # 匹配工具名称和参数列表
        if not match:
            raise ValueError(f"无法解析代码字符串: {code_str}")

        func_name = match.group(1)
        args_str = match.group(2)

        # 手动解析参数，特别处理包含多行内容的字符串
        args = []
        current_arg = ""
        in_string = False
        string_char = None
        i = 0
        paren_depth = 0
        
        while i < len(args_str):
            char = args_str[i]
            
            if not in_string:
                if char in ['"', "'"]:
                    in_string = True
                    string_char = char
                    current_arg += char
                elif char == '(':
                    paren_depth += 1
                    current_arg += char
                elif char == ')':
                    paren_depth -= 1
                    current_arg += char
                elif char == ',' and paren_depth == 0:
                    # 遇到顶层逗号，结束当前参数
                    args.append(self._parse_single_arg(current_arg.strip()))
                    current_arg = ""
                else:
                    current_arg += char
            else:
                current_arg += char
                if char == string_char and (i == 0 or args_str[i-1] != '\\'):
                    in_string = False
                    string_char = None
            
            i += 1
        
        # 添加最后一个参数
        if current_arg.strip():
            args.append(self._parse_single_arg(current_arg.strip()))
        
        return func_name, args

    def _parse_single_arg(self, arg_str: str) -> str:
        """ 解析单个参数 """
        # 使用正则表达式匹配参数
        arg_str = arg_str.strip() # 去除参数两端的空白字符

        # 如果是字符串字面量
        if arg_str.startswith('"') and arg_str.endswith('"') or \
            arg_str.startswith("'") and arg_str.endswith("'"): # 双引号或单引号字符串

            # 移除外层引号并处理转义字符
            inner_str = arg_str[1:-1]
            # 处理常见的转义字符
            inner_str = inner_str.replace('\\"', '"').replace("\\'", "'")
            inner_str = inner_str.replace('\\n', '\n').replace('\\t', '\t')
            inner_str = inner_str.replace('\\r', '\r').replace('\\\\', '\\')
            return inner_str
        
        # 尝试使用 ast.literal_eval 解析其他类型
        try:
            return ast.literal_eval(arg_str)
        except (SyntaxError, ValueError):
            # 如果解析失败，返回原始字符串
            return arg_str

    def get_operating_system_name(self) -> str:
        """ 获取操作系统名称 """
        os_map = {
            "Windows": "Windows",
            "Linux": "Linux",
            "Darwin": "macOS"
        }
        return os_map.get(platform.system(), "Unknown")

def read_file(file_path: str) -> str:
    """ 读取文件 """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()

def write_to_file(file_path: str, content: str):
    """ 写入文件到指定路径 """
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content.replace("\\n", "\n"))
    return "写入成功"

def append_memory(file_path: str, content: str) -> str:
    """ 追加写入记忆到文件（不存在则创建） """
    # 确保父目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True) if os.path.dirname(file_path) else None
    with open(file_path, "a", encoding="utf-8") as f:
        f.write(content)
        if not content.endswith("\n"):
            f.write("\n")
    return "记忆已追加"

def run_terminal_command(command):
    """ 运行终端命令 """
    encoding = 'gbk' if platform.system() == 'Windows' else 'utf-8'
    run_result = subprocess.run(
        command,
        shell=True,
        capture_output=True,
        text=True,
        encoding=encoding,
        errors='ignore'
    )
    return run_result.stdout if run_result.returncode == 0 else run_result.stderr

 

def stream_response(response):
    """ 流式输出响应 """
    for chunk in response:
        if not chunk.choices:
            continue
        if chunk.choices[0].delta.content:
            print(chunk.choices[0].delta.content, end="", flush=True)
        if getattr(chunk.choices[0].delta, "reasoning_content", None):
            print(chunk.choices[0].delta.reasoning_content, end="", flush=True)
    print()

@click.command() # 使用 click 装饰器，将 run 方法转换为命令行接口
@click.argument(
    'project_directory', # 项目目录
    required=False,
    type=click.Path(exists=True, file_okay=False, dir_okay=True), # 检查项目目录是否存在
) # 项目目录参数
def main(project_directory: str | None = None):
    """ 主函数 """
    if project_directory is None:
        project_directory = os.getcwd()
    project_directory = os.path.abspath(project_directory)

    tools = [read_file, write_to_file, append_memory, run_terminal_command]
    
    agent = ReActAgent(tools, "Qwen/Qwen2.5-Coder-32B-Instruct", project_directory)
    while True:
        try:
            question = input("\033[48;5;212m\033[38;5;16m 请输入你的问题: \033[0m ")
            if not question.strip():
                continue
            if question.strip().lower() in ("exit", "quit", "q"):
                print("已退出")
                break
            final_answer = agent.run(question)
            print(final_answer)
            # 自动写入记忆到当前目录 conversation_history.txt
            memory_path = os.path.join(project_directory, "conversation_history.txt")
            try:
                append_memory(
                    memory_path,
                    f"Q: {question}\nA: {final_answer}\n---"
                )
            except Exception:
                # 忽略记忆写入异常，不影响主流程
                pass
        except KeyboardInterrupt:
            print("\n已退出")
            break


if __name__ == "__main__":
    main()
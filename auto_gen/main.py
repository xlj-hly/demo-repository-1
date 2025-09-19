import json
import subprocess
from openai import OpenAI

def get_tools_from_server(server_config):
    """
    启动MCP服务器并通过STDIO获取工具列表。
    返回工具列表（原始MCP格式）。
    """
    command = server_config['command']
    args = server_config['args']
    
    # 启动服务器进程
    proc = subprocess.Popen(
        [command] + args,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,  # 行缓冲
        universal_newlines=True
    )
    
    try:
        # 发送初始化请求
        init_request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "mcp-client",
                    "version": "1.0.0"
                }
            }
        }
        proc.stdin.write(json.dumps(init_request) + '\n')
        proc.stdin.flush()
        
        # 读取初始化响应
        init_response_line = proc.stdout.readline()
        init_response = json.loads(init_response_line)
        if 'error' in init_response:
            raise Exception(f"Initialize error: {init_response['error']}")
        
        # 发送tools/list请求
        list_tools_request = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        }
        proc.stdin.write(json.dumps(list_tools_request) + '\n')
        proc.stdin.flush()
        
        # 读取工具列表响应
        tools_response_line = proc.stdout.readline()
        tools_response = json.loads(tools_response_line)
        if 'error' in tools_response:
            raise Exception(f"List tools error: {tools_response['error']}")
        
        tools = tools_response.get('result', {}).get('tools', [])
        return tools
        
    finally:
        # 关闭进程
        proc.terminate()
        proc.wait()

def main():
    # MCP服务器配置
    config = {
        "mcpServers": {
            "context7": {
                "command": "node",
                "type": "stdio",
                "args": ["D:/env/nvm/node_global/node_modules/@upstash/context7-mcp/dist/index.js"]
            },
            "sequential-thinking": {
                "command": "node",
                "type": "stdio",
                "args": ["D:/env/nvm/node_global/node_modules/@modelcontextprotocol/server-sequential-thinking/dist/index.js"]
            },
            # "browsermcp": {
            #     "command": "npx",
            #     "args": ["@browsermcp/mcp@latest"]
            # },
            # "blender": {
            #     "command": "uvx",
            #     "args": [
            #         "blender-mcp"
            #     ]
            # }
        }
    }
    
    all_tools_openai = []
    servers = config['mcpServers']
    
    # 遍历每个MCP服务器，获取工具
    for server_name, server_config in servers.items():
        try:
            print(f"正在从服务器 {server_name} 获取工具...")
            tools = get_tools_from_server(server_config)
            print(f"从 {server_name} 获取到 {len(tools)} 个工具")
            
            # 转换为OpenAI格式
            for tool in tools:
                openai_tool = {
                    "type": "function",
                    "function": {
                        "name": tool['name'],
                        "description": tool.get('description', '没有描述'),
                        "parameters": tool.get('inputSchema', {})
                    }
                }
                all_tools_openai.append(openai_tool)
                
        except Exception as e:
            print(f"从服务器 {server_name} 获取工具时出错: {e}")
            continue
    
    # 如果没有获取到任何工具，使用空列表
    if not all_tools_openai:
        print("未获取到任何工具，将使用空工具列表")
    
    # 调用LLM
    client = OpenAI(api_key="sk-ndrfuorigseeavvznwurjafdfxhcuigdoadlxsnzddfmboga", base_url="https://api.siliconflow.cn/v1")
    
    response = client.chat.completions.create(
        model="Qwen/Qwen2.5-Coder-32B-Instruct",
        messages=[{
            "role": "user",
            "content": "你可以使用什么工具，请列出来, 并且这些工具能帮助你做什么？"
        }],
        tools=all_tools_openai,
        tool_choice="auto"  # 让LLM决定是否调用工具或直接响应
    )
    
    # 输出LLM的响应
    print("\nLLM响应:")
    print(response.choices[0].message.content)

if __name__ == "__main__":
    main()
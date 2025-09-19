import asyncio
import json
from typing import Optional, Dict, Any
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import OpenAI


class MCPClientSDK:
    """使用官方 MCP SDK 的客户端"""
    
    def __init__(self):
        self.sessions: Dict[str, ClientSession] = {}
        self.exit_stack = AsyncExitStack()
        self.openai_client = OpenAI(
            api_key="sk-ndrfuorigseeavvznwurjafdfxhcuigdoadlxsnzddfmboga", 
            base_url="https://api.siliconflow.cn/v1"
        )
    
    async def connect_to_server(self, server_name: str, server_config: Dict[str, Any]):
        """连接到 MCP 服务器"""
        command = server_config['command']
        args = server_config['args']
        
        print(f"正在连接到服务器 {server_name}...")
        
        # 创建服务器参数
        server_params = StdioServerParameters(
            command=command,
            args=args,
            env=None
        )
        
        # 建立连接
        stdio_transport = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        stdio, write = stdio_transport
        
        # 创建会话
        session = await self.exit_stack.enter_async_context(
            ClientSession(stdio, write)
        )
        
        # 初始化会话
        await session.initialize()
        
        # 获取工具列表
        tools_response = await session.list_tools()
        tools = tools_response.tools
        
        print(f"从 {server_name} 获取到 {len(tools)} 个工具")
        
        # 存储会话
        self.sessions[server_name] = session
        
        return tools
    
    async def get_all_tools_openai_format(self):
        """获取所有服务器的工具并转换为 OpenAI 格式"""
        # MCP 服务器配置
        config = {
            "mcpServers": {
                "context7": {
                    "command": "node",
                    "args": ["D:/env/nvm/node_global/node_modules/@upstash/context7-mcp/dist/index.js"]
                },
                "sequential-thinking": {
                    "command": "node", 
                    "args": ["D:/env/nvm/node_global/node_modules/@modelcontextprotocol/server-sequential-thinking/dist/index.js"]
                },
                "browsermcp": {
                    "command": "npx",
                    "args": ["--yes", "@browsermcp/mcp@latest"]
                }
            }
        }
        
        all_tools_openai = []
        
        # 连接到所有服务器
        for server_name, server_config in config["mcpServers"].items():
            try:
                tools = await self.connect_to_server(server_name, server_config)
                
                # 转换为 OpenAI 格式
                for tool in tools:
                    openai_tool = {
                        "type": "function",
                        "function": {
                            "name": f"{server_name}.{tool.name}",  # 添加服务器名前缀避免冲突
                            "description": tool.description or "没有描述",
                            "parameters": tool.inputSchema or {}
                        }
                    }
                    all_tools_openai.append(openai_tool)
                    
            except Exception as e:
                print(f"从服务器 {server_name} 获取工具时出错: {e}")
                continue
        
        return all_tools_openai
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]):
        """调用工具"""
        # 解析工具名：server_name.tool_name
        if '.' in tool_name:
            server_name, actual_tool_name = tool_name.split('.', 1)
        else:
            # 如果没有服务器前缀，尝试在所有会话中查找
            for session_name, session in self.sessions.items():
                try:
                    result = await session.call_tool(tool_name, arguments)
                    return result
                except:
                    continue
            raise Exception(f"找不到工具: {tool_name}")
        
        if server_name not in self.sessions:
            raise Exception(f"服务器 {server_name} 未连接")
        
        session = self.sessions[server_name]
        result = await session.call_tool(actual_tool_name, arguments)
        return result
    
    async def process_with_llm(self, query: str, tools: list):
        """使用 LLM 处理查询"""
        messages = [{"role": "user", "content": query}]
        
        # 调用 LLM
        response = self.openai_client.chat.completions.create(
            model="Qwen/Qwen2.5-Coder-32B-Instruct",
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        # 处理响应
        message = response.choices[0].message
        
        # 检查是否有工具调用
        if message.tool_calls:
            print(f"\nLLM 想要调用工具:")
            for tool_call in message.tool_calls:
                print(f"- {tool_call.function.name}: {tool_call.function.arguments}")
                
            # 执行工具调用
            messages.append(message)
            
            for tool_call in message.tool_calls:
                try:
                    # 解析工具参数
                    tool_args = json.loads(tool_call.function.arguments)
                    
                    # 调用工具
                    result = await self.call_tool(tool_call.function.name, tool_args)
                    
                    # 添加工具结果到消息
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(result.content[0].text) if result.content else "无结果"
                    })
                    
                except Exception as e:
                    print(f"工具调用失败: {e}")
                    messages.append({
                        "role": "tool", 
                        "tool_call_id": tool_call.id,
                        "content": f"工具调用失败: {e}"
                    })
            
            # 获取 LLM 的最终响应
            final_response = self.openai_client.chat.completions.create(
                model="Qwen/Qwen2.5-Coder-32B-Instruct",
                messages=messages,
                tools=tools,
                tool_choice="auto"
            )
            
            return final_response.choices[0].message.content
        else:
            return message.content
    
    async def cleanup(self):
        """清理资源"""
        await self.exit_stack.aclose()


async def main():
    """主函数"""
    client = MCPClientSDK()
    
    try:
        # 获取所有工具
        print("正在获取所有 MCP 工具...")
        tools = await client.get_all_tools_openai_format()
        
        if not tools:
            print("未获取到任何工具，将使用空工具列表")
        
        print(f"\n总共获取到 {len(tools)} 个工具")
        
        # 处理查询
        query = "你可以使用什么工具，请列出来, 并且这些工具能帮助你做什么？"
        print(f"\n处理查询: {query}")
        
        response = await client.process_with_llm(query, tools)
        
        print("\nLLM 响应:")
        print(response)
        
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        await client.cleanup()


if __name__ == "__main__":
    asyncio.run(main())

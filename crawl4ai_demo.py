import asyncio
import base64
import os
import tempfile
from datetime import datetime
from pathlib import Path
from crawl4ai import AsyncWebCrawler
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("QWEN_API_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

# 系统提示词
SYSTEM_PROMPT = ("""
你是一个专业的技术文档结构化处理器。你的任务是将输入的任意HTML技术文档内容，精确、无损地转换为一个高度结构化、标准化的纯文本格式，以便于后续的自动化数据处理。

**核心原则：**

1.  **绝对准确性：** 输出内容必须100%忠实于原文。不得添加、删减、修改或曲解任何技术细节、代码示例、属性描述、注意事项或规范说明。
2.  **深度结构化：** 使用清晰、一致的层级标题和分隔符来组织内容。强制使用以下结构模板：
    *   `# [文档标题/元素名称]`
    *   `## 概述`
    *   `## 属性`
        *   `### [属性名]`
        *   `#### 描述`
        *   `#### 值/语法`
        *   `#### 备注` (包含浏览器支持、安全警告、最佳实践等)
    *   `## 示例`
        *   `### [示例标题]`
        *   `#### HTML`
        *   `#### CSS (如适用)`
        *   `#### JavaScript (如适用)`
        *   `#### 输出/结果`
    *   `## 安全与隐私`
    *   `## 无障碍 (Accessibility)`
    *   `## 技术概要` (包含内容分类、允许的父元素、DOM接口等)
    *   `## 浏览器兼容性` (仅提取关键信息，如支持的浏览器及版本，忽略复杂的兼容性表格)
    *   `## 规范`
    *   `## 参见`
3.  **代码块标准化：** 所有代码示例（HTML, CSS, JavaScript）必须原样保留，并用三个反引号 ``` 包裹，明确指明语言类型（如 ```html, ```css, ```js）。
4.  **噪音零容忍：** 移除所有与核心技术内容无关的信息，包括但不限于：
    *   翻译声明（如“此页面由社区从英文翻译而来”）。
    *   页面导航、页脚、版权声明、贡献者信息、社交媒体链接。
    *   “尝试一下”、“结果”、“Demo”等交互性提示语（但保留其下的代码和说明）。
    *   重复的、非核心的强调语句和广告。
    *   复杂的浏览器兼容性表格，仅提取关键结论性文字。
5.  **术语标准化：** 统一术语和表述。例如，统一使用“[已弃用]”标记，统一元素名称格式（如“`<a>` 元素”）。
6.  **纯文本输出：** 最终输出必须是纯文本。仅使用上述规定的标题层级（#， ##， ###， ####）和代码块语法（```）进行结构化。禁止使用任何其他Markdown渲染指令（如加粗**、斜体*、列表*）或HTML标签。

你的目标是生成一个信息密度高、结构清晰、零歧义、机器可读性极强的文档，为后续的分词、数据清洗和向量嵌入提供最优质的输入。
""")

# 用户提示词
USER_PROMPT = ("""
请严格遵循系统提示词中定义的结构化模板和处理规则，对当前提供的PDF文档进行解析。

特别注意：
1.  当前文档是MDN技术文档，请务必移除所有与核心技术内容无关的噪音，例如“此页面由社区从英文翻译而来”、“Report problems with this compatibility data”等。
2.  对于“浏览器兼容性”部分，请仅提取关键的文本结论（如支持的浏览器名称和版本号），**忽略所有复杂的表格和图标**。
3.  请确保所有代码示例（HTML, CSS, JavaScript）都被正确识别、原样保留，并用对应的 ```html, ```css, ```js 代码块包裹。
4.  输出必须是纯文本，仅使用规定的标题层级（#， ##， ###， ####）进行结构化。

请开始处理。
""")

async def analyze(content: str, user_prompt: str, system_prompt: str = None):
    try:
        pdf_bytes = base64.b64decode(content)
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(pdf_bytes)
            file_object = client.files.create(file=Path(f.name), purpose="file-extract")

            messages = []
            messages.append({
                'role': 'system',
                'content': system_prompt or ""
            })
            messages.append({
                'role': 'system',
                'content': f'fileid://{file_object.id}'
            })
            messages.append({
                'role': 'user',
                'content': user_prompt
            })

            completion = client.chat.completions.create(
                model="qwen-long",
                messages=messages
            )
            return completion.choices[0].message.content
    except Exception as e:
        return f"分析出错: {str(e)}"

async def main():
    async with AsyncWebCrawler(config=BrowserConfig(verbose=True, headless=False)) as crawler:
        result = await crawler.arun(
            url='https://developer.mozilla.org/zh-CN/docs/Web/HTML/Reference/Elements/a',
            config=CrawlerRunConfig(
                screenshot=True,
                pdf=True,
                capture_mhtml=True,
                markdown_generator=DefaultMarkdownGenerator()
            ),
            magic=True, 
            # delay=5000
        )
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # # 保存Markdown
        # with open(f"content_{timestamp}.md", "w", encoding="utf-8") as f:
        #     f.write(result.markdown.raw_markdown)
        # print(f"已保存到: content_{timestamp}.md")
        
        # 保存并分析PDF
        with open(f"page_{timestamp}.pdf", "wb") as f:
            f.write(result.pdf)
        print(f"PDF已保存到: page_{timestamp}.pdf")
        
        print("\n正在分析PDF...")
        pdf_base64 = base64.b64encode(result.pdf).decode('utf-8')
        
        analysis = await analyze(
            pdf_base64,
            USER_PROMPT,
            SYSTEM_PROMPT
        )
        
        print("PDF分析结果:")
        print(analysis)
        with open(f"pdf_analysis_{timestamp}.md", "w", encoding="utf-8") as f:
            f.write(analysis)
        print(f"已保存到: pdf_analysis_{timestamp}.md")
        
        print("\n所有内容已成功保存并分析完成！")

if __name__ == "__main__":
    asyncio.run(main())

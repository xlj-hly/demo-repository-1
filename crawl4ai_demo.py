import asyncio
import base64
import json
import tempfile
from datetime import datetime
from pathlib import Path
from crawl4ai import AsyncWebCrawler
from crawl4ai.async_configs import BrowserConfig, CrawlerRunConfig
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from openai import OpenAI

client = OpenAI(
    api_key="sk-b5efae40a6a440e3a522cb14b1755655",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

async def analyze(content: str, content_type: str, prompt: str):
    try:
        if content_type == "application/pdf":
            pdf_bytes = base64.b64decode(content)
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
                f.write(pdf_bytes)
                file_object = client.files.create(file=Path(f.name), purpose="file-extract")
                completion = client.chat.completions.create(
                    model="qwen-long",
                    messages=[
                        {'role': 'system', 'content': f'fileid://{file_object.id}'},
                        {'role': 'user', 'content': prompt}
                    ]
                )
                return completion.choices[0].message.content
        else:
            completion = client.chat.completions.create(
                model="qwen-vl-plus",
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{content_type};base64,{content}"}}
                    ]
                }]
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
            magic=True, delay=5000
        )
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存Markdown
        with open(f"content_{timestamp}.md", "w", encoding="utf-8") as f:
            f.write(result.markdown.raw_markdown)
        print(f"已保存到: content_{timestamp}.md")
        
        # # 保存并分析截图
        # with open(f"screenshot_{timestamp}.png", "wb") as f:
        #     f.write(base64.b64decode(result.screenshot))
        # print(f"截图已保存到: screenshot_{timestamp}.png")
        
        # print("\n正在分析截图...")
        # analysis = await analyze(result.screenshot, "image/png", "请详细分析这个网页截图，包括页面布局、主要内容、设计风格等")
        # print("截图分析结果:")
        # print(analysis)
        # with open(f"screenshot_analysis_{timestamp}.txt", "w", encoding="utf-8") as f:
        #     f.write(analysis)
        # print(f"已保存到: screenshot_analysis_{timestamp}.txt")
        
        # 保存并分析PDF
        with open(f"page_{timestamp}.pdf", "wb") as f:
            f.write(result.pdf)
        print(f"PDF已保存到: page_{timestamp}.pdf")
        
        print("\n正在分析PDF...")
        pdf_base64 = base64.b64encode(result.pdf).decode('utf-8')
        analysis = await analyze(pdf_base64, "application/pdf", "请分析这个PDF文档的内容结构、主要信息和格式特点")
        print("PDF分析结果:")
        print(analysis)
        with open(f"pdf_analysis_{timestamp}.txt", "w", encoding="utf-8") as f:
            f.write(analysis)
        print(f"已保存到: pdf_analysis_{timestamp}.txt")
        
        # # 保存MHTML
        # with open(f"page_{timestamp}.mhtml", "w", encoding="utf-8") as f:
        #     f.write(result.mhtml)
        # print(f"已保存到: page_{timestamp}.mhtml")
        
        # # 保存链接和媒体信息
        # with open(f"links_{timestamp}.json", "w", encoding="utf-8") as f:
        #     json.dump({
        #         "internal_links": result.links.get("internal", []),
        #         "external_links": result.links.get("external", [])
        #     }, f, ensure_ascii=False, indent=2)
        # print(f"已保存到: links_{timestamp}.json")
        
        # with open(f"media_{timestamp}.json", "w", encoding="utf-8") as f:
        #     json.dump(result.media, f, ensure_ascii=False, indent=2)
        # print(f"已保存到: media_{timestamp}.json")
        
        print("\n所有内容已成功保存并分析完成！")

if __name__ == "__main__":
    asyncio.run(main())

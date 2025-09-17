# 视觉模型集成配置说明

## 功能概述

本项目已成功集成阿里云百炼平台的视觉模型，实现了以下功能：

- 🖼️ **网页截图捕获**：自动截取网页完整截图
- 📄 **PDF生成**：将网页转换为PDF格式
- 🌐 **MHTML快照**：保存完整的网页快照（包含所有资源）
- 🤖 **AI视觉分析**：使用通义千问视觉模型分析截图和PDF内容
- 📝 **结构化数据提取**：提取链接、媒体等结构化信息

## 环境配置

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 设置API密钥

在运行程序前，需要设置阿里云百炼的API密钥：

#### 方法一：环境变量（推荐）
```bash
# Windows PowerShell
$env:DASHSCOPE_API_KEY="your-api-key-here"

# Windows CMD
set DASHSCOPE_API_KEY=your-api-key-here

# Linux/Mac
export DASHSCOPE_API_KEY="your-api-key-here"
```

#### 方法二：直接修改代码
在 `crawl4ai_demo.py` 第133行修改：
```python
api_key = "your-actual-api-key-here"  # 替换为您的实际API密钥
```

### 3. 获取API密钥

1. 访问 [阿里云百炼控制台](https://bailian.console.aliyun.com/)
2. 登录您的阿里云账号
3. 在API管理页面创建API密钥
4. 复制生成的API密钥

## 使用方法

### 基本使用

```bash
python crawl4ai_demo.py
```

### 自定义配置

您可以修改 `crawl4ai_demo.py` 中的以下配置：

```python
# 修改目标URL
url='https://your-target-website.com'

# 修改浏览器配置
browser_config = BrowserConfig(
    verbose=True,        # 显示详细日志
    headless=False,     # 是否无头模式
)

# 修改爬虫配置
run_config = CrawlerRunConfig(
    screenshot=True,        # 启用截图
    pdf=True,              # 启用PDF生成
    capture_mhtml=True,    # 启用MHTML捕获
    markdown=True,         # 启用Markdown生成
)
```

## 输出文件

程序运行后会在当前目录生成以下文件：

- `content_YYYYMMDD_HHMMSS.md` - 网页Markdown内容
- `screenshot_YYYYMMDD_HHMMSS.png` - 网页截图
- `screenshot_analysis_YYYYMMDD_HHMMSS.txt` - 截图AI分析结果
- `page_YYYYMMDD_HHMMSS.pdf` - 网页PDF文件
- `pdf_analysis_YYYYMMDD_HHMMSS.txt` - PDF AI分析结果
- `page_YYYYMMDD_HHMMSS.mhtml` - 网页MHTML快照
- `links_YYYYMMDD_HHMMSS.json` - 链接信息
- `media_YYYYMMDD_HHMMSS.json` - 媒体信息

## 视觉模型功能

### 截图分析
- 分析网页布局和设计风格
- 识别页面主要内容和结构
- 提供视觉设计建议

### PDF分析
- 分析PDF文档内容结构
- 提取关键信息和格式特点
- 提供文档理解建议

## 高级配置

### 自定义分析提示词

您可以修改分析提示词以获得更具体的分析结果：

```python
# 截图分析
screenshot_analysis = await analyzer.analyze_screenshot(
    result.screenshot, 
    "请分析这个网页的用户体验设计，包括色彩搭配、布局合理性、交互元素等"
)

# PDF分析
pdf_analysis = await analyzer.analyze_pdf(
    result.pdf,
    "请提取这个PDF文档中的关键数据和重要信息"
)
```

### 支持的视觉模型

当前配置使用 `qwen-vl-plus` 模型，您也可以尝试其他模型：

- `qwen-vl-plus` - 通义千问视觉增强版（推荐）
- `qwen-vl-max` - 通义千问视觉最大版
- `qwen-vl` - 通义千问视觉基础版

## 故障排除

### 常见问题

1. **API密钥错误**
   - 确保API密钥正确设置
   - 检查API密钥是否有效且有足够额度

2. **网络连接问题**
   - 确保网络连接正常
   - 检查防火墙设置

3. **依赖安装问题**
   - 确保所有依赖已正确安装
   - 尝试使用虚拟环境

### 调试模式

启用详细日志输出：
```python
browser_config = BrowserConfig(
    verbose=True,  # 启用详细日志
)
```

## 技术架构

```
网页爬取 → 内容捕获 → 视觉分析 → 结果保存
    ↓           ↓          ↓         ↓
 Crawl4AI → 截图/PDF → 阿里云百炼 → 本地文件
```

## 注意事项

1. 请遵守目标网站的robots.txt和使用条款
2. 合理使用API，避免超出配额限制
3. 注意保护用户隐私和数据安全
4. 建议在测试环境中先验证功能

## 更新日志

- v1.0.0: 初始版本，支持基本的视觉分析功能
- 集成crawl4ai和阿里云百炼视觉模型
- 支持截图、PDF、MHTML等多种格式捕获和分析

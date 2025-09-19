import re

text = '<tool_call name="get_current_time">\n<tool_call>'
pattern = r'<tool_call\s+name="([^"]+)"\s*>\s*(.*?)\s*<tool_call>'

match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)
if match:
    print("✅ 匹配成功！")
    print("工具名:", match.group(1))
    print("参数内容:", repr(match.group(2)))
else:
    print("❌ 匹配失败！")

    # sk-ndrfuorigseeavvznwurjafdfxhcuigdoadlxsnzddfmboga
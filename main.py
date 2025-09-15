import whisper
from pathlib import Path

# 加载预训练的Whisper模型，使用medium版本进行语音识别
print("🔄 加载Whisper模型...")
model = whisper.load_model("model/medium.pt")

# 获取所有mp4文件
mp4_files = list(Path("downloads").glob("*.mp4"))
print(f"📁 找到 {len(mp4_files)} 个MP4文件")

# 遍历downloads文件夹中的所有mp4视频文件，逐个进行语音识别处理
for i, mp4_file in enumerate(mp4_files, 1):
    print(f"\n🎬 处理文件 {i}/{len(mp4_files)}: {mp4_file.name}")
    
    # 使用transcribe方法处理完整的音频文件，支持任意长度，显示详细进度
    result = model.transcribe(str(mp4_file), verbose=True) # 添加verbose=True参数，Whisper 内部的详细处理信息
    
    # 将识别出的文本内容保存到与视频同名的txt文件中
    with open(mp4_file.with_suffix('.txt'), 'w', encoding='utf-8') as f:
        
        # # 1) 写入原始文本
        # f.write(result["text"])

        # 2) 写入每个段落后加逗号，每5句加个换行
        # 循环result["segments"]，每个段落后加逗号，每5句加个换行
        # enumerate 用来给可迭代对象（如列表、元组等）添加索引
        for i, segment in enumerate(result["segments"]):
            text = segment['text']
            # 写入文本并添加逗号
            f.write(f"{text},")
            # 每5句添加一个换行符（i从0开始，所以用i+1）
            if (i + 1) % 5 == 0:
                f.write("\n")
    
    print(f"✅ 完成: {mp4_file.with_suffix('.txt').name}")

print(f"\n🎉 批量处理完成！共处理 {len(mp4_files)} 个文件")
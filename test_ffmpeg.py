#!/usr/bin/env python3
import subprocess

# 使用 ffmpeg.exe 分离 test.mp4 的音频
subprocess.run([
    "ffmpeg.exe", 
    "-i", "test.mp4", 
    "-vn", 
    "-acodec", "mp3", 
    "test.mp3"
])

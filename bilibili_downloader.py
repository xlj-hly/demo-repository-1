#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
B站视频批量下载工具
使用 bilibili-api 库下载 bv.txt 中的视频
"""

import asyncio
import json
import os
import subprocess
from pathlib import Path

from bilibili_api import video, HEADERS, get_client


class BilibiliDownloader:
    def __init__(self, download_dir: str = "downloads"):
        """
        初始化下载器
        
        Args:
            download_dir: 下载目录
        """
        self.ffmpeg_path = "ffmpeg.exe"  # 直接使用根目录的 ffmpeg.exe
        self.download_dir = Path(download_dir)
        self.download_dir.mkdir(exist_ok=True)
        
    async def download_file(self, url: str, output_path: str, description: str = "文件"):
        """
        下载文件
        
        Args:
            url: 下载链接
            output_path: 输出路径
            description: 描述信息
        """
        try:
            dwn_id = await get_client().download_create(url, HEADERS)
            downloaded_bytes = 0
            total_bytes = get_client().download_content_length(dwn_id)
            
            with open(output_path, "wb") as file:
                while True:
                    chunk = await get_client().download_chunk(dwn_id)
                    if not chunk:
                        break
                    downloaded_bytes += file.write(chunk)
                    print(f"\r{description} - {os.path.basename(output_path)} [{downloaded_bytes} / {total_bytes}]", end="", flush=True)
                    if downloaded_bytes >= total_bytes:
                        break
            print()  # 换行
            return True
        except Exception as e:
            print(f"\n❌ 下载失败: {e}")
            return False
    
    async def download_video(self, bvid: str) -> bool:
        """
        下载单个视频
        
        Args:
            bvid: 视频 BV 号
            
        Returns:
            bool: 下载是否成功
        """
        try:
            print(f"\n🎬 开始下载视频: {bvid}")
            
            # 创建视频对象
            v = video.Video(bvid=bvid)
            
            # 获取视频信息
            info = await v.get_info()
            title = info.get('title', bvid)
            print(f"📺 视频标题: {title}")
            
            # 清理文件名中的非法字符
            safe_title = "".join(c for c in title if c.isalnum() or c in (' ', '-', '_', '.')).strip()
            if not safe_title:
                safe_title = bvid
            
            # 获取下载链接
            download_url_data = await v.get_download_url(0)
            
            # 解析下载信息
            detector = video.VideoDownloadURLDataDetecter(data=download_url_data)
            
            # 检测最佳流
            streams = detector.detect_best_streams(
                video_max_quality=video.VideoQuality._1080P,
                audio_max_quality=video.AudioQuality._192K,
                no_dolby_audio=True,
                no_dolby_video=True,
                no_hdr=True,
                no_hires=True,
            )
            
            output_path = self.download_dir / f"{safe_title}.mp4"
            
            # 检查是否已存在
            if output_path.exists():
                print(f"⏭️  视频已存在，跳过: {output_path}")
                return True
            
            # 根据流类型下载
            if detector.check_video_and_audio_stream():
                # MP4 流（视频和音频分离）
                print("📥 检测到 MP4 流，开始下载...")
                
                video_temp = self.download_dir / f"{bvid}_video_temp.m4s"
                audio_temp = self.download_dir / f"{bvid}_audio_temp.m4s"
                
                # 下载视频流
                video_success = await self.download_file(streams[0].url, str(video_temp), "视频流")
                if not video_success:
                    return False
                
                # 下载音频流
                audio_success = await self.download_file(streams[1].url, str(audio_temp), "音频流")
                if not audio_success:
                    return False
                
                # 使用 FFmpeg 合并
                print("🔧 正在合并视频和音频...")
                cmd = [
                    self.ffmpeg_path,
                    "-i", str(video_temp),
                    "-i", str(audio_temp),
                    "-vcodec", "copy",
                    "-acodec", "copy",
                    "-y",
                    str(output_path)
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore')
                
                # 清理临时文件
                video_temp.unlink(missing_ok=True)
                audio_temp.unlink(missing_ok=True)
                
                if result.returncode != 0:
                    print(f"❌ FFmpeg 合并失败: {result.stderr}")
                    return False
                    
            else:
                # FLV 流（音视频合并）
                print("📥 检测到 FLV 流，开始下载...")
                
                flv_temp = self.download_dir / f"{bvid}_temp.flv"
                
                # 下载 FLV 流
                flv_success = await self.download_file(streams[0].url, str(flv_temp), "FLV 音视频流")
                if not flv_success:
                    return False
                
                # 使用 FFmpeg 转换
                print("🔧 正在转换视频格式...")
                cmd = [
                    self.ffmpeg_path,
                    "-i", str(flv_temp),
                    "-y",
                    str(output_path)
                ]
                result = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='ignore')
                
                # 清理临时文件
                flv_temp.unlink(missing_ok=True)
                
                if result.returncode != 0:
                    print(f"❌ FFmpeg 转换失败: {result.stderr}")
                    return False
            
            print(f"✅ 下载完成: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ 下载视频 {bvid} 时出错: {e}")
            return False
    
    async def download_videos_from_file(self, bv_file: str) -> None:
        """
        从文件批量下载视频
        
        Args:
            bv_file: 包含 BV 号的文件路径
        """
        try:
            # 读取 BV 号列表
            with open(bv_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                
            # 尝试解析 JSON 格式
            try:
                bv_list = json.loads(content)
            except json.JSONDecodeError:
                # 如果不是 JSON，按行分割
                bv_list = [line.strip() for line in content.split('\n') if line.strip()]
            
            print(f"📋 找到 {len(bv_list)} 个视频")
            
            success_count = 0
            failed_count = 0
            
            for i, bvid in enumerate(bv_list, 1):
                print(f"\n{'='*50}")
                print(f"📊 进度: {i}/{len(bv_list)}")
                
                if await self.download_video(bvid):
                    success_count += 1
                else:
                    failed_count += 1
                
                # 添加延迟避免请求过快
                if i < len(bv_list):
                    print("⏳ 等待 2 秒...")
                    await asyncio.sleep(2)
            
            print(f"\n{'='*50}")
            print(f"🎉 下载完成!")
            print(f"✅ 成功: {success_count} 个")
            print(f"❌ 失败: {failed_count} 个")
            
        except FileNotFoundError:
            print(f"❌ 文件不存在: {bv_file}")
        except Exception as e:
            print(f"❌ 读取文件时出错: {e}")


async def main(bv_file: str):
    """主函数"""
    print("🚀 B站视频批量下载工具")
    print("=" * 50)
    
    # 创建下载器（直接使用根目录的 ffmpeg.exe）
    downloader = BilibiliDownloader()
    
    # 开始下载
    if not os.path.exists(bv_file):
        print(f"❌ 找不到文件: {bv_file}")
        return
    
    await downloader.download_videos_from_file(bv_file)


if __name__ == "__main__":
    bv_file = input("请输入包含 BV 号的文件名（如 bv.txt）: ").strip()
    try:
        asyncio.run(main(bv_file))
    except KeyboardInterrupt:
        print("\n\n⏹️  用户中断下载")
    except Exception as e:
        print(f"\n❌ 程序出错: {e}")

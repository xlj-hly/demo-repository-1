import re
import json
import os
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
import time
import urllib.parse

# 配置变量
MAX_NO_CONTENT_RETRIES = 2  # 连续无新内容的最大重试次数
MAX_NO_CONTENT_PAGES = 3    # 连续无新内容页面的最大数量
OUTPUT_FILE = 'bv_vip.txt'  # 输出文件名

def process_page_content(driver, all_bvids: set, video_card_selector: str, page_num: int = 1) -> bool:
    """处理页面内容：滚动并提取BV号，返回是否有新内容"""
    print(f"🔄 开始处理第 {page_num} 页...")
    
    last_height = 0
    scroll_attempts_without_new_content = 0
    page_has_new_bvids = False
    
    while True:
        # 滚动到底部
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(1.5)
        
        # 检查页面高度变化
        new_height = driver.execute_script("return document.body.scrollHeight")
        
        if new_height == last_height:
            scroll_attempts_without_new_content += 1
            print(f"⏳ 第 {scroll_attempts_without_new_content} 次滚动，页面无新内容 ({scroll_attempts_without_new_content}/{MAX_NO_CONTENT_RETRIES})")
            
            if scroll_attempts_without_new_content >= MAX_NO_CONTENT_RETRIES:
                print(f"🛑 连续 {MAX_NO_CONTENT_RETRIES} 次无新内容，停止滚动")
                break
                
            time.sleep(2)
        else:
            last_height = new_height
            scroll_attempts_without_new_content = 0
        
        current_bvids = extract_bvids_with_selector(driver.page_source, video_card_selector)
        new_bvids = current_bvids - all_bvids
        
        if new_bvids:
            print(f"🔄 发现 {len(new_bvids)} 个新 BV 号")
            all_bvids.update(new_bvids)
            page_has_new_bvids = True
            save_new_bvids(new_bvids)
    
    print(f"✅ 第 {page_num} 页处理完成！")
    return page_has_new_bvids

def save_new_bvids(new_bvids: set) -> None:
    """保存新发现的 BV 号到文件"""
    existing_bvids = set()
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
            existing_bvids = set(json.load(f))
    
    existing_bvids.update(new_bvids)
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(sorted(list(existing_bvids)), f, ensure_ascii=False, indent=4)

def start_browser_and_wait() -> webdriver.Chrome:
    """启动浏览器并等待用户手动操作"""
    chrome_options = Options()
    chrome_options.add_argument('--no-sandbox')
    chrome_options.add_argument('--disable-dev-shm-usage')
    chrome_options.add_argument('--disable-gpu')
    chrome_options.add_argument('--remote-debugging-port=9222')  # 启用调试模式
    chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36')
    chrome_options.add_experimental_option('excludeSwitches', ['enable-logging'])
    chrome_options.add_experimental_option('useAutomationExtension', False)
    
    print("🌐 启动浏览器...")
    driver = webdriver.Chrome(options=chrome_options)
    
    # 让用户先手动操作浏览器
    print("🌐 浏览器已启动，请手动操作：")
    print("   1. 登录 B站")
    print("   2. 可以停留在任意页面")
    print("   3. 操作完成后，按回车键继续")
    input("按回车键继续...")
    
    return driver

def build_paginated_url(base_url: str, page_num: int) -> str:
    """构建分页URL"""
    if page_num == 1:
        return base_url
    
    offset = (page_num - 1) * 24
    if '&page=' in base_url:
        base = base_url.split('&page=')[0]
        return f"{base}&page={page_num}&o={offset}"
    else:
        return f"{base_url}&page={page_num}&o={offset}"

def extract_bvids_with_selenium(driver: webdriver.Chrome, url: str) -> list:
    """使用已启动的浏览器在新标签页中滚动加载获取所有 BV 号"""
    try:
        # 打开新标签页
        driver.execute_script("window.open('');")
        # 切换到新标签页
        driver.switch_to.window(driver.window_handles[-1])
        
        all_bvids = set()
        page_num = 1
        consecutive_empty_pages = 0
        
        while True:
            paginated_url = build_paginated_url(url, page_num)
            
            print(f"🌐 访问第 {page_num} 页")
            driver.get(paginated_url)
            time.sleep(2)
            
            video_card_selector = detect_most_common_data_v_selector(driver.page_source)
            has_new_content = process_page_content(driver, all_bvids, video_card_selector, page_num)
            
            if has_new_content:
                consecutive_empty_pages = 0
            else:
                consecutive_empty_pages += 1
                print(f"📄 第 {page_num} 页无新内容 ({consecutive_empty_pages}/{MAX_NO_CONTENT_PAGES})")
                
                if consecutive_empty_pages >= MAX_NO_CONTENT_PAGES:
                    print(f"🛑 连续 {MAX_NO_CONTENT_PAGES} 页无新内容，停止获取")
                    break
            
            page_num += 1
        
        print(f"✅ 提取完成！共获取 {len(all_bvids)} 个 BV 号")
        return sorted(list(all_bvids))
        
    except Exception as e:
        print(f"Selenium 提取失败: {e}")
        return []

def detect_most_common_data_v_selector(page_source: str) -> str:
    """检测页面上出现最多的 data-v 属性（通常是视频卡片）"""
    soup = BeautifulSoup(page_source, 'html.parser')
    data_v_counts = {}
    
    for element in soup.find_all():
        for attr_name in element.attrs.keys():
            if attr_name.startswith('data-v-'):
                data_v_counts[attr_name] = data_v_counts.get(attr_name, 0) + 1
    
    if data_v_counts:
        return max(data_v_counts.items(), key=lambda x: x[1])[0]
    
    return None

def extract_bvids_with_selector(page_source: str, video_card_selector: str) -> set:
    """使用指定的选择器从页面源码中提取 BV 号"""
    soup = BeautifulSoup(page_source, 'html.parser')
    bvids = set()
    
    all_cards = soup.find_all('div', {video_card_selector: True})
    
    for card in all_cards:
        data_v_attrs = [attr for attr in card.attrs.keys() if attr.startswith('data-v-')]
        if len(data_v_attrs) != 1 or video_card_selector not in data_v_attrs:
            continue
            
        for link in card.find_all('a', href=True):
            href = link['href']
            if '/video/BV' in href:
                match = re.search(r'BV([A-Za-z0-9]+)', href)
                if match:
                    bvids.add(f"BV{match.group(1)}")
    
    return bvids

def print_usage_instructions():
    """打印使用说明"""
    print("=" * 60)
    print("🎯 BV 号提取工具 - 使用说明")
    print("=" * 60)
    print()
    print("🚀 程序将启动浏览器，您可以先手动操作")
    print("   注意：浏览器启动后，您可以手动登录和导航\n")
    print("🔍 搜索功能:")
    print("   支持输入关键词搜索特定主题的 BV 号")
    print("   例如：军事、科技、美食、游戏等\n")
    print("=" * 60)

if __name__ == "__main__":
    print_usage_instructions()
    
    driver = None
    try:
        driver = start_browser_and_wait()
        
        while True:
            try:
                keyword = input("请输入搜索关键词 (例如：军事、科技、美食等，ctrl+c退出): ").strip()
                if keyword:
                    break
                print("❌ 请输入有效的关键词")
            except KeyboardInterrupt:
                print("\n👋 程序已退出")
                break
                
        if keyword:
            encoded_keyword = urllib.parse.quote(keyword)
            url = f"https://search.bilibili.com/all?keyword={encoded_keyword}"
            print(f"🔍 搜索关键词: {keyword}")
            print(f"🌐 搜索地址: {url}")
            
            print("\n🚀 开始自动提取 BV 号...")
            bvids = extract_bvids_with_selenium(driver, url)
            
            print(f"📊 最终汇总：共获取 {len(bvids)} 个 BV 号")
            print("✅ 程序执行完成！")
            
    except Exception as e:
        print(f"❌ 程序执行失败: {e}")
    finally:
        if driver:
            print("🔒 关闭浏览器...")
            driver.quit()
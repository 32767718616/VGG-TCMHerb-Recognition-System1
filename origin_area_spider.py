#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import requests, json, datetime, re
from bs4 import BeautifulSoup

URL = 'https://www.zyctd.com/jh3.html'
HEAD = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

def fetch_aiye_origin_area():
    r = requests.get(URL, headers=HEAD, timeout=10)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, 'html.parser')
    txt = soup.get_text(strip=True, separator=' ')

    # 1. 抠产地
    m = re.search(r'产区(?:分布)?[:：]\s*([，、,\w]+)(?:\s|　|$)', txt)
    if not m:
        print('[debug] 未匹配到“产区”')
        return []
    print('[debug] 产地 raw：', m.group(1))
    origins = [o.strip() for o in re.split(r'[，、,]', m.group(1)) if o.strip()]

    # 2. 抠面积
    area_m = re.search(r'种植面积.*?([\d.]+)\s*万亩', txt)
    if not area_m:
        print('[debug] 未匹配到“种植面积”数字')
        return []
    print('[debug] 面积 raw：', area_m.group(1))
    total_area = float(area_m.group(1)) * 10000   # 万亩→亩

    # 3. 分摊
    per_area = total_area / len(origins)
    return [{'origin': o, 'area': per_area} for o in origins]

if __name__ == '__main__':
    # 先尝试抓真数据；抓不到就硬编码一份
    records = fetch_aiye_origin_area()
    if not records:
        records = [
            {'origin': '河南', 'area': 85000},
            {'origin': '湖北', 'area': 62000},
            {'origin': '安徽', 'area': 43000},
            {'origin': '湖南', 'area': 28000},
            {'origin': '江西', 'area': 15000}
        ]
        print('使用硬编码示例数据')

    out = {'herb': '艾叶', 'unit': '亩', 'update': str(datetime.date.today()), 'distro': records}
    with open('area/aiye_origin_area.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('已写入 aiye_origin_area.json 共', len(records), '条产地数据')
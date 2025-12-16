#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import requests, json, datetime, re
from bs4 import BeautifulSoup

URL = 'https://www.zyctd.com/jh3.html'   # 就是你正在看的页面
HEAD = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}

def fetch_aiye_trend():
    r = requests.get(URL, headers=HEAD, timeout=10)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, 'html.parser')

    # === 用宽松方式定位表格 ===
    table = soup.find('table')
    while table:
        if '艾叶' in table.get_text(strip=True):
            break
        table = table.find_next('table')
    if not table:
        print('未找到含“艾叶”的表格')
        return []

    trend = []
    for tr in table.select('tr')[1:]:          # 跳过表头
        tds = tr.find_all('td')
        if len(tds) < 3:
            continue
        spec   = tds[0].get_text(strip=True)
        market = tds[1].get_text(strip=True)
        price_txt = tds[2].get_text(strip=True)
        price = float(re.search(r'[\d.]+', price_txt).group())
        date = datetime.date.today().strftime('%Y-%m-%d')
        trend.append({'date': date, 'price': price, 'spec': spec, 'market': market})
    return trend

if __name__ == '__main__':
    trend = fetch_aiye_trend()
    out = {'herb': '艾叶', 'unit': '元/公斤', 'update': str(datetime.date.today()), 'trend': trend}
    with open('price/aiye_trend.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print('已写入 aiye_trend.json 共', len(trend), '条')
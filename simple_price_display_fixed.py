#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修正的简单价格显示模块
解决编码问题
"""

# 基于中草药行情.txt的真实价格数据
HERB_PRICE_DATA = {
    '艾叶': {
        'price': '7.80-8.00',
        'unit': '元/公斤',
        'origin': '河南',
        'spec': '统货',
        'markets': {
            '亳州': '7.80',
            '安国': '8.00',
            '成都': '8.50',
            '玉林': '8.00',
            '廉桥': '8.00',
            '普宁': '8.00'
        }
    },
    '百合': {
        'price': '78.00-200.00',
        'unit': '元/公斤',
        'origin': '安徽/湖南/甘肃',
        'spec': '统货/选货/优质',
        'markets': {
            '亳州': '78.00',
            '安国': '75.00',
            '成都': '78.00',
            '玉林': '78.00',
            '廉桥': '75.00',
            '普宁': '78.00'
        }
    },
    '苍术': {
        'price': '90.00-110.00',
        'unit': '元/公斤',
        'origin': '内蒙古',
        'spec': '半撞皮/光货',
        'markets': {
            '亳州': '90.00',
            '安国': '90.00',
            '成都': '90.00',
            '玉林': '90.00',
            '廉桥': '90.00',
            '普宁': '90.00'
        }
    },
    '党参': {
        'price': '88.20',
        'unit': '元/公斤',
        'origin': '甘肃',
        'spec': '白条党',
        'markets': {
            '亳州': '88.00',
            '安国': '88.00',
            '成都': None,
            '玉林': '88.00',
            '廉桥': '88.00',
            '普宁': '89.00'
        }
    },
    '枸杞': {
        'price': '48.00-70.00',
        'unit': '元/公斤',
        'origin': '青海/宁夏',
        'spec': '280粒/选货',
        'markets': {
            '亳州': '46.00',
            '安国': '48.00',
            '成都': '50.00',
            '玉林': '48.00',
            '廉桥': '46.00',
            '普宁': '48.00'
        }
    },
    '僵蚕': {
        'price': '120.00-135.00',
        'unit': '元/公斤',
        'origin': '广西/四川',
        'spec': '统货',
        'markets': {
            '亳州': '120.00',
            '安国': '120.00',
            '成都': '120.00',
            '玉林': '120.00',
            '廉桥': '120.00',
            '普宁': '120.00'
        }
    }
}

def get_price_info(herb_name):
    """获取价格信息"""
    # 名称映射
    name_mapping = {
        '艾叶': '艾叶',
        'aiye': '艾叶',
        '百合': '百合',
        'baihe': '百合',
        '苍术': '苍术',
        'cangzhu': '苍术',
        '党参': '党参',
        'dangshen': '党参',
        '枸杞': '枸杞',
        'gouqi': '枸杞',
        '僵蚕': '僵蚕',
        'jiangcan': '僵蚕'
    }

    normalized_name = name_mapping.get(herb_name, herb_name)

    if normalized_name in HERB_PRICE_DATA:
        return HERB_PRICE_DATA[normalized_name]
    else:
        return None

def format_price_display(price_info):
    """格式化价格显示"""
    if not price_info:
        return ""

    price_range = price_info['price']
    unit = price_info['unit']
    origin = price_info['origin']
    spec = price_info['spec']

    markets = price_info.get('markets', {})
    market_prices = []
    for market_name, price in markets.items():
        if price is not None:
            market_prices.append(f"{market_name}: {price}元")

    result = f"产地：{origin} | 规格：{spec} | 价格：{price_range} {unit}"

    if market_prices:
        result += f" | 市场：{', '.join(market_prices[:3])}等"  # 只显示前3个市场

    return result

def test_simple_price():
    """测试简单价格显示"""
    print("中草药价格信息测试（修正版）")
    print("=" * 50)

    # 测试中草药
    test_herbs = ['艾叶', '百合', '苍术', '党参', '枸杞', '僵蚕']

    for herb in test_herbs:
        price_info = get_price_info(herb)
        if price_info:
            display = format_price_display(price_info)
            print(f"  {herb}: {display}")
        else:
            print(f"  {herb}: 无价格数据")

    print(f"\n价格数据说明:")
    print(f"  数据来源：中草药行情.txt")
    print(f"  覆盖市场：亳州、安国、成都、玉林、廉桥、普宁")
    print(f"  价格类型：主要中药材市场价格")
    print(f"  使用提示：价格仅供参考，实际交易请以当地市场为准")

if __name__ == "__main__":
    test_simple_price()
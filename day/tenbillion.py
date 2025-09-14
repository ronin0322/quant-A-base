import duckdb
import pandas as pd
import numpy as np
from datetime import datetime
from fivebillion import StockFilter

if __name__ == "__main__":
    db_path = "../stock_lday_data.duckdb"
    blacklist_file = "../filter/blacklist.txt"
    
    analyzer = StockFilter(db_path,10000000000)
    try:
        analyzer.load_blacklist(blacklist_file)
        analyzer.filter_blacklist()
        analyzer.filter_volume()  # 筛选“成交额超过50亿后10天内有数据”的股票
        spike_dates = analyzer.find_volume_spike_dates()  # 获取成交额达标后10天内的日期
        
        print("\n成交额达标后10天内日期示例:")
        if not spike_dates.empty:
            print(spike_dates.head())
        else:
            print("未找到符合条件的日期（无有效股票或无成交额达标数据）")
        
        # 可选：过滤成交额达标日当天的涨跌幅
        # analyzer.filter_spike_day_return(min_return=5)
        
        if spike_dates.empty:
            print("\n无有效日期数据，跳过涨跌幅计算")
        else:
            return_results = analyzer.calculate_return_after_spike()  # 计算后续10天涨跌幅
            print("\n涨跌幅结果示例（含1d高低价差值幅度）:")
            print(return_results[['stock_code', 'spike_date', '1d_open_return(%)', '1d_high_low_range(%)', '1d_return(%)']].head())
            
            if not return_results.empty:
                return_results.to_csv("tenbillion.csv", index=False)
                print("\n结果已保存至 tenbillion.csv（含1d_high_low_range(%)列）")
    finally:
        analyzer.close()

import duckdb
import pandas as pd
import numpy as np
from datetime import datetime

class StockFilter:
    def __init__(self, db_path, day_num = 30):
        """初始化数据库连接，添加开盘价和股票类型过滤逻辑"""
        self.conn = duckdb.connect(db_path)
        self.filtered_stocks = None
        self.trading_dates = self._load_trading_dates()
        # 保留：预加载开盘价、收盘价、最高价、最低价（日线数据直接取当日值）
        self.price_cache = self._preload_prices()
        self.day_num = day_num  # 连续MA10>MA14的天数要求（可自定义）
        
    def _load_trading_dates(self):
        """保留：仅加载6/0/3开头（排除688科创板）、开盘价≤1000的股票"""
        query = """
        SELECT DISTINCT 
            stock_code, 
            DATE_TRUNC('day', datetime) AS trade_date
        FROM stock_minute_data
        WHERE 
            open_price <= 1000  -- 过滤高价股
            AND open_price > 0  -- 过滤开盘价为0的无效数据
            AND (
                (stock_code LIKE '6%' AND stock_code NOT LIKE '688%')  -- 沪市A股（排除科创板）
                OR stock_code LIKE '3%'  -- 创业板
                OR stock_code LIKE '0%'  -- 深市A股              
            )
        ORDER BY stock_code, trade_date
        """
        df = self.conn.execute(query).fetchdf()
        
        all_stocks_count = self.conn.execute("SELECT COUNT(DISTINCT stock_code) FROM stock_minute_data").fetchone()[0]
        valid_stocks_count = df['stock_code'].nunique()
        filtered_count = all_stocks_count - valid_stocks_count
        print(f"股票类型及开盘价过滤完成：排除{filtered_count}只股票（非6/0/3开头、688科创板、开盘价≤0或>1000），保留{valid_stocks_count}只有效股票")
        
        return {
            code: sorted(group['trade_date'].tolist())
            for code, group in df.groupby('stock_code')
        }
    
    def _preload_prices(self):
        """保留：预加载开盘价、收盘价、最高价、最低价（日线数据直接取当日值）"""
        valid_stocks = list(self.trading_dates.keys())
        if not valid_stocks:
            return {'open': pd.DataFrame(), 'close': pd.DataFrame(), 'high': pd.DataFrame(), 'low': pd.DataFrame()}
            
        stocks_str = ", ".join([f"'{code}'" for code in valid_stocks])
        
        # 开盘价查询
        open_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(open_price, 2) AS open_price
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str}) 
            AND open_price > 0
        GROUP BY stock_code, DATE_TRUNC('day', datetime), open_price
        """
        open_df = self.conn.execute(open_query).fetchdf()
        open_df = open_df.pivot(index='trade_date', columns='stock_code', values='open_price')
    
        # 收盘价查询
        close_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(close_price, 2) AS close_price
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str}) 
            AND close_price > 0
        GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price
        """
        close_df = self.conn.execute(close_query).fetchdf()
        close_df = close_df.pivot(index='trade_date', columns='stock_code', values='close_price')
        
        # 最高价查询
        high_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(high_price, 2) AS high_price
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str})
            AND high_price > 0
        GROUP BY stock_code, DATE_TRUNC('day', datetime), high_price
        """
        high_df = self.conn.execute(high_query).fetchdf()
        high_df = high_df.pivot(index='trade_date', columns='stock_code', values='high_price')
        
        # 最低价查询
        low_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(low_price, 2) AS low_price
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str})
            AND low_price > 0
        GROUP BY stock_code, DATE_TRUNC('day', datetime), low_price
        """
        low_df = self.conn.execute(low_query).fetchdf()
        low_df = low_df.pivot(index='trade_date', columns='stock_code', values='low_price')
        
        return {'open': open_df, 'close': close_df, 'high': high_df, 'low': low_df}
    
    # 保留：获取指定日期的最高价
    def _get_high_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['high'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    # 保留：获取指定日期的最低价
    def _get_low_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['low'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    # 保留：计算当日高低价差值幅度（%）
    def _get_high_low_range_pct(self, stock_code, trade_date):
        high = self._get_high_price(stock_code, trade_date)
        low = self._get_low_price(stock_code, trade_date)
        if high and low and low != 0:
            return round((high - low) / low * 100, 2)
        return np.nan
    
    def _get_previous_trading_day(self, stock_code, current_date):
        if stock_code not in self.trading_dates:
            return None
        dates = self.trading_dates[stock_code]
        try:
            idx = dates.index(current_date)
            return dates[idx-1] if idx > 0 else None
        except ValueError:
            return None
    
    def _get_nth_trading_day_after(self, stock_code, current_date, n):
        if stock_code not in self.trading_dates:
            return None, 0
        dates = self.trading_dates[stock_code]
        try:
            current_idx = dates.index(current_date)
            max_possible_days = len(dates) - current_idx - 1
            actual_days = min(n, max_possible_days)
            return (dates[current_idx + actual_days], actual_days) if actual_days > 0 else (None, 0)
        except ValueError:
            return None, 0
    
    # 保留：获取指定日期的收盘价
    def _get_close_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['close'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    # 保留：获取指定日期的开盘价
    def _get_open_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['open'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    # 保留：计算spike_date当天的开盘-收盘涨跌幅
    def _get_spike_day_return(self, stock_code, spike_date):
        open_price = self._get_open_price(stock_code, spike_date)
        close_price = self._get_close_price(stock_code, spike_date)
        if open_price and close_price and open_price != 0:
            return round((close_price - open_price) / open_price * 100, 2)
        return None
    
    def load_blacklist(self, blacklist_file):
        """保留：加载黑名单"""
        try:
            with open(blacklist_file, 'r') as f:
                self.blacklist = [line.strip() for line in f if line.strip()]
            print(f"加载黑名单成功，共{len(self.blacklist)}只股票")
        except Exception as e:
            print(f"加载黑名单失败: {e}")
            self.blacklist = []
    
    def filter_blacklist(self):
        """保留：黑名单筛选"""
        valid_stocks = list(self.trading_dates.keys())
        if not self.blacklist:
            print("未设置黑名单，跳过此筛选步骤")
            self.filtered_stocks = valid_stocks
            return
        self.filtered_stocks = [code for code in valid_stocks if code not in self.blacklist]
        print(f"黑名单筛选完成，剩余{len(self.filtered_stocks)}只股票")
    
    def filter_volume(self):
        """修正：筛选“连续N天MA10>MA14且期间有单日大跌（跌幅>5%）”的股票（保留所有日期分组）"""
        if not self.filtered_stocks:
            print("请先执行黑名单筛选")
            return
            
        stocks_str = ", ".join([f"'{code}'" for code in self.filtered_stocks])
        query = f"""
        SELECT DISTINCT stock_code
        FROM (
            -- 步骤1：计算每日收盘价、MA10、MA14、前一日收盘价
            WITH daily_indicators AS (
                SELECT 
                    stock_code,
                    DATE_TRUNC('day', datetime) AS trade_date,
                    close_price,
                    -- 10日移动平均（含当天，需至少10个交易日数据）
                    AVG(close_price) OVER (
                        PARTITION BY stock_code 
                        ORDER BY DATE_TRUNC('day', datetime)
                        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
                    ) AS ma10,
                    -- 14日移动平均（含当天，需至少14个交易日数据）
                    AVG(close_price) OVER (
                        PARTITION BY stock_code 
                        ORDER BY DATE_TRUNC('day', datetime)
                        ROWS BETWEEN 13 PRECEDING AND CURRENT ROW
                    ) AS ma14,
                    -- 前一日收盘价（用于计算跌幅）
                    LAG(close_price, 1) OVER (
                        PARTITION BY stock_code 
                        ORDER BY DATE_TRUNC('day', datetime)
                    ) AS prev_day_close
                FROM stock_minute_data
                WHERE 
                    stock_code IN ({stocks_str}) 
                    AND open_price <= 1000 
                    AND close_price > 0
                GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price
            ),
            -- 步骤2：标记MA10>MA14和单日大跌（跌幅≤-5%）
            marked_dates AS (
                SELECT 
                    stock_code,
                    trade_date,
                    ma10,
                    ma14,
                    prev_day_close,
                    -- 标记MA10>MA14（需MA10/MA14均有效，避免初始无数据时误判）
                    CASE WHEN ma10 IS NOT NULL AND ma14 IS NOT NULL AND ma10 > ma14 
                         THEN 1 ELSE 0 END AS is_ma10_gt_ma14,
                    -- 标记单日大跌（跌幅=（当日收盘价-前一日收盘价）/前一日收盘价）
                    CASE WHEN prev_day_close IS NOT NULL AND prev_day_close > 0 
                         AND (close_price - prev_day_close) / prev_day_close <= -0.05 
                         THEN 1 ELSE 0 END AS is_plunge_day
                FROM daily_indicators
            ),
            -- 步骤3：核心修正：保留所有日期，生成连续MA10>MA14的区间分组ID
            continuous_ma_ranges AS (
                SELECT 
                    stock_code,
                    trade_date,
                    is_ma10_gt_ma14,
                    is_plunge_day,
                    -- 中断标记法：MA10≤MA14时分组ID+1，实现自然分段
                    SUM(CASE WHEN is_ma10_gt_ma14 = 0 THEN 1 ELSE 0 END) OVER (
                        PARTITION BY stock_code 
                        ORDER BY trade_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS ma_continuous_group
                FROM marked_dates  -- 关键：不过滤任何日期，保留所有记录参与分组
            ),
            -- 步骤4：筛选“连续MA10>MA14≥N天且期间有大跌”的区间
            valid_ma_ranges AS (
                SELECT 
                    stock_code,
                    ma_continuous_group,
                    SUM(is_ma10_gt_ma14) AS continuous_qualified_days,  -- 区间内实际达标的天数
                    -- 仅统计达标日中的大跌（非达标日的大跌不计入）
                    MAX(CASE WHEN is_ma10_gt_ma14 = 1 THEN is_plunge_day ELSE 0 END) AS has_plunge
                FROM continuous_ma_ranges
                GROUP BY stock_code, ma_continuous_group
                -- 筛选条件：连续达标天数≥设定值，且区间内有至少一次大跌
                HAVING SUM(is_ma10_gt_ma14) >= {self.day_num} 
                       AND MAX(CASE WHEN is_ma10_gt_ma14 = 1 THEN is_plunge_day ELSE 0 END) = 1
            )
            -- 步骤5：提取存在有效区间的股票
            SELECT DISTINCT stock_code 
            FROM valid_ma_ranges
        ) AS valid_stocks
        """
        # 执行查询并获取符合条件的股票列表
        self.filtered_stocks = self.conn.execute(query).fetchdf()['stock_code'].tolist()
        print(f"MA10/MA14及大跌筛选完成，剩余{len(self.filtered_stocks)}只股票（连续{self.day_num}天MA10>MA14且期间有单日跌幅>5%）")
    
    def find_volume_spike_dates(self):
        """修正：提取“连续N天MA10>MA14区间内的大跌当天”作为spike_date（保留所有日期分组）"""
        if not self.filtered_stocks:
            print("当前无有效股票，返回空日期列表")
            self.volume_spike_results = pd.DataFrame(columns=['stock_code', 'spike_date'])
            return self.volume_spike_results
            
        stocks_str = ", ".join([f"'{code}'" for code in self.filtered_stocks])
        query = f"""
        -- 步骤1：计算每日MA10、MA14、前一日收盘价
        WITH daily_indicators AS (
            SELECT 
                stock_code,
                DATE_TRUNC('day', datetime) AS trade_date,
                close_price,
                AVG(close_price) OVER (
                    PARTITION BY stock_code 
                    ORDER BY DATE_TRUNC('day', datetime)
                    ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
                ) AS ma10,
                AVG(close_price) OVER (
                    PARTITION BY stock_code 
                    ORDER BY DATE_TRUNC('day', datetime)
                    ROWS BETWEEN 13 PRECEDING AND CURRENT ROW
                ) AS ma14,
                LAG(close_price, 1) OVER (
                    PARTITION BY stock_code 
                    ORDER BY DATE_TRUNC('day', datetime)
                ) AS prev_day_close
            FROM stock_minute_data
            WHERE 
                stock_code IN ({stocks_str}) 
                AND open_price <= 1000 
                AND close_price > 0
            GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price
        ),
        -- 步骤2：标记MA10>MA14和大跌日
        marked_dates AS (
            SELECT 
                stock_code,
                trade_date,
                ma10,
                ma14,
                prev_day_close,
                CASE WHEN ma10 IS NOT NULL AND ma14 IS NOT NULL AND ma10 > ma14 
                     THEN 1 ELSE 0 END AS is_ma10_gt_ma14,
                CASE WHEN prev_day_close IS NOT NULL AND prev_day_close > 0 
                     AND (close_price - prev_day_close) / prev_day_close <= -0.05 
                     THEN 1 ELSE 0 END AS is_plunge_day
            FROM daily_indicators
        ),
        -- 步骤3：保留所有日期，生成连续区间分组ID
        continuous_ma_ranges AS (
            SELECT 
                stock_code,
                trade_date,
                is_ma10_gt_ma14,
                is_plunge_day,
                SUM(CASE WHEN is_ma10_gt_ma14 = 0 THEN 1 ELSE 0 END) OVER (
                    PARTITION BY stock_code 
                    ORDER BY trade_date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS ma_continuous_group
            FROM marked_dates  -- 不过滤日期，确保分组逻辑正确
        ),
        -- 步骤4：筛选连续MA10>MA14≥N天的区间
        valid_ma_ranges AS (
            SELECT 
                stock_code,
                ma_continuous_group,
                SUM(is_ma10_gt_ma14) AS continuous_qualified_days
            FROM continuous_ma_ranges
            GROUP BY stock_code, ma_continuous_group
            HAVING SUM(is_ma10_gt_ma14) >= {self.day_num}
        )
        -- 步骤5：提取“有效区间内的大跌当天”作为spike_date
        SELECT 
            cmr.stock_code,
            cmr.trade_date AS spike_date  -- spike_date=大跌当天（且在连续达标区间内）
        FROM continuous_ma_ranges cmr
        INNER JOIN valid_ma_ranges vmr 
            ON cmr.stock_code = vmr.stock_code 
            AND cmr.ma_continuous_group = vmr.ma_continuous_group
        WHERE 
            cmr.is_ma10_gt_ma14 = 1  -- 确保大跌日在达标区间内
            AND cmr.is_plunge_day = 1  -- 仅保留大跌当天
        ORDER BY cmr.stock_code, cmr.trade_date
        """
        self.volume_spike_results = self.conn.execute(query).fetchdf()
        print(f"大跌日期提取完成，共找到{len(self.volume_spike_results)}条记录（连续{self.day_num}天MA10>MA14区间内的大跌当天）")
        return self.volume_spike_results

    def filter_spike_day_return(self, min_return=5):
        """保留：spike_date（大跌当天）的涨跌幅筛选（逻辑不变，仅描述适配）"""
        if not hasattr(self, 'volume_spike_results') or self.volume_spike_results.empty:
            print("请先执行大跌日期筛选（当前无有效日期）")
            return
            
        self.volume_spike_results['spike_day_return(%)'] = [
            self._get_spike_day_return(row['stock_code'], row['spike_date'])
            for _, row in self.volume_spike_results.iterrows()
        ]
        self.volume_spike_results['spike_day_return(%)'] = self.volume_spike_results['spike_day_return(%)'].round(2)
        initial_count = len(self.volume_spike_results)
        self.volume_spike_results = self.volume_spike_results[
            self.volume_spike_results['spike_day_return(%)'] >= min_return
        ].reset_index(drop=True)
        filtered_count = initial_count - len(self.volume_spike_results)
        print(f"大跌日涨跌幅过滤完成：排除{filtered_count}条记录，保留{len(self.volume_spike_results)}条（涨跌幅≥ {min_return}%）")
    
    def calculate_return_after_spike(self):
        """保留：计算spike_date（大跌当天）后10天的涨跌幅（逻辑不变）"""
        if not hasattr(self, 'volume_spike_results') or self.volume_spike_results.empty:
            print("请先执行大跌日期筛选（当前无有效日期）")
            return
            
        stocks = self.volume_spike_results['stock_code'].unique()
        dates = self.volume_spike_results['spike_date'].unique()
        trade_dates_map = {code: self.trading_dates[code] for code in stocks}
        
        results = []
        for _, row in self.volume_spike_results.iterrows():
            stock_code = row['stock_code']
            spike_date = row['spike_date']  # 仅为“连续MA10>MA14区间内的大跌当天”
            trade_dates = trade_dates_map[stock_code]
            
            spike_open = self._get_open_price(stock_code, spike_date)
            spike_close = self._get_close_price(stock_code, spike_date)
            spike_return = row.get('spike_day_return(%)', self._get_spike_day_return(stock_code, spike_date))
            spike_return = round(spike_return, 2) if spike_return is not None else None
            
            result = {
                'stock_code': stock_code,
                'spike_date': spike_date,
                'spike_open': round(spike_open, 2) if spike_open is not None else None,
                'spike_close': round(spike_close, 2) if spike_close is not None else None,
                'spike_day_return(%)': spike_return,
                'target_trading_day': None,
                'actual_days': 0,
                'target_open': None,
                'target_close': None,
                'return(%)': None
            }
            
            prev_close = spike_close
            for day in range(1, 11):
                try:
                    current_idx = trade_dates.index(spike_date)
                    max_idx = len(trade_dates) - 1
                    target_idx = current_idx + day
                    day_date = trade_dates[target_idx] if target_idx <= max_idx else None
                except ValueError:
                    day_date = None
                
                if day == 10:
                    result['target_trading_day'] = day_date
                    result['actual_days'] = day if day_date else 0
                    target_open = self._get_open_price(stock_code, day_date) if day_date else None
                    target_close = self._get_close_price(stock_code, day_date) if day_date else None
                    result['target_open'] = round(target_open, 2) if target_open is not None else None
                    result['target_close'] = round(target_close, 2) if target_close is not None else None
                    
                    if result['target_close'] and result['target_open'] and result['target_open'] != 0:
                        result['return(%)'] = round(
                            (result['target_close'] - result['target_open']) / result['target_open'] * 100, 2
                        )
                    else:
                        result['return(%)'] = np.nan
                
                if day_date:
                    day_open = self._get_open_price(stock_code, day_date)
                    day_close = self._get_close_price(stock_code, day_date)
                    day_open = round(day_open, 2) if day_open is not None else None
                    day_close = round(day_close, 2) if day_close is not None else None
                    
                    # 开盘相对前收盘涨跌幅
                    if day_open is not None and prev_close is not None and prev_close != 0:
                        result[f'{day}d_open_return(%)'] = round(
                            (day_open - prev_close) / prev_close * 100, 2
                        )
                    else:
                        result[f'{day}d_open_return(%)'] = np.nan
                    
                    # 当天自身涨跌幅
                    if day_open is not None and day_close is not None and day_open != 0:
                        result[f'{day}d_return(%)'] = round(
                            (day_close - day_open) / day_open * 100, 2
                        )
                    else:
                        result[f'{day}d_return(%)'] = np.nan
                    
                    # 保留：仅day=1时计算高低价差值幅度
                    if day == 1:
                        result[f'{day}d_high_low_range(%)'] = self._get_high_low_range_pct(stock_code, day_date)
                    
                    prev_close = day_close if day_close is not None else prev_close
                else:
                    result[f'{day}d_open_return(%)'] = np.nan
                    result[f'{day}d_return(%)'] = np.nan
                    # 保留：day=1无数据时补NaN
                    if day == 1:
                        result[f'{day}d_high_low_range(%)'] = np.nan
            
            results.append(result)
        
        result_df = pd.DataFrame(results).sort_values(by='spike_date').reset_index(drop=True)
        numeric_cols = result_df.select_dtypes(include=['float64', 'int64']).columns
        result_df[numeric_cols] = result_df[numeric_cols].round(2)
        
        # 保留原列顺序（含1d高低价幅度列）
        columns_order = [
            'stock_code', 'spike_date', 'spike_open', 'spike_close', 'spike_day_return(%)',
            'target_trading_day', 'actual_days', 'target_open', 'target_close', 'return(%)'
        ]
        for day in range(1, 11):
            columns_order.append(f'{day}d_open_return(%)')
            if day == 1:
                columns_order.append(f'{day}d_high_low_range(%)')
            columns_order.append(f'{day}d_return(%)')
        
        result_df = result_df[columns_order]
        print(f"涨跌幅计算完成，共{len(result_df)}条记录（已按spike_date排序，所有数值保留2位小数）")
        return result_df
    
    def close(self):
        self.conn.close()

if __name__ == "__main__":
    db_path = "../stock_lday_data.duckdb"
    blacklist_file = "../filter/blacklist.txt"
    day_num = 60  # 可自定义连续MA10>MA14的天数（如30、60等）
    analyzer = StockFilter(db_path, day_num)
    try:
        analyzer.load_blacklist(blacklist_file)
        analyzer.filter_blacklist()
        analyzer.filter_volume()  # 筛选“连续{day_num}天MA10>MA14且期间有大跌”的股票
        spike_dates = analyzer.find_volume_spike_dates()  # 提取“大跌当天”作为spike_date
        
        print("\n大跌日期示例（连续{day_num}天MA10>MA14区间内）:")
        if not spike_dates.empty:
            print(spike_dates.head())
        else:
            print(f"未找到符合条件的日期（无有效股票或无连续{day_num}天MA10>MA14且期间大跌的数据）")
        
        # 可选：过滤大跌当天的涨跌幅（如保留当天开盘-收盘涨跌幅≥5%的记录，按需启用）
        # analyzer.filter_spike_day_return(min_return=5)
        
        if spike_dates.empty:
            print("\n无有效日期数据，跳过涨跌幅计算")
        else:
            return_results = analyzer.calculate_return_after_spike()  # 计算大跌后10天涨跌幅
            print("\n涨跌幅结果示例（含1d高低价差值幅度）:")
            print(return_results[['stock_code', 'spike_date', '1d_open_return(%)', '1d_high_low_range(%)', '1d_return(%)']].head())
            
            if not return_results.empty:
                csv_filename = f"{day_num}day_ma_plunge_10d_return.csv"
                return_results.to_csv(csv_filename, index=False)
                print(f"\n结果已保存至 {csv_filename}（含1d_high_low_range(%)列）")
    finally:
        analyzer.close()
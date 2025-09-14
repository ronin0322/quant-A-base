import duckdb
import pandas as pd
import numpy as np
from datetime import datetime

class StockFilter:
    def __init__(self, db_path):
        """初始化数据库连接，添加开盘价和股票类型过滤逻辑"""
        self.conn = duckdb.connect(db_path)
        self.filtered_stocks = None
        self.trading_dates = self._load_trading_dates()
        # 保留：预加载开盘价、收盘价、最高价、最低价（日线数据直接取当日值）
        self.price_cache = self._preload_prices()
        
    def _load_trading_dates(self):
        """保留：仅加载6/0开头（排除688科创板）、开盘价≤1000的股票"""
        query = """
        SELECT DISTINCT 
            stock_code, 
            DATE_TRUNC('day', datetime) AS trade_date  -- 日线数据datetime已为00:00，直接截断
        FROM stock_minute_data  -- 注：表名虽为minute_data，但实际是日线数据，可后续按需修改表名
        WHERE 
            open_price <= 1000  -- 过滤高价股
            AND open_price > 0  -- 新增：过滤开盘价为0的无效数据（如示例中的0.00记录）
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
        print(f"股票类型及开盘价过滤完成：排除{filtered_count}只股票（非6/0开头、688科创板、开盘价≤0或>1000），保留{valid_stocks_count}只有效股票")
        
        return {
            code: sorted(group['trade_date'].tolist())
            for code, group in df.groupby('stock_code')
        }
    
    def _preload_prices(self):
        """修改：日线数据直接取当日开盘价/收盘价/最高价/最低价，无需时间筛选"""
        valid_stocks = list(self.trading_dates.keys())
        if not valid_stocks:
            return {'open': pd.DataFrame(), 'close': pd.DataFrame(), 'high': pd.DataFrame(), 'low': pd.DataFrame()}
            
        stocks_str = ", ".join([f"'{code}'" for code in valid_stocks])
        
        # 开盘价：日线数据每条记录对应一天，直接取open_price（无需9:31筛选）
        open_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(open_price, 2) AS open_price  -- 日线数据open_price即为当日开盘价
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str}) 
            AND open_price > 0  -- 过滤无效数据
        GROUP BY stock_code, DATE_TRUNC('day', datetime), open_price
        """
        open_df = self.conn.execute(open_query).fetchdf()
        open_df = open_df.pivot(index='trade_date', columns='stock_code', values='open_price')

    
        
        # 收盘价：日线数据每条记录对应一天，直接取close_price（无需15:00筛选）
        close_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(close_price, 2) AS close_price  -- 日线数据close_price即为当日收盘价
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str}) 
            AND close_price > 0  -- 过滤无效数据
        GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price
        """
        close_df = self.conn.execute(close_query).fetchdf()
        close_df = close_df.pivot(index='trade_date', columns='stock_code', values='close_price')
        
        # 每日最高价：日线数据直接取high_price（无需聚合分钟数据）
        high_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(high_price, 2) AS high_price  -- 日线数据high_price即为当日最高价
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str})
            AND high_price > 0  -- 过滤无效数据
        GROUP BY stock_code, DATE_TRUNC('day', datetime), high_price
        """
        high_df = self.conn.execute(high_query).fetchdf()
        high_df = high_df.pivot(index='trade_date', columns='stock_code', values='high_price')
        
        # 每日最低价：日线数据直接取low_price（无需聚合分钟数据）
        low_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(low_price, 2) AS low_price  -- 日线数据low_price即为当日最低价
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str})
            AND low_price > 0  -- 过滤无效数据
        GROUP BY stock_code, DATE_TRUNC('day', datetime), low_price
        """
        low_df = self.conn.execute(low_query).fetchdf()
        low_df = low_df.pivot(index='trade_date', columns='stock_code', values='low_price')
        
        return {'open': open_df, 'close': close_df, 'high': high_df, 'low': low_df}
    
    # 保留：获取指定日期的最高价（逻辑不变）
    def _get_high_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['high'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    # 保留：获取指定日期的最低价（逻辑不变）
    def _get_low_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['low'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    # 保留：计算当日高低价差值幅度（%）（逻辑不变）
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
    
    # 保留：获取指定日期的收盘价（逻辑不变）
    def _get_close_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['close'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    # 保留：获取指定日期的开盘价（逻辑不变）
    def _get_open_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['open'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    # 保留：计算spike_date当天的开盘-收盘涨跌幅（逻辑不变）
    def _get_spike_day_return(self, stock_code, spike_date):
        open_price = self._get_open_price(stock_code, spike_date)
        close_price = self._get_close_price(stock_code, spike_date)
        if open_price and close_price and open_price != 0:
            return round((close_price - open_price) / open_price * 100, 2)
        return None
    
    def load_blacklist(self, blacklist_file):
        """保留：加载黑名单（逻辑不变）"""
        try:
            with open(blacklist_file, 'r') as f:
                self.blacklist = [line.strip() for line in f if line.strip()]
            print(f"加载黑名单成功，共{len(self.blacklist)}只股票")
        except Exception as e:
            print(f"加载黑名单失败: {e}")
            self.blacklist = []
    
    def filter_blacklist(self):
        """保留：黑名单筛选（逻辑不变）"""
        valid_stocks = list(self.trading_dates.keys())
        if not self.blacklist:
            print("未设置黑名单，跳过此筛选步骤")
            self.filtered_stocks = valid_stocks
            return
        self.filtered_stocks = [code for code in valid_stocks if code not in self.blacklist]
        print(f"黑名单筛选完成，剩余{len(self.filtered_stocks)}只股票")
    
    def filter_volume(self):
        """修改：筛选存在“收盘价突破年内新高且后续10天内有数据”的股票（删除时间筛选）"""
        if not self.filtered_stocks:
            print("请先执行黑名单筛选")
            return
            
        stocks_str = ", ".join([f"'{code}'" for code in self.filtered_stocks])
        query = f"""
        SELECT DISTINCT s.stock_code
        FROM (
            -- 步骤1：计算每日收盘价及过去365天最高价（日线数据直接取close_price）
            WITH daily_close AS (
                SELECT 
                    stock_code,
                    DATE_TRUNC('day', datetime) AS trade_date,
                    close_price,
                    -- 计算过去365天（自然日）的最高价（不含当天）
                    MAX(close_price) OVER (
                        PARTITION BY stock_code 
                        ORDER BY DATE_TRUNC('day', datetime)
                        RANGE BETWEEN INTERVAL 365 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING
                    ) AS prev_365d_high
                FROM stock_minute_data
                WHERE 
                    stock_code IN ({stocks_str}) 
                    AND open_price <= 1000 
                    AND close_price > 0  -- 过滤无效收盘价
                GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price
            ),
            -- 步骤2：标记“年内新高日”
            high_date_mark AS (
                SELECT 
                    stock_code,
                    trade_date,
                    close_price,
                    prev_365d_high,
                    CASE 
                        WHEN prev_365d_high IS NULL THEN 1  -- 无历史数据（首日）视为新高
                        WHEN close_price >= prev_365d_high THEN 1 
                        ELSE 0 
                    END AS is_365d_high
                FROM daily_close
            ),
            -- 步骤3：计算累计新高分组ID（避免窗口函数嵌套）
            high_group_ids AS (
                SELECT 
                    stock_code,
                    trade_date,
                    is_365d_high,
                    SUM(is_365d_high) OVER (
                        PARTITION BY stock_code 
                        ORDER BY trade_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS high_group_id
                FROM high_date_mark
            ),
            -- 步骤4：标记“新高日后10天内的日期”
            post_high_10d_mark AS (
                SELECT 
                    stock_code,
                    trade_date,
                    is_365d_high,
                    high_group_id,
                    ROW_NUMBER() OVER (
                        PARTITION BY stock_code, high_group_id 
                        ORDER BY trade_date
                    ) AS days_after_high
                FROM high_group_ids
            ),
            -- 步骤5：筛选“新高日后10天内”的日期
            valid_dates AS (
                SELECT DISTINCT stock_code, trade_date
                FROM post_high_10d_mark
                WHERE days_after_high <= 10  -- 新高日（1）及后续9天（共10天）
                  AND is_365d_high = 1  -- 确保基于有效新高日
            )
            -- 步骤6：提取有“新高日后10天内数据”的股票
            SELECT DISTINCT stock_code 
            FROM valid_dates
        ) s
        """
        self.filtered_stocks = self.conn.execute(query).fetchdf()['stock_code'].tolist()
        print(f"年内新高筛选完成，剩余{len(self.filtered_stocks)}只股票（存在收盘价突破年内新高且后续10天内有数据）")
    
    def find_volume_spike_dates(self):
        """修改：找出“收盘价突破年内新高日后10天内的日期”（删除时间筛选，返回空DataFrame避免None错误）"""
        if not self.filtered_stocks:
            print("当前无有效股票，返回空日期列表")
            # 返回空DataFrame，避免后续调用None.head()
            self.volume_spike_results = pd.DataFrame(columns=['stock_code', 'spike_date'])
            return self.volume_spike_results
            
        stocks_str = ", ".join([f"'{code}'" for code in self.filtered_stocks])
        query = f"""
        -- 步骤1：计算每日收盘价及过去365天最高价
        WITH daily_close AS (
            SELECT 
                stock_code,
                DATE_TRUNC('day', datetime) AS trade_date,
                close_price,
                MAX(close_price) OVER (
                    PARTITION BY stock_code 
                    ORDER BY DATE_TRUNC('day', datetime)
                    RANGE BETWEEN INTERVAL 365 DAYS PRECEDING AND INTERVAL 1 DAY PRECEDING
                ) AS prev_365d_high
            FROM stock_minute_data
            WHERE 
                stock_code IN ({stocks_str}) 
                AND open_price <= 1000 
                AND close_price > 0
            GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price
        ),
        -- 步骤2：标记年内新高日
        high_date_mark AS (
            SELECT 
                stock_code,
                trade_date,
                close_price,
                prev_365d_high,
                CASE 
                    WHEN prev_365d_high IS NULL THEN 1 
                    WHEN close_price >= prev_365d_high THEN 1 
                    ELSE 0 
                END AS is_365d_high
            FROM daily_close
        ),
        -- 步骤3：计算累计新高分组ID
        high_group_ids AS (
            SELECT 
                stock_code,
                trade_date,
                is_365d_high,
                SUM(is_365d_high) OVER (
                    PARTITION BY stock_code 
                    ORDER BY trade_date
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS high_group_id
            FROM high_date_mark
        ),
        -- 步骤4：标记新高日后10天内的日期
        post_high_10d_mark AS (
            SELECT 
                stock_code,
                trade_date,
                is_365d_high,
                high_group_id,
                ROW_NUMBER() OVER (
                    PARTITION BY stock_code, high_group_id 
                    ORDER BY trade_date
                ) AS days_after_high
            FROM high_group_ids
        )
        -- 步骤5：输出“新高日后10天内”的日期作为spike_date
        SELECT 
            stock_code,
            trade_date AS spike_date  -- 新高日及后续10天内的日期
        FROM post_high_10d_mark
        WHERE days_after_high <= 10  -- 核心筛选：新高日后10天内
          AND is_365d_high = 1  -- 基于有效新高日
        ORDER BY stock_code, spike_date
        """
        self.volume_spike_results = self.conn.execute(query).fetchdf()
        print(f"年内新高后10天日期筛选完成，共找到{len(self.volume_spike_results)}条记录（新高日及后续10天内）")
        return self.volume_spike_results

    def filter_spike_day_return(self, min_return=5):
        """保留：spike_date当天涨跌幅筛选（逻辑不变，仅描述调整）"""
        if not hasattr(self, 'volume_spike_results') or self.volume_spike_results.empty:
            print("请先执行年内新高日期筛选（当前无有效日期）")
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
        print(f"新高后日期涨跌幅过滤完成：排除{filtered_count}条记录，保留{len(self.volume_spike_results)}条（涨跌幅≥ {min_return}%）")
    
    def calculate_return_after_spike(self):
        """保留：计算spike_date后10天涨跌幅（含1d高低价幅度，逻辑不变）"""
        if not hasattr(self, 'volume_spike_results') or self.volume_spike_results.empty:
            print("请先执行年内新高日期筛选（当前无有效日期）")
            return
            
        stocks = self.volume_spike_results['stock_code'].unique()
        dates = self.volume_spike_results['spike_date'].unique()
        trade_dates_map = {code: self.trading_dates[code] for code in stocks}
        
        results = []
        for _, row in self.volume_spike_results.iterrows():
            stock_code = row['stock_code']
            spike_date = row['spike_date']  # 新高后10天内的日期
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
        
        # 保留：列顺序（1d_open_return后紧跟1d_high_low_range）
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
    
    analyzer = StockFilter(db_path)
    try:
        analyzer.load_blacklist(blacklist_file)
        analyzer.filter_blacklist()
        analyzer.filter_volume()  # 筛选“年内新高后10天内有数据”的股票
        spike_dates = analyzer.find_volume_spike_dates()  # 获取新高后10天内的日期
        
        print("\n年内新高后10天内日期示例:")
        # 新增：判断是否为空DataFrame，避免报错
        if not spike_dates.empty:
            print(spike_dates.head())
        else:
            print("未找到符合条件的日期（无有效股票或无新高数据）")
        
        # 可选：过滤新高后日期当天的涨跌幅
        # analyzer.filter_spike_day_return(min_return=5)
        
        # 新增：计算涨跌幅前先判断spike_dates是否为空
        if spike_dates.empty:
            print("\n无有效日期数据，跳过涨跌幅计算")
        else:
            return_results = analyzer.calculate_return_after_spike()  # 计算后续10天涨跌幅（含1d高低价幅度）
            print("\n涨跌幅结果示例（含1d高低价差值幅度）:")
            print(return_results[['stock_code', 'spike_date', '1d_open_return(%)', '1d_high_low_range(%)', '1d_return(%)']].head())
            
            if not return_results.empty:
                return_results.to_csv("new_price.csv", index=False)
                print("\n结果已保存至 new_price.csv（含1d_high_low_range(%)列）")
    finally:
        analyzer.close()
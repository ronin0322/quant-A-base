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
        self.price_cache = self._preload_prices()
        
    def _load_trading_dates(self):
        """优化：仅加载6/0/3开头的股票，合并查询减少交互"""
        query = """
        SELECT DISTINCT 
            stock_code, 
            DATE_TRUNC('day', datetime) AS trade_date
        FROM stock_minute_data
        WHERE 
            open_price <= 1000
            AND (
                stock_code LIKE '6%'  -- 沪市A股
                OR stock_code LIKE '0%'  -- 深市A股
                OR stock_code LIKE '3%'  -- 创业板
            )
        ORDER BY stock_code, trade_date
        """
        df = self.conn.execute(query).fetchdf()
        
        all_stocks_count = self.conn.execute("SELECT COUNT(DISTINCT stock_code) FROM stock_minute_data").fetchone()[0]
        valid_stocks_count = df['stock_code'].nunique()
        filtered_count = all_stocks_count - valid_stocks_count
        print(f"股票类型及开盘价过滤完成：排除{filtered_count}只股票（非6/0/3开头或开盘价>1000），保留{valid_stocks_count}只有效股票")
        
        return {
            code: sorted(group['trade_date'].tolist())
            for code, group in df.groupby('stock_code')
        }
    
    def _preload_prices(self):
        """预加载有效股票的开盘价和收盘价（仅6/0/3开头）"""
        valid_stocks = list(self.trading_dates.keys())
        if not valid_stocks:
            return {'open': pd.DataFrame(), 'close': pd.DataFrame()}
            
        stocks_str = ", ".join([f"'{code}'" for code in valid_stocks])
        
        # 批量查询所有开盘价（保留2位小数）
        open_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(open_price, 2) AS open_price 
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str}) 
            AND EXTRACT(HOUR FROM datetime) = 9 
            AND EXTRACT(MINUTE FROM datetime) = 31
        GROUP BY stock_code, DATE_TRUNC('day', datetime), open_price
        """
        open_df = self.conn.execute(open_query).fetchdf()
        open_df = open_df.pivot(index='trade_date', columns='stock_code', values='open_price')
        
        # 批量查询所有收盘价（保留2位小数）
        close_query = f"""
        SELECT 
            stock_code,
            DATE_TRUNC('day', datetime) AS trade_date,
            ROUND(close_price, 2) AS close_price  
        FROM stock_minute_data
        WHERE 
            stock_code IN ({stocks_str}) 
            AND EXTRACT(HOUR FROM datetime) = 15 
            AND EXTRACT(MINUTE FROM datetime) = 00
        GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price
        """
        close_df = self.conn.execute(close_query).fetchdf()
        close_df = close_df.pivot(index='trade_date', columns='stock_code', values='close_price')
        
        return {'open': open_df, 'close': close_df}
    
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
    
    def _get_close_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['close'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    def _get_open_price(self, stock_code, trade_date):
        try:
            return round(self.price_cache['open'].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    def _get_spike_day_return(self, stock_code, spike_date):
        open_price = self._get_open_price(stock_code, spike_date)
        close_price = self._get_close_price(stock_code, spike_date)
        if open_price and close_price and open_price != 0:
            return round((close_price - open_price) / open_price * 100, 2)
        return None
    
    def load_blacklist(self, blacklist_file):
        try:
            with open(blacklist_file, 'r') as f:
                self.blacklist = [line.strip() for line in f if line.strip()]
            print(f"加载黑名单成功，共{len(self.blacklist)}只股票")
        except Exception as e:
            print(f"加载黑名单失败: {e}")
            self.blacklist = []
    
    def filter_blacklist(self):
        valid_stocks = list(self.trading_dates.keys())
        if not self.blacklist:
            print("未设置黑名单，跳过此筛选步骤")
            self.filtered_stocks = valid_stocks
            return
        self.filtered_stocks = [code for code in valid_stocks if code not in self.blacklist]
        print(f"黑名单筛选完成，剩余{len(self.filtered_stocks)}只股票")
    
    def filter_volume(self):
        if not self.filtered_stocks:
            print("请先执行黑名单筛选")
            return
            
        stocks_str = ", ".join([f"'{code}'" for code in self.filtered_stocks])
        query = f"""
        SELECT DISTINCT s.stock_code
        FROM stock_minute_data s
        JOIN (
            SELECT 
                stock_code,
                trade_date,
                LAG(daily_volume) OVER (PARTITION BY stock_code ORDER BY trade_date) AS prev_vol
            FROM (
                SELECT 
                    stock_code,
                    DATE_TRUNC('day', datetime) AS trade_date,
                    SUM(volume) AS daily_volume
                FROM stock_minute_data
                WHERE stock_code IN ({stocks_str}) AND open_price <= 1000
                GROUP BY stock_code, DATE_TRUNC('day', datetime)
            )
        ) p ON s.stock_code = p.stock_code 
            AND DATE_TRUNC('day', s.datetime) = p.trade_date
        WHERE s.volume > p.prev_vol AND p.prev_vol IS NOT NULL
              AND s.stock_code IN ({stocks_str}) AND s.open_price <= 1000
        """
        self.filtered_stocks = self.conn.execute(query).fetchdf()['stock_code'].tolist()
        print(f"成交量筛选完成，剩余{len(self.filtered_stocks)}只股票")
    
    def find_volume_spike_dates(self):
        if not self.filtered_stocks:
            print("请先执行前面的筛选步骤")
            return
            
        stocks_str = ", ".join([f"'{code}'" for code in self.filtered_stocks])
        query = f"""
        SELECT DISTINCT 
            s.stock_code,
            DATE_TRUNC('day', s.datetime) AS spike_date
        FROM stock_minute_data s
        JOIN (
            SELECT 
                stock_code,
                trade_date,
                LAG(daily_volume) OVER (PARTITION BY stock_code ORDER BY trade_date) AS prev_vol
            FROM (
                SELECT 
                    stock_code,
                    DATE_TRUNC('day', datetime) AS trade_date,
                    SUM(volume) AS daily_volume
                FROM stock_minute_data
                WHERE stock_code IN ({stocks_str}) AND open_price <= 1000
                GROUP BY stock_code, DATE_TRUNC('day', datetime)
            )
        ) p ON s.stock_code = p.stock_code 
            AND DATE_TRUNC('day', s.datetime) = p.trade_date
        WHERE s.volume > p.prev_vol AND p.prev_vol IS NOT NULL
              AND s.stock_code IN ({stocks_str}) AND s.open_price <= 1000
        ORDER BY s.stock_code, spike_date
        """
        self.volume_spike_results = self.conn.execute(query).fetchdf()
        print(f"爆量日期筛选完成，共找到{len(self.volume_spike_results)}条爆量记录")
        return self.volume_spike_results
    
    def filter_spike_day_return(self, min_return=5):
        if not hasattr(self, 'volume_spike_results') or self.volume_spike_results.empty:
            print("请先执行爆量日期筛选")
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
        print(f"爆量日涨跌幅过滤完成：排除{filtered_count}条记录，保留{len(self.volume_spike_results)}条")
    
    def calculate_return_after_spike(self):
        if not hasattr(self, 'volume_spike_results') or self.volume_spike_results.empty:
            print("请先执行爆量日期筛选")
            return
            
        stocks = self.volume_spike_results['stock_code'].unique()
        dates = self.volume_spike_results['spike_date'].unique()
        trade_dates_map = {code: self.trading_dates[code] for code in stocks}
        
        results = []
        for _, row in self.volume_spike_results.iterrows():
            stock_code = row['stock_code']
            spike_date = row['spike_date']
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
                    
                    if day_open is not None and prev_close is not None and prev_close != 0:
                        result[f'{day}d_open_return(%)'] = round(
                            (day_open - prev_close) / prev_close * 100, 2
                        )
                    else:
                        result[f'{day}d_open_return(%)'] = np.nan
                    
                    if day_open is not None and day_close is not None and day_open != 0:
                        result[f'{day}d_return(%)'] = round(
                            (day_close - day_open) / day_open * 100, 2
                        )
                    else:
                        result[f'{day}d_return(%)'] = np.nan
                    
                    prev_close = day_close if day_close is not None else prev_close
                else:
                    result[f'{day}d_open_return(%)'] = np.nan
                    result[f'{day}d_return(%)'] = np.nan
            
            results.append(result)
        
        result_df = pd.DataFrame(results).sort_values(by='spike_date').reset_index(drop=True)
        numeric_cols = result_df.select_dtypes(include=['float64', 'int64']).columns
        result_df[numeric_cols] = result_df[numeric_cols].round(2)
        
        # 调整列顺序：基础信息 + 按天分组（nd_open_return紧跟nd_return）
        columns_order = [
            'stock_code', 'spike_date', 'spike_open', 'spike_close', 'spike_day_return(%)',
            'target_trading_day', 'actual_days', 'target_open', 'target_close', 'return(%)'
        ]
        # 按天添加列：1d_open → 1d_return → 2d_open → 2d_return ...
        for day in range(1, 11):
            columns_order.extend([
                f'{day}d_open_return(%)',
                f'{day}d_return(%)'
            ])
        
        result_df = result_df[columns_order]
        print(f"涨跌幅计算完成，共{len(result_df)}条记录（已按spike_date排序，所有数值保留2位小数）")
        return result_df
    
    def close(self):
        self.conn.close()

if __name__ == "__main__":
    db_path = "../stock_minute_data.duckdb"
    blacklist_file = "blacklist.txt"
    
    analyzer = StockFilter(db_path)
    try:
        analyzer.load_blacklist(blacklist_file)
        analyzer.filter_blacklist()
        analyzer.filter_volume()
        spike_dates = analyzer.find_volume_spike_dates()
        print("\n爆量日期示例:")
        print(spike_dates.head())
        
        # analyzer.filter_spike_day_return(min_return=5)
        
        return_results = analyzer.calculate_return_after_spike()
        print("\n涨跌幅结果示例:")
        print(return_results.head())
        
        if not return_results.empty:
            return_results.to_csv("2ddownup_spike_return_results.csv", index=False)
            print("\n结果已保存至 2ddownup_spike_return_results.csv")
    finally:
        analyzer.close()
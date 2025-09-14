import duckdb
import pandas as pd
import numpy as np
from datetime import datetime

class StockFilter:
    def __init__(self, db_path, day_num=30):
        """初始化：连接数据库、加载基础股票列表、预加载价格数据"""
        self.conn = duckdb.connect(db_path)
        self.filtered_stocks = None  # 筛选后的股票列表
        self.day_num = day_num  # 连续MA10>MA14的目标天数
        # 步骤1：先加载符合基础条件的股票（6/0/3开头、排除688、开盘价有效）
        self.trading_dates = self._load_base_stocks()
        # 步骤2：预加载开盘价/收盘价（仅保留计算涨跌幅必需的价格数据）
        self.price_cache = self._preload_prices()
    
    def _load_base_stocks(self):
        """简化：加载基础股票（6/0/3开头、排除688、开盘价0<open≤1000）及交易日期"""
        query = """
        SELECT DISTINCT 
            stock_code, 
            DATE_TRUNC('day', datetime) AS trade_date
        FROM stock_minute_data
        WHERE 
            open_price > 0 AND open_price <= 1000  -- 有效开盘价
            AND (
                (stock_code LIKE '6%' AND stock_code NOT LIKE '688%')
                OR stock_code LIKE '3%' 
                OR stock_code LIKE '0%'              
            )
        ORDER BY stock_code, trade_date
        """
        df = self.conn.execute(query).fetchdf()
        
        # 输出基础筛选统计
        total_stocks = self.conn.execute("SELECT COUNT(DISTINCT stock_code) FROM stock_minute_data").fetchone()[0]
        valid_stocks = df['stock_code'].nunique()
        print(f"基础筛选完成：排除{total_stocks-valid_stocks}只股票，保留{valid_stocks}只有效股票（6/0/3开头、排除688、开盘价有效）")
        
        # 返回：股票代码→该股票所有交易日期（排序后）
        return {code: sorted(group['trade_date'].tolist()) for code, group in df.groupby('stock_code')}
    
    def _preload_prices(self):
        """简化：仅预加载“开盘价”和“收盘价”（计算涨跌幅必需，移除高价/低价）"""
        valid_stocks = list(self.trading_dates.keys())
        if not valid_stocks:
            return {'open': pd.DataFrame(), 'close': pd.DataFrame()}
        
        stocks_str = ", ".join([f"'{code}'" for code in valid_stocks])
        price_data = {}
        
        # 1. 开盘价（计算“当天自身涨跌幅”必需）
        open_df = self.conn.execute(f"""
            SELECT stock_code, DATE_TRUNC('day', datetime) AS trade_date, ROUND(open_price, 2) AS open_price
            FROM stock_minute_data
            WHERE stock_code IN ({stocks_str}) AND open_price > 0
            GROUP BY stock_code, trade_date, open_price
        """).fetchdf().pivot(index='trade_date', columns='stock_code', values='open_price')
        
        # 2. 收盘价（计算“开盘相对前收盘涨跌幅”和达标当天基础数据必需）
        close_df = self.conn.execute(f"""
            SELECT stock_code, DATE_TRUNC('day', datetime) AS trade_date, ROUND(close_price, 2) AS close_price
            FROM stock_minute_data
            WHERE stock_code IN ({stocks_str}) AND close_price > 0
            GROUP BY stock_code, trade_date, close_price
        """).fetchdf().pivot(index='trade_date', columns='stock_code', values='close_price')
        
        price_data['open'] = open_df
        price_data['close'] = close_df
        return price_data
    
    # ------------------------------
    # 简化：基础价格工具方法（仅保留“开盘价”和“收盘价”）
    # ------------------------------
    def _get_price(self, price_type, stock_code, trade_date):
        """统一获取“开盘价”或“收盘价”（仅保留必需类型）"""
        if price_type not in ['open', 'close']:
            return None  # 仅支持开盘价/收盘价
        try:
            return round(self.price_cache[price_type].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    def _get_trading_day(self, stock_code, base_date, offset):
        """获取基准日期偏移offset后的交易日（用于计算后续N天）"""
        if stock_code not in self.trading_dates:
            return None
        dates = self.trading_dates[stock_code]
        try:
            idx = dates.index(base_date)
            target_idx = idx + offset
            return dates[target_idx] if 0 <= target_idx < len(dates) else None
        except ValueError:
            return None
    
    # ------------------------------
    # 核心：筛选连续day_num天MA10>MA14的股票及达标日期
    # ------------------------------
    def filter_continuous_ma(self):
        """筛选“存在连续day_num天MA10>MA14”的股票，并标记达标当天日期"""
        valid_stocks = list(self.trading_dates.keys())
        if not valid_stocks:
            self.filtered_stocks = []
            self.ma_target_dates = pd.DataFrame(columns=['stock_code', 'target_date'])
            print("无有效基础股票，跳过MA筛选")
            return
        
        stocks_str = ", ".join([f"'{code}'" for code in valid_stocks])
        query = f"""
        SELECT DISTINCT stock_code, target_date
        FROM (
            -- 步骤1：计算每日MA10、MA14，标记是否达标（MA10>MA14）
            WITH daily_ma AS (
                SELECT 
                    stock_code,
                    DATE_TRUNC('day', datetime) AS trade_date,
                    -- 10日移动平均（含当天，需至少10天数据）
                    AVG(close_price) OVER (
                        PARTITION BY stock_code 
                        ORDER BY DATE_TRUNC('day', datetime)
                        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
                    ) AS ma10,
                    -- 14日移动平均（含当天，需至少14天数据）
                    AVG(close_price) OVER (
                        PARTITION BY stock_code 
                        ORDER BY DATE_TRUNC('day', datetime)
                        ROWS BETWEEN 13 PRECEDING AND CURRENT ROW
                    ) AS ma14,
                    -- 标记当天是否达标（MA10>MA14且双均线均有效）
                    CASE WHEN ma10 IS NOT NULL AND ma14 IS NOT NULL AND ma10 > ma14 
                        THEN 1 ELSE 0 END AS is_qualified
                FROM stock_minute_data
                WHERE 
                    stock_code IN ({stocks_str}) 
                    AND close_price > 0
                GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price
            ),
            -- 步骤2：计算分组标记（解决窗口函数嵌套问题）
            group_marker AS (
                SELECT 
                    *,
                    -- 计算不达标日的累积和作为分组标记
                    SUM(CASE WHEN is_qualified = 0 THEN 1 ELSE 0 END) OVER (
                        PARTITION BY stock_code 
                        ORDER BY trade_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS group_id
                FROM daily_ma
            ),
            -- 步骤3：计算“截至当天的连续达标天数”
            continuous_ma AS (
                SELECT 
                    stock_code,
                    trade_date,
                    is_qualified,
                    group_id,
                    -- 连续达标天数：在同一分组内累加达标天数
                    SUM(is_qualified) OVER (
                        PARTITION BY stock_code, group_id
                        ORDER BY trade_date
                    ) AS continuous_days
                FROM group_marker
            )
            -- 步骤4：提取“连续达标天数正好等于day_num”的日期
            SELECT 
                stock_code,
                trade_date AS target_date
            FROM continuous_ma
            WHERE continuous_days = {self.day_num}
            ORDER BY target_date DESC  -- 按日期降序，方便后续查看
        ) AS target_data
        """
        # 执行查询：获取按target_date降序的达标日期
        self.ma_target_dates = self.conn.execute(query).fetchdf()
        self.filtered_stocks = self.ma_target_dates['stock_code'].unique().tolist()
        
        print(f"MA筛选完成：共{len(self.filtered_stocks)}只股票满足“连续{self.day_num}天MA10>MA14”，找到{len(self.ma_target_dates)}个达标日期")
    
    # ------------------------------
    # 核心：仅保留“达标当天数据+后续10天涨跌幅”（移除Nd_open/Nd_close）
    # ------------------------------
    def calculate_post_10d_info(self):
        """简化：结果仅包含“达标当天基础数据”和“后续10天涨跌幅”，无任何Nd_open/Nd_close字段"""
        if self.ma_target_dates.empty:
            print("无达标日期，跳过后续10天信息计算")
            return pd.DataFrame()
        
        results = []
        for _, row in self.ma_target_dates.iterrows():
            stock_code = row['stock_code']
            target_date = row['target_date']  # 达标满day_num天的当天
            
            # 1. 获取达标当天的核心数据（仅保留必需字段）
            target_open = self._get_price('open', stock_code, target_date)
            target_close = self._get_price('close', stock_code, target_date)
            
            # 2. 计算达标当天的开收涨跌幅（核心指标）
            target_day_return = None
            if target_open and target_close and target_open != 0:
                target_day_return = round((target_close - target_open) / target_open * 100, 2)
            
            # 3. 初始化结果字典（仅含核心字段）
            result = {
                'stock_code': stock_code,
                'target_date': target_date,  # 唯一日期字段（达标当天）
                'target_open': target_open,  # 达标当天开盘价（基础数据，保留）
                'target_close': target_close,  # 达标当天收盘价（基础数据，保留）
                'target_day_return(%)': target_day_return  # 达标当天涨跌幅
            }
            
            # 4. 计算后续1~10天的涨跌幅（仅保留2个核心涨跌幅指标，移除Nd_open/Nd_close）
            prev_close = target_close  # 前一天收盘价（用于计算“开盘相对前收盘涨跌幅”）
            for day in range(1, 11):
                # 获取后续第day天的交易日（仅内部计算用，不输出）
                post_date = self._get_trading_day(stock_code, target_date, day)
                if not post_date:
                    # 无数据则填充NaN（仅涨跌幅字段）
                    result[f'{day}d_open_return(%)'] = None  # 开盘相对前收盘涨跌幅
                    result[f'{day}d_return(%)'] = None       # 当天自身涨跌幅（开→收）
                    continue
                
                # 仅获取计算涨跌幅必需的价格（用完即弃，不存入结果）
                post_open = self._get_price('open', stock_code, post_date)
                post_close = self._get_price('close', stock_code, post_date)
                
                # 计算2个核心涨跌幅指标（不保留Nd_open/Nd_close）
                open_return = None  # 指标1：开盘价相对前一天收盘价的涨跌幅
                day_return = None   # 指标2：当天开盘价→收盘价的涨跌幅
                if post_open and prev_close and prev_close != 0:
                    open_return = round((post_open - prev_close) / prev_close * 100, 2)
                if post_open and post_close and post_open != 0:
                    day_return = round((post_close - post_open) / post_open * 100, 2)
                
                # 仅存入涨跌幅字段（无Nd_open/Nd_close）
                result[f'{day}d_open_return(%)'] = open_return
                result[f'{day}d_return(%)'] = day_return
                
                # 更新前一天收盘价（用于下一天计算）
                prev_close = post_close if post_close else prev_close
            
            results.append(result)
        
        # 整理结果：按target_date降序排列，保留2位小数
        result_df = pd.DataFrame(results).sort_values(by='target_date', ascending=False).reset_index(drop=True)
        numeric_cols = result_df.select_dtypes(include=['float64', 'int64']).columns
        result_df[numeric_cols] = result_df[numeric_cols].round(2)
        
        print(f"后续10天信息计算完成：共{len(result_df)}条记录（仅含日期+涨跌幅，已移除Nd_open/Nd_close）")
        return result_df

    # ------------------------------
    # 简化：黑名单功能（保留基础逻辑）
    # ------------------------------
    def load_blacklist(self, blacklist_file):
        """加载黑名单（每行一个股票代码）"""
        try:
            with open(blacklist_file, 'r') as f:
                self.blacklist = [line.strip() for line in f if line.strip()]
            print(f"加载黑名单成功：共{len(self.blacklist)}只股票")
        except Exception as e:
            self.blacklist = []
            print(f"加载黑名单失败：{e}（将跳过黑名单筛选）")
    
    def filter_blacklist(self):
        """用黑名单过滤股票（仅在MA筛选前执行）"""
        if not hasattr(self, 'blacklist') or not self.blacklist:
            print("无黑名单，跳过黑名单筛选")
            return
        
        # 过滤基础股票的交易日期字典
        self.trading_dates = {
            code: dates for code, dates in self.trading_dates.items()
            if code not in self.blacklist
        }
        print(f"黑名单筛选完成：剩余{len(self.trading_dates)}只股票")
        
    # ------------------------------
    # 简化：资源释放
    # ------------------------------
    def close(self):
        self.conn.close()
        print("数据库连接已关闭")


# ------------------------------
# 主执行逻辑（结果仅含“日期+涨跌幅”）
# ------------------------------
if __name__ == "__main__":
    # 1. 配置参数（按需修改）
    DB_PATH = "../stock_lday_data.duckdb"
    BLACKLIST_FILE = "../filter/blacklist.txt"
    DAY_NUM = 45  # 连续MA10>MA14的目标天数（如30、60）
    SORT_ASCENDING = False  # 排序方向：False=降序（最新日期在前），True=升序
    
    # 2. 初始化并执行流程
    analyzer = StockFilter(DB_PATH, DAY_NUM)
    try:
        # 步骤1：加载并应用黑名单（可选）
        analyzer.load_blacklist(BLACKLIST_FILE)
        analyzer.filter_blacklist()
        
        # 步骤2：筛选“连续DAY_NUM天MA10>MA14”的股票及达标日期
        analyzer.filter_continuous_ma()
        
        # 步骤3：查看达标日期示例
        print(f"\n=== 达标日期示例（连续满{DAY_NUM}天MA10>MA14的当天）===")
        if not analyzer.ma_target_dates.empty:
            display_dates = analyzer.ma_target_dates.sort_values(by='target_date', ascending=SORT_ASCENDING).head(10)
            print(display_dates)
        else:
            print("无符合条件的达标日期")
        
        # 步骤4：计算达标日期后10天的核心信息（仅日期+涨跌幅）
        post_10d_df = analyzer.calculate_post_10d_info()
        
        # 步骤5：保存结果（无Nd_open/Nd_close，按target_date排序）
        if not post_10d_df.empty:
            output_filename = f"ma10_gt_ma14_{DAY_NUM}day_post10d.csv"
            post_10d_df.to_csv(output_filename, index=False)
            print(f"\n结果已保存至：{output_filename}（仅含日期+涨跌幅，按target_date{'升序' if SORT_ASCENDING else '降序'}排列）")
            
            # 打印结果示例（关键列，无任何价格列冗余）
            print(f"\n=== 后续10天信息示例（仅核心列）===")
            key_cols = [
                'stock_code', 'target_date', 'target_day_return(%)',
                '1d_open_return(%)', '1d_return(%)',  # 第1天涨跌幅
                '10d_open_return(%)', '10d_return(%)'  # 第10天涨跌幅
            ]
            print(post_10d_df[key_cols].head(10))
    
    finally:
        analyzer.close()
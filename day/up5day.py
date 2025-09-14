import duckdb
import pandas as pd
import numpy as np
from datetime import datetime

class StockFilter:
    def __init__(self, db_path, day_num=30):
        """初始化：连接数据库、加载基础股票列表、预加载价格数据"""
        self.conn = duckdb.connect(db_path)
        self.filtered_stocks = None  # 筛选后的股票列表
        self.day_num = day_num  # 连续MA10>MA14且close>MA14的目标天数
        self.bull_days = 5  # 连续阳线（收盘>开盘）的目标天数（固定为5，可按需调整）
        # 步骤1：先加载符合基础条件的股票（6/0/3开头、排除688、开盘价有效）
        self.trading_dates = self._load_base_stocks()
        # 步骤2：预加载开盘价/收盘价（用于判断阳线和计算涨跌幅）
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
        """保留：加载开盘价/收盘价（判断阳线、计算涨跌幅必需）"""
        valid_stocks = list(self.trading_dates.keys())
        if not valid_stocks:
            return {'open': pd.DataFrame(), 'close': pd.DataFrame()}
        
        stocks_str = ", ".join([f"'{code}'" for code in valid_stocks])
        price_data = {}
        
        # 1. 开盘价（判断阳线、计算涨跌幅必需）
        open_df = self.conn.execute(f"""
            SELECT stock_code, DATE_TRUNC('day', datetime) AS trade_date, ROUND(open_price, 2) AS open_price
            FROM stock_minute_data
            WHERE stock_code IN ({stocks_str}) AND open_price > 0
            GROUP BY stock_code, trade_date, open_price
        """).fetchdf().pivot(index='trade_date', columns='stock_code', values='open_price')
        
        # 2. 收盘价（判断阳线、计算均线、涨跌幅必需）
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
    # 基础价格工具方法
    # ------------------------------
    def _get_price(self, price_type, stock_code, trade_date):
        """统一获取开盘价/收盘价"""
        if price_type not in ['open', 'close']:
            return None
        try:
            return round(self.price_cache[price_type].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    def _get_trading_day(self, stock_code, base_date, offset, need=False):
        """获取基准日期偏移offset后的交易日"""
        if stock_code not in self.trading_dates:
            return None
        dates = self.trading_dates[stock_code]
        try:
            idx = dates.index(base_date)
            target_idx = idx + offset
            if need:
                return dates[target_idx] if 0 <= target_idx < len(dates) else dates[-1]
            else:
                return dates[target_idx] if 0 <= target_idx < len(dates) else None
        except ValueError:
            return None
    
    # ------------------------------
    # 核心修改：将连续5天阳线的最后一天作为target_date
    # ------------------------------
    def filter_continuous_ma(self):
        """修改：①筛选双条件强势区间；②区间内找连续5阳线的区间；③以连续阳线最后一天作为目标日期；④排除目标日后10天的重复信号"""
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
            -- 步骤1：计算每日MA10/MA14，标记双条件达标（MA10>MA14 + close>MA14）+ 是否阳线（close>open）
            WITH daily_ma AS (
                SELECT 
                    stock_code,
                    DATE_TRUNC('day', datetime) AS trade_date,
                    open_price,  -- 用于判断阳线（close>open）
                    close_price,
                    -- 10日移动平均
                    AVG(close_price) OVER (
                        PARTITION BY stock_code 
                        ORDER BY DATE_TRUNC('day', datetime)
                        ROWS BETWEEN 9 PRECEDING AND CURRENT ROW
                    ) AS ma10,
                    -- 14日移动平均
                    AVG(close_price) OVER (
                        PARTITION BY stock_code 
                        ORDER BY DATE_TRUNC('day', datetime)
                        ROWS BETWEEN 13 PRECEDING AND CURRENT ROW
                    ) AS ma14,
                    -- 标记1：是否满足双条件（MA10>MA14 + close>MA14）
                    CASE WHEN ma10 IS NOT NULL AND ma14 IS NOT NULL 
                         AND ma10 > ma14 AND close_price > ma14 
                         THEN 1 ELSE 0 END AS is_qualified,
                    -- 标记2：是否为阳线（收盘>开盘）
                    CASE WHEN open_price > 0 AND close_price > 0 AND close_price > open_price 
                         THEN 1 ELSE 0 END AS is_bull
                FROM stock_minute_data
                WHERE 
                    stock_code IN ({stocks_str}) 
                    AND open_price > 0
                    AND close_price > 0
                GROUP BY stock_code, DATE_TRUNC('day', datetime), open_price, close_price
                ORDER BY stock_code, DATE_TRUNC('day', datetime)
            ),
            -- 步骤2：分割双条件达标的强势区间
            qualified_groups AS (
                SELECT 
                    *,
                    SUM(CASE WHEN is_qualified = 0 THEN 1 ELSE 0 END) OVER (
                        PARTITION BY stock_code 
                        ORDER BY trade_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS qualified_group_id
                FROM daily_ma
            ),
            -- 步骤3：筛选连续≥DAY_NUM天的强势区间
            valid_qualified_ranges AS (
                SELECT 
                    stock_code,
                    qualified_group_id,
                    MIN(trade_date) AS range_start,
                    MAX(trade_date) AS range_end,
                    COUNT(*) AS continuous_qualified_days
                FROM qualified_groups
                WHERE is_qualified = 1
                GROUP BY stock_code, qualified_group_id
                HAVING COUNT(*) >= {self.day_num}
            ),
            -- 步骤4：仅保留强势区间内的日期
            qualified_days_only AS (
                SELECT 
                    qg.*
                FROM qualified_groups qg
                INNER JOIN valid_qualified_ranges vqr 
                    ON qg.stock_code = vqr.stock_code 
                    AND qg.qualified_group_id = vqr.qualified_group_id
                WHERE qg.is_qualified = 1  -- 确保在强势区间内
            ),
            -- 步骤5：标记连续阳线的区间
            bull_groups AS (
                SELECT 
                    *,
                    -- 逻辑：非阳线日分组ID+1，阳线日分组ID不变
                    SUM(CASE WHEN is_bull = 0 THEN 1 ELSE 0 END) OVER (
                        PARTITION BY stock_code 
                        ORDER BY trade_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS bull_group_id
                FROM qualified_days_only
            ),
            -- 步骤6：筛选连续≥5天的阳线区间
            valid_bull_ranges AS (
                SELECT 
                    stock_code,
                    bull_group_id,
                    MIN(trade_date) AS bull_start_date,  -- 连续5阳线的起始日
                    MAX(trade_date) AS bull_end_date,    -- 连续5阳线的最后一天（核心修改点）
                    COUNT(*) AS continuous_bull_days
                FROM bull_groups
                WHERE is_bull = 1  -- 仅保留阳线日
                GROUP BY stock_code, bull_group_id
                HAVING COUNT(*) >= {self.bull_days}  -- 筛选连续≥5天阳线
            ),
            -- 步骤7：提取连续5阳线的最后一天作为候选target_date（核心修改点）
            bull_target_dates AS (
                SELECT 
                    stock_code,
                    bull_end_date AS target_date  -- 改为使用连续5阳线的最后一天
                FROM valid_bull_ranges
            )
            -- 步骤8：输出候选目标日期
            SELECT 
                stock_code,
                target_date
            FROM bull_target_dates
            ORDER BY target_date DESC
        ) AS target_data
        """
        # 第一步：SQL筛选出“强势区间内连续5阳线的最后一天”（候选目标日期）
        candidate_dates = self.conn.execute(query).fetchdf()
        if candidate_dates.empty:
            self.ma_target_dates = pd.DataFrame(columns=['stock_code', 'target_date'])
            self.filtered_stocks = []
            print(f"MA筛选完成：未找到符合条件的目标日期（连续{self.day_num}天MA10>MA14且close>MA14的区间内无连续{self.bull_days}天阳线）")
            return
        
        # 第二步：保留原有10天排除期逻辑
        candidate_dates = candidate_dates.sort_values(by=['stock_code', 'target_date']).reset_index(drop=True)
        exclude_records = {}  # {stock_code: [排除区间结束日列表]}
        valid_targets = []
        
        for _, row in candidate_dates.iterrows():
            stock_code = row['stock_code']
            bull_end_date = row['target_date']  # 连续5阳线的最后一天
            
            # 初始化排除记录
            if stock_code not in exclude_records:
                exclude_records[stock_code] = []
            
            # 判断当前日期是否在排除区间内
            is_excluded = False
            for exclude_end in exclude_records[stock_code]:
                if exclude_end is not None and bull_end_date <= exclude_end:
                    is_excluded = True
                    break
            
            if not is_excluded:
                # 计算排除区间结束日（最后一天+9个交易日=共10天）
                exclude_end_date = self._get_trading_day(stock_code, bull_end_date, 9, need=True)
                if exclude_end_date is not None:
                    exclude_records[stock_code].append(exclude_end_date)
                valid_targets.append(row)
        
        # 更新最终有效目标日期
        self.ma_target_dates = pd.DataFrame(valid_targets).sort_values(by='target_date', ascending=False).reset_index(drop=True)
        self.filtered_stocks = self.ma_target_dates['stock_code'].unique().tolist()
        
        # 输出筛选统计
        total_candidates = len(candidate_dates)
        excluded_count = total_candidates - len(valid_targets)
        print(f"MA筛选完成：①连续{self.day_num}天MA10>MA14且close>MA14的区间内找到{total_candidates}个连续{self.bull_days}天阳线的最后一天；②排除{excluded_count}个落在“前10天排除区间”的日期；③最终保留{len(self.ma_target_dates)}个有效目标日期（涉及{len(self.filtered_stocks)}只股票）")
    
    # ------------------------------
    # 保留原有逻辑：计算目标日期后10天信息
    # ------------------------------
    def calculate_post_10d_info(self):
        """结果包含“目标日期基础数据+后续10天涨跌幅”"""
        if self.ma_target_dates.empty:
            print("无达标日期，跳过后续10天信息计算")
            return pd.DataFrame()
        
        results = []
        for _, row in self.ma_target_dates.iterrows():
            stock_code = row['stock_code']
            target_date = row['target_date']  # 强势区间内连续5阳线的最后一天
            
            # 1. 获取目标日期的基础数据
            target_open = self._get_price('open', stock_code, target_date)
            target_close = self._get_price('close', stock_code, target_date)
            
            # 2. 计算目标日期自身的涨跌幅（验证阳线）
            target_day_return = round((target_close - target_open) / target_open * 100, 2) if (target_open and target_close and target_open != 0) else None
            
            # 3. 初始化结果字典
            result = {
                'stock_code': stock_code,
                'target_date': target_date,  # 连续5阳线的最后一天
                'target_open': target_open,
                'target_close': target_close,
                'target_day_return(%)': target_day_return  # 最后一天的涨跌幅（应为正值）
            }
            
            # 4. 计算后续1~10天涨跌幅
            prev_close = target_close
            for day in range(1, 11):
                post_date = self._get_trading_day(stock_code, target_date, day)
                if not post_date:
                    result[f'{day}d_open_return(%)'] = None
                    result[f'{day}d_return(%)'] = None
                    continue
                
                post_open = self._get_price('open', stock_code, post_date)
                post_close = self._get_price('close', stock_code, post_date)
                
                # 开盘相对前收盘涨跌幅
                open_return = round((post_open - prev_close) / prev_close * 100, 2) if (post_open and prev_close and prev_close != 0) else None
                # 当天开收涨跌幅
                day_return = round((post_close - post_open) / post_open * 100, 2) if (post_open and post_close and post_open != 0) else None
                
                result[f'{day}d_open_return(%)'] = open_return
                result[f'{day}d_return(%)'] = day_return
                
                prev_close = post_close if post_close else prev_close
            
            results.append(result)
        
        # 整理结果
        result_df = pd.DataFrame(results).sort_values(by='target_date', ascending=False).reset_index(drop=True)
        numeric_cols = result_df.select_dtypes(include=['float64', 'int64']).columns
        result_df[numeric_cols] = result_df[numeric_cols].round(2)
        
        print(f"后续10天信息计算完成：共{len(result_df)}条记录（含目标日期开盘/收盘价，用于验证阳线）")
        return result_df

    # ------------------------------
    # 未修改：黑名单功能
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
        
        self.trading_dates = {
            code: dates for code, dates in self.trading_dates.items()
            if code not in self.blacklist
        }
        print(f"黑名单筛选完成：剩余{len(self.trading_dates)}只股票")
        
    # ------------------------------
    # 未修改：资源释放
    # ------------------------------
    def close(self):
        self.conn.close()
        print("数据库连接已关闭")


# ------------------------------
# 主执行逻辑
# ------------------------------
if __name__ == "__main__":
    # 1. 配置参数（按需修改）
    DB_PATH = "../stock_lday_data.duckdb"
    BLACKLIST_FILE = "../filter/blacklist.txt"
    DAY_NUM = 15  # 连续“MA10>MA14且close>MA14”的目标天数
    SORT_ASCENDING = False  # 排序方向：False=降序（最新日期在前）
    
    # 2. 初始化并执行流程
    analyzer = StockFilter(DB_PATH, DAY_NUM)
    try:
        # 步骤1：加载并应用黑名单（可选）
        analyzer.load_blacklist(BLACKLIST_FILE)
        analyzer.filter_blacklist()
        
        # 步骤2：筛选有效目标日期（强势区间+连续5阳线最后一天+10天排除期）
        analyzer.filter_continuous_ma()
        
        # 步骤3：查看有效目标日期示例
        print(f"\n=== 有效目标日期示例（强势区间内连续{analyzer.bull_days}天阳线的最后一天，且不在前10天排除期内）===")
        if not analyzer.ma_target_dates.empty:
            display_dates = analyzer.ma_target_dates.sort_values(by='target_date', ascending=SORT_ASCENDING).head(10)
            print(display_dates)
        else:
            print("无符合条件的有效目标日期")
        
        # 步骤4：计算后续10天的核心信息
        post_10d_df = analyzer.calculate_post_10d_info()
        
        # 步骤5：保存结果
        if not post_10d_df.empty:
            output_filename = f"ma10_gt_ma14_close_gt_ma14_{DAY_NUM}day_continuous{analyzer.bull_days}bull_lastday_exclude10d_post10d.csv"
            post_10d_df.to_csv(output_filename, index=False)
            print(f"\n结果已保存至：{output_filename}（含目标日期开盘/收盘价，可验证阳线）")
            
            # 打印结果示例
            print(f"\n=== 后续10天信息示例（核心列）===")
            key_cols = [
                'stock_code', 'target_date', 'target_open', 'target_close', 'target_day_return(%)',
                '1d_return(%)', '5d_return(%)', '10d_return(%)'
            ]
            print(post_10d_df[key_cols].head(10))
    
    finally:
        analyzer.close()

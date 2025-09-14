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
        # 步骤1：先加载符合基础条件的股票（6/0/3开头、排除688、开盘价有效）
        self.trading_dates = self._load_base_stocks()
        # 步骤2：预加载开盘价/收盘价/最低价（用于判断触碰MA10和计算涨跌幅）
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
        """保留：加载开盘价/收盘价/最低价（分别用于涨跌幅计算、均线判断、触碰MA10判断）"""
        valid_stocks = list(self.trading_dates.keys())
        if not valid_stocks:
            return {'open': pd.DataFrame(), 'close': pd.DataFrame(), 'low': pd.DataFrame()}
        
        stocks_str = ", ".join([f"'{code}'" for code in valid_stocks])
        price_data = {}
        
        # 1. 开盘价（计算“当天自身涨跌幅”必需）
        open_df = self.conn.execute(f"""
            SELECT stock_code, DATE_TRUNC('day', datetime) AS trade_date, ROUND(open_price, 2) AS open_price
            FROM stock_minute_data
            WHERE stock_code IN ({stocks_str}) AND open_price > 0
            GROUP BY stock_code, trade_date, open_price
        """).fetchdf().pivot(index='trade_date', columns='stock_code', values='open_price')
        
        # 2. 收盘价（计算均线、涨跌幅、close>MA14判断必需）
        close_df = self.conn.execute(f"""
            SELECT stock_code, DATE_TRUNC('day', datetime) AS trade_date, ROUND(close_price, 2) AS close_price
            FROM stock_minute_data
            WHERE stock_code IN ({stocks_str}) AND close_price > 0
            GROUP BY stock_code, trade_date, close_price
        """).fetchdf().pivot(index='trade_date', columns='stock_code', values='close_price')
        
        # 3. 最低价（判断是否触碰到MA10必需）
        low_df = self.conn.execute(f"""
            SELECT stock_code, DATE_TRUNC('day', datetime) AS trade_date, ROUND(low_price, 2) AS low_price
            FROM stock_minute_data
            WHERE stock_code IN ({stocks_str}) AND low_price > 0
            GROUP BY stock_code, trade_date, low_price
        """).fetchdf().pivot(index='trade_date', columns='stock_code', values='low_price')
        
        price_data['open'] = open_df
        price_data['close'] = close_df
        price_data['low'] = low_df
        return price_data
    
    # ------------------------------
    # 基础价格工具方法（支持open/close/low三种类型）
    # ------------------------------
    def _get_price(self, price_type, stock_code, trade_date):
        """统一获取开盘价/收盘价/最低价"""
        if price_type not in ['open', 'close', 'low']:
            return None
        try:
            return round(self.price_cache[price_type].loc[trade_date, stock_code], 2)
        except (KeyError, IndexError, TypeError):
            return None
    
    def _get_trading_day(self, stock_code, base_date, offset, need = False):
        """获取基准日期偏移offset后的交易日（offset>0=后N天，offset<0=前N天）"""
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
    # 核心修改：将“触碰MA14”改为“触碰MA10”，其他逻辑不变
    # ------------------------------
    def filter_continuous_ma(self):
        """修改：①筛选双条件强势区间；②连续触碰MA10只保留第一天；③排除第一天后10个交易日的触碰"""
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
            -- 步骤1：计算每日MA10、MA14，标记双条件达标（MA10>MA14 + close>MA14）
            WITH daily_ma AS (
                SELECT 
                    stock_code,
                    DATE_TRUNC('day', datetime) AS trade_date,
                    close_price,
                    low_price,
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
                    CASE WHEN ma10 IS NOT NULL AND ma14 IS NOT NULL 
                         AND ma10 > ma14 AND close_price > ma14 
                         THEN 1 ELSE 0 END AS is_qualified
                FROM stock_minute_data
                WHERE 
                    stock_code IN ({stocks_str}) 
                    AND close_price > 0
                    AND low_price > 0
                GROUP BY stock_code, DATE_TRUNC('day', datetime), close_price, low_price
                ORDER BY stock_code, DATE_TRUNC('day', datetime)
            ),
            -- 步骤2：分割双条件连续达标的强势区间
            group_marker AS (
                SELECT 
                    *,
                    SUM(CASE WHEN is_qualified = 0 THEN 1 ELSE 0 END) OVER (
                        PARTITION BY stock_code 
                        ORDER BY trade_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS group_id
                FROM daily_ma
            ),
            -- 步骤3：筛选连续≥DAY_NUM天的强势区间
            valid_ma_ranges AS (
                SELECT 
                    stock_code,
                    group_id,
                    MIN(trade_date) AS range_start,
                    MAX(trade_date) AS range_end,
                    COUNT(*) AS continuous_days
                FROM group_marker
                WHERE is_qualified = 1
                GROUP BY stock_code, group_id
                HAVING COUNT(*) >= {self.day_num}
            ),
            -- 步骤4：标记强势区间内“触碰MA10”的日期（1=触碰，0=不触碰）→ 核心修改：MA14→MA10
            touch_marker AS (
                SELECT 
                    gm.stock_code,
                    gm.trade_date,
                    gm.ma10,  -- 改为获取MA10
                    gm.low_price,
                    -- 标记当天是否触碰MA10（核心修改：low_price ≤ ma10）
                    CASE WHEN gm.low_price <= gm.ma10 AND gm.ma10 IS NOT NULL 
                         THEN 1 ELSE 0 END AS is_touch
                FROM group_marker gm
                INNER JOIN valid_ma_ranges vmr 
                    ON gm.stock_code = vmr.stock_code 
                    AND gm.group_id = vmr.group_id
                WHERE gm.is_qualified = 1  -- 仅在强势区间内
            ),
            -- 步骤5：标记“连续触碰MA10”的区间（同一区间共享相同group_id）→ 逻辑不变，仅区间含义变为MA10
            touch_groups AS (
                SELECT 
                    *,
                    -- 逻辑：不触碰时分组ID+1，触碰时分组ID不变，实现连续触碰分组
                    SUM(CASE WHEN is_touch = 0 THEN 1 ELSE 0 END) OVER (
                        PARTITION BY stock_code 
                        ORDER BY trade_date
                        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                    ) AS touch_group_id
                FROM touch_marker
            ),
            -- 步骤6：提取每个“连续触碰MA10区间”的第一天（核心：连续触碰只留第一天）
            first_touch_dates AS (
                SELECT 
                    stock_code,
                    touch_group_id,
                    MIN(trade_date) AS target_date  -- 连续触碰MA10的第一天
                FROM touch_groups
                WHERE is_touch = 1  -- 仅保留触碰MA10的日期
                GROUP BY stock_code, touch_group_id
            )
            -- 步骤7：输出连续触碰MA10的第一天（后续10天排除在Python中处理）
            SELECT 
                stock_code,
                target_date
            FROM first_touch_dates
            ORDER BY target_date DESC
        ) AS target_data
        """
        # 第一步：SQL筛选出“连续触碰MA10的第一天”（候选目标日期）
        candidate_dates = self.conn.execute(query).fetchdf()
        if candidate_dates.empty:
            self.ma_target_dates = pd.DataFrame(columns=['stock_code', 'target_date'])
            self.filtered_stocks = []
            print(f"MA筛选完成：未找到符合条件的目标日期（连续{self.day_num}天MA10>MA14且close>MA14的区间内无触碰MA10的日期）")
            return
        
        # 第二步：Python处理“排除第一天后10个交易日（共10天）的触碰”→ 逻辑完全不变
        candidate_dates = candidate_dates.sort_values(by=['stock_code', 'target_date']).reset_index(drop=True)
        exclude_records = {}  # 存储每个股票的“排除区间结束日期”：{stock_code: [exclude_end1, exclude_end2, ...]}
        valid_targets = []    # 最终有效目标日期列表
        
        for _, row in candidate_dates.iterrows():
            stock_code = row['stock_code']
            first_touch_date = row['target_date']
            
            # 初始化该股票的排除记录
            if stock_code not in exclude_records:
                exclude_records[stock_code] = []
            
            # 判断当前“连续触碰第一天”是否落在任何排除区间内
            is_excluded = False
            for exclude_end in exclude_records[stock_code]:
                # 只比较有效的排除区间（排除None值）
                if exclude_end is not None and first_touch_date <= exclude_end:
                    is_excluded = True
                    break  # 落在排除区间内，跳过
            
            if not is_excluded:
                # 计算排除区间结束日期（first_touch_date + 9个交易日 = 共10天）
                exclude_end_date = self._get_trading_day(stock_code, first_touch_date, 9, True)
                # 只添加有效的排除区间（排除None值，避免后续比较出错）
                if exclude_end_date is not None:
                    exclude_records[stock_code].append(exclude_end_date)
                valid_targets.append(row)
        
        # 更新为最终有效目标日期（按日期降序）
        self.ma_target_dates = pd.DataFrame(valid_targets).sort_values(by='target_date', ascending=False).reset_index(drop=True)
        self.filtered_stocks = self.ma_target_dates['stock_code'].unique().tolist()
        
        # 输出筛选统计（更新为MA10触碰逻辑）
        total_candidates = len(candidate_dates)
        excluded_count = total_candidates - len(valid_targets)
        print(f"MA筛选完成：①连续{self.day_num}天MA10>MA14且close>MA14的区间内找到{total_candidates}个连续触碰MA10的第一天；②排除{excluded_count}个落在“前10天排除区间”的日期；③最终保留{len(self.ma_target_dates)}个有效目标日期（涉及{len(self.filtered_stocks)}只股票）")
    
    # ------------------------------
    # 核心修改：验证字段从target_ma14改为target_ma10（匹配触碰MA10逻辑）
    # ------------------------------
    def calculate_post_10d_info(self):
        """结果仅包含“达标当天基础数据”和“后续10天涨跌幅”，验证字段改为MA10"""
        if self.ma_target_dates.empty:
            print("无达标日期，跳过后续10天信息计算")
            return pd.DataFrame()
        
        results = []
        for _, row in self.ma_target_dates.iterrows():
            stock_code = row['stock_code']
            target_date = row['target_date']  # 最终有效目标日期（连续触碰MA10第一天且不在10天排除期内）
            
            # 1. 获取达标当天的核心数据（验证字段改为target_ma10）
            target_open = self._get_price('open', stock_code, target_date)
            target_close = self._get_price('close', stock_code, target_date)
            target_low = self._get_price('low', stock_code, target_date)
            target_ma10 = self._get_ma10(stock_code, target_date)  # 核心修改：获取MA10而非MA14
            
            # 2. 计算达标当天的开收涨跌幅→逻辑不变
            target_day_return = round((target_close - target_open) / target_open * 100, 2) if (target_open and target_close and target_open != 0) else None
            
            # 3. 初始化结果字典（验证字段改为target_ma10）
            result = {
                'stock_code': stock_code,
                'target_date': target_date,
                'target_open': target_open,
                'target_close': target_close,
                'target_low': target_low,
                'target_ma10': target_ma10,  # 核心修改：验证low≤ma10
                'target_day_return(%)': target_day_return
            }
            
            # 4. 计算后续1~10天的涨跌幅→逻辑完全不变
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
        
        # 整理结果→逻辑不变
        result_df = pd.DataFrame(results).sort_values(by='target_date', ascending=False).reset_index(drop=True)
        numeric_cols = result_df.select_dtypes(include=['float64', 'int64']).columns
        result_df[numeric_cols] = result_df[numeric_cols].round(2)
        
        print(f"后续10天信息计算完成：共{len(result_df)}条记录（含target_low和target_ma10用于验证触碰MA10逻辑）")
        return result_df

    # ------------------------------
    # 核心修改：新增_get_ma10方法（替代原_get_ma14，用于验证触碰MA10）
    # ------------------------------
    def _get_ma10(self, stock_code, trade_date):
        """从数据库查询指定股票指定日期的MA10（用于验证low≤ma10）"""
        if stock_code not in self.trading_dates or trade_date not in self.trading_dates[stock_code]:
            return None
        
        # 计算MA10需要“当天及前9天”共10个交易日的收盘价（核心修改：MA14需14天→MA10需10天）
        date_idx = self.trading_dates[stock_code].index(trade_date)
        if date_idx < 9:  # 前9天不足，MA10无效（核心修改：13→9）
            return None
        
        # 获取前9天到当天的10个交易日（核心修改：13→9，14→10）
        required_dates = self.trading_dates[stock_code][date_idx-9 : date_idx+1]
        dates_str = ", ".join([f"'{d.strftime('%Y-%m-%d')}'" for d in required_dates])
        
        # 查询这10天的收盘价并计算MA10（核心修改：MA14→MA10）
        query = f"""
        SELECT ROUND(AVG(close_price), 2) AS ma10
        FROM stock_minute_data
        WHERE 
            stock_code = '{stock_code}'
            AND DATE_TRUNC('day', datetime) IN ({dates_str})
            AND close_price > 0
        GROUP BY stock_code
        """
        try:
            ma10 = self.conn.execute(query).fetchone()[0]
            return ma10
        except:
            return None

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
# 主执行逻辑（更新输出标识为MA10）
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
        
        # 步骤2：筛选有效目标日期（连续触碰MA10只留第一天+排除10天期）
        analyzer.filter_continuous_ma()
        
        # 步骤3：查看有效目标日期示例（更新描述为MA10）
        print(f"\n=== 有效目标日期示例（连续触碰MA10只留第一天，且不在前10天排除期内）===")
        if not analyzer.ma_target_dates.empty:
            display_dates = analyzer.ma_target_dates.sort_values(by='target_date', ascending=SORT_ASCENDING).head(10)
            print(display_dates)
        else:
            print("无符合条件的有效目标日期")
        
        # 步骤4：计算后续10天的核心信息
        post_10d_df = analyzer.calculate_post_10d_info()
        
        # 步骤5：保存结果（文件名更新为MA10标识）
        if not post_10d_df.empty:
            output_filename = f"ma10_gt_ma14_close_gt_ma14_{DAY_NUM}day_first_touch_ma10_exclude10d_post10d.csv"
            post_10d_df.to_csv(output_filename, index=False)
            print(f"\n结果已保存至：{output_filename}（含target_ma10用于验证触碰MA10逻辑）")
            
            # 打印结果示例（验证列更新为target_ma10）
            print(f"\n=== 后续10天信息示例（核心列+验证列）===")
            key_cols = [
                'stock_code', 'target_date', 'target_close', 'target_low', 'target_ma10',  # 基础+MA10验证列
                'target_day_return(%)', '1d_return(%)', '10d_return(%)'                    # 涨跌幅列
            ]
            print(post_10d_df[key_cols].head(10))
    
    finally:
        analyzer.close()
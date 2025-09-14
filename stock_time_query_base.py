import duckdb
import time
from abc import ABC, abstractmethod

class StockTimeQueryBase(ABC):
    """股票时间查询基础类，提供通用功能，子类需实现具体查询逻辑"""
    
    def __init__(self, db_path="stock_minute_data.duckdb"):
        """
        初始化查询器
        
        参数:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self.conn = None
    
    def connect(self):
        """连接到DuckDB数据库"""
        try:
            self.conn = duckdb.connect(self.db_path)
            print(f"成功连接到数据库: {self.db_path}")
            return True
        except Exception as e:
            print(f"数据库连接失败: {str(e)}")
            return False
    
    def close(self):
        """关闭数据库连接"""
        if self.conn:
            self.conn.close()
            self.conn = None
            print("数据库连接已关闭")
    
    def get_total_records(self):
        """获取数据库总记录数"""
        if not self.conn:
            print("请先连接数据库")
            return 0
        return self.conn.execute("SELECT COUNT(*) FROM stock_minute_data").fetchone()[0]
    
    def get_stock_codes(self):
        """获取所有股票代码列表"""
        if not self.conn:
            print("请先连接数据库")
            return []
        return [row[0] for row in self.conn.execute("SELECT DISTINCT stock_code FROM stock_minute_data").fetchall()]
    
    def get_date_range(self):
        """获取数据库中的日期范围"""
        if not self.conn:
            print("请先连接数据库")
            return None, None
            
        min_date = self.conn.execute("SELECT MIN(DATE(datetime)) FROM stock_minute_data").fetchone()[0]
        max_date = self.conn.execute("SELECT MAX(DATE(datetime)) FROM stock_minute_data").fetchone()[0]
        return min_date, max_date
    
    def _execute_query(self, sql, params=None):
        """
        执行SQL查询（内部使用）
        
        参数:
            sql: SQL查询语句
            params: 查询参数
            
        返回:
            查询结果列表
        """
        if not self.conn:
            print("请先连接数据库")
            return []
        
        try:
            start_time = time.time()
            if params:
                result = self.conn.execute(sql, params).fetchall()
            else:
                result = self.conn.execute(sql).fetchall()
            elapsed = time.time() - start_time
            print(f"查询完成，耗时 {elapsed:.4f} 秒，返回 {len(result)} 条记录")
            return result
        except Exception as e:
            print(f"查询失败: {str(e)}")
            return []
    
    @abstractmethod
    def query(self, start_date=None, end_date=None):
        """
        抽象查询方法，子类必须实现
        
        参数:
            start_date: 开始日期(格式YYYY-MM-DD)
            end_date: 结束日期(格式YYYY-MM-DD)
            
        返回:
            格式化的查询结果列表
        """
        pass
    
    def print_results(self, results):
        """打印查询结果（可在子类中重写以适应不同结果格式）"""
        if not results:
            print("没有找到符合条件的记录")
            return
        
        # 默认打印格式，假设结果包含stock_code, date, 基准价, 对比价, 涨跌幅
        print(f"\n共找到 {len(results)} 条符合条件的记录:")
        print(f"{'股票代码':<10} {'日期':<12} {'基准价':<10} {'对比价':<10} {'涨跌幅(%)':<10}")
        print("-" * 60)
        for item in results:
            print(
                f"{item['stock_code']:<10} "
                f"{item['date']:<12} "
                f"{item['base_price']:<10.2f} "
                f"{item['compare_price']:<10.2f} "
                f"{item['change_percent']:<10.2f}"
            )
    
    def save_results(self, results, filename="query_results.csv"):
        """保存查询结果为CSV文件（可在子类中重写）"""
        if not results:
            print("没有可保存的记录")
            return False
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                # 默认CSV格式
                f.write("股票代码,日期,基准价,对比价,涨跌幅(%)\n")
                for item in results:
                    f.write(
                        f"{item['stock_code']},"
                        f"{item['date']},"
                        f"{item['base_price']},"
                        f"{item['compare_price']},"
                        f"{item['change_percent']}%\n"
                    )
            print(f"结果已保存至: {filename}")
            return True
        except Exception as e:
            print(f"保存结果失败: {str(e)}")
            return False



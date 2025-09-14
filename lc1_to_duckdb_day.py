import struct
import os
import re
import duckdb
from tqdm import tqdm
import time
import pandas as pd

class LC1ToDuckDBImporter:
    """支持增量补充数据的LC1文件导入工具"""
    
    def __init__(self, lc1_dir, db_path="lc1_data.duckdb", file_end = '.lc1'):
        self.lc1_dir = lc1_dir
        self.db_path = db_path
        self.conn = None
        self.total_records = 0
        self.total_files = 0
        self.new_records = 0  # 新增记录计数器
        self.file_end = file_end
        
        
    def connect_db(self):
        """连接数据库并创建表结构"""
        try:
            self.conn = duckdb.connect(self.db_path)
            self.conn.execute("""
            CREATE TABLE IF NOT EXISTS stock_minute_data (
                stock_code VARCHAR,
                datetime TIMESTAMP,
                open_price FLOAT,
                high_price FLOAT,
                low_price FLOAT,
                close_price FLOAT,
                volume INTEGER,
                amount FLOAT
            )
            """)
            # 创建临时表用于批量检查重复
            self.conn.execute("""
            CREATE TEMPORARY TABLE IF NOT EXISTS temp_check (
                stock_code VARCHAR,
                datetime TIMESTAMP
            )
            """)
            print(f"成功连接到数据库: {self.db_path}，DuckDB版本: {duckdb.__version__}")
            return True
        except Exception as e:
            print(f"数据库连接失败: {str(e)}")
            return False
    
    def close_db(self):
        """关闭数据库连接"""
        if self.conn:
            try:
                self.conn.execute("COMMIT")
            except Exception as e:
                print(f"关闭数据库时提交事务失败: {str(e)}")
            self.conn.close()
            self.conn = None
            print("数据库连接已关闭")
    
    def parse_lc1_file(self, lc1_path):
        """解析LC1文件，返回结构化数据"""
        record_size = 32
        data = []
        
        try:
            with open(lc1_path, 'rb') as f:
                while True:
                    record = f.read(record_size)
                    if not record or len(record) < record_size:
                        break
                    
                    t = struct.unpack('IIIIIfII', record)
                    # print(lc1_path)
                    # print(t)
                    date = t[0]
                    open_price = round(t[1] / 100.0, 2)
                    high_price = round(t[2] / 100.0, 2)
                    low_price = round(t[3] / 100.0, 2)
                    close_price = round(t[4] / 100.0, 2)
                    amount = t[5]
                    volume = t[6] / 100
                    
                    # 转换日期时间格式
                    
                    mds = date % 10000
                    year = int(date / 10000) 
                    month = int(mds / 100)
                    day   = int(mds % 100)
                    hour = 0
                    minute = 0
                    # print(f"解析记录: {year}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}, 开盘价: {open_price}, 收盘价: {close_price} , 成交量: {volume}, 成交额: {amount}")
                    # exit(0)
                    try:
                        datetime_str = f"{year:04d}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}:00"
                        data.append((
                            datetime_str,
                            open_price,
                            high_price,
                            low_price,
                            close_price,
                            volume,
                            amount
                        ))
                    except:
                        continue
            
            return data
        except Exception as e:
            print(f"解析 {lc1_path} 失败: {str(e)}")
            return None

    def extract_stock_code(self, filename):
        """从文件名提取股票代码"""
        match = re.search(r'\d+', filename)
        return match.group() if match else filename

    def import_to_db(self, batch_size=50000, commit_interval=10):
        """支持增量导入，跳过已存在的记录"""
        if not self.conn:
            print("请先连接数据库")
            return False
        
        if not os.path.isdir(self.lc1_dir):
            print(f"错误: 目录 {self.lc1_dir} 不存在")
            return False
        
        lc1_files = [f for f in os.listdir(self.lc1_dir) if f.lower().endswith(self.file_end)]
        if not lc1_files:
            print(f"错误: 未找到LC1文件")
            return False
        
        print(f"找到 {len(lc1_files)} 个LC1文件，开始导入...")
        start_time = time.time()
        
        self.conn.execute("BEGIN")
        
        for i, file in enumerate(tqdm(lc1_files, desc="导入进度")):
            file_path = os.path.join(self.lc1_dir, file)
            stock_code = self.extract_stock_code(file)
            data = self.parse_lc1_file(file_path)
            
            if not data:
                continue
            
            self.total_files += 1
            self.total_records += len(data)
            
            # 转换为DataFrame并添加股票代码
            df = pd.DataFrame(
                data,
                columns=['datetime', 'open', 'high', 'low', 'close', 'volume', 'amount']
            )
            df['stock_code'] = stock_code
            self.conn.register('temp_df', df)
            
            try:
                # 步骤1: 清空临时检查表
                self.conn.execute("DELETE FROM temp_check")
                
                # 步骤2: 将当前批次的唯一标识（股票代码+时间）插入临时表
                self.conn.execute("""
                INSERT INTO temp_check (stock_code, datetime)
                SELECT stock_code, STRPTIME(datetime, '%Y-%m-%d %H:%M:%S')
                FROM temp_df
                """)
                
                # 步骤3: 只插入数据库中不存在的记录（通过左连接检查）
                self.conn.execute("""
                INSERT INTO stock_minute_data (
                    stock_code, datetime, open_price, high_price, 
                    low_price, close_price, volume, amount
                )
                SELECT 
                    t.stock_code,
                    STRPTIME(t.datetime, '%Y-%m-%d %H:%M:%S'),
                    t.open, t.high, t.low, t.close, t.volume, t.amount
                FROM temp_df t
                LEFT JOIN (
                    SELECT smd.stock_code, smd.datetime 
                    FROM stock_minute_data smd
                    JOIN temp_check tc 
                        ON smd.stock_code = tc.stock_code 
                        AND smd.datetime = tc.datetime
                ) existing 
                    ON t.stock_code = existing.stock_code
                    AND STRPTIME(t.datetime, '%Y-%m-%d %H:%M:%S') = existing.datetime
                WHERE existing.stock_code IS NULL  -- 只保留不存在的记录
                """)
                
                # 统计新增记录数
                new_count = self.conn.execute("""
                SELECT COUNT(*) FROM temp_check tc
                LEFT JOIN stock_minute_data smd
                    ON tc.stock_code = smd.stock_code 
                    AND tc.datetime = smd.datetime
                WHERE smd.stock_code IS NULL
                """).fetchone()[0]
                self.new_records += new_count
                
            except Exception as e:
                print(f"导入文件 {file} 失败: {str(e)}")
                self.conn.execute("ROLLBACK")
                self.conn.execute("BEGIN")
                continue
            
            if (i + 1) % commit_interval == 0:
                self.conn.execute("COMMIT")
                self.conn.execute("BEGIN")
        
        self.conn.execute("COMMIT")
        
        end_time = time.time()
        elapsed_time = end_time - start_time
        
        print(f"\n导入完成!")
        print(f"处理文件数: {self.total_files}")
        print(f"文件总记录数: {self.total_records}")
        print(f"新增记录数: {self.new_records}")  # 显示实际新增的记录
        print(f"耗时: {elapsed_time:.2f} 秒")
        return True

    def get_record_count(self):
        """获取数据库中总记录数"""
        if not self.conn:
            return 0
        return self.conn.execute("SELECT COUNT(*) FROM stock_minute_data").fetchone()[0]
    
    def sample_query(self):
        """查询示例数据"""
        if not self.conn:
            print("请先连接数据库")
            return
        
        print("\n示例查询结果 (前5条记录):")
        try:
            results = self.conn.execute("""
            SELECT stock_code, datetime, open_price, high_price, low_price, close_price
            FROM stock_minute_data
            ORDER BY datetime DESC
            LIMIT 5
            """).fetchall()
            
            if results:
                print(f"股票代码\t日期时间\t\t\t开盘价\t最高价\t最低价\t收盘价")
                print("-" * 90)
                for row in results:
                    print(f"{row[0]}\t{row[1]}\t{row[2]:.2f}\t{row[3]:.2f}\t{row[4]:.2f}\t{row[5]:.2f}")
        except Exception as e:
            print(f"查询失败: {str(e)}")


if __name__ == "__main__":
    lc1_directory = "/mnt/c/new_tdx/vipdoc/sh/lday/"
    importer = LC1ToDuckDBImporter(lc1_directory, "stock_lday_data.duckdb", '.day')
    
    if importer.connect_db():
        importer.import_to_db(batch_size=50000, commit_interval=20)
        print(f"数据库中总记录数: {importer.get_record_count()}")
        importer.sample_query()
        importer.close_db()

    lc1_directory = "/mnt/c/new_tdx/vipdoc/sz/lday/"
    importer = LC1ToDuckDBImporter(lc1_directory, "stock_lday_data.duckdb", '.day')
    
    if importer.connect_db():
        importer.import_to_db(batch_size=50000, commit_interval=20)
        print(f"数据库中总记录数: {importer.get_record_count()}")
        importer.sample_query()
        importer.close_db()
    
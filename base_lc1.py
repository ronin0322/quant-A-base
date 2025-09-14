import struct
import os
import re

class LC1ParserBase:
    """LC1文件解析基础类，提供文件解析和结果处理的基础功能"""
    
    def __init__(self, lc1_dir):
        """
        初始化解析器
        
        参数:
            lc1_dir: LC1文件所在目录
        """
        self.lc1_dir = lc1_dir
        self.all_results = []
        
    def parse_lc1_file(self, lc1_path):
        """解析LC1文件，返回包含日期和价格数据的列表"""
        record_size = 32  # 每条记录32字节
        data = []
        
        try:
            with open(lc1_path, 'rb') as f:
                while True:
                    record = f.read(record_size)
                    if not record or len(record) < record_size:
                        break  # 读取完毕
                    
                    t = struct.unpack('IfffffII', record)

                    date = t[0]
                    open_price = t[1]
                    high_price = t[2]
                    low_price = t[3]
                    close_price = t[4]
                    amount = t[5]
                    volume = t[6]
                    unknown1 = t[7]  # 未知字段，可能是交易所代码或其他信息
                    
                    # 转换日期格式
                    mins = (date >> 16) & 0xffff
                    mds = date & 0xffff              
                    year = int(mds / 2048) + 2004
                    month = int((mds % 2048) / 100)
                    day   = int((mds % 2048) % 100)
                    hour = int(mins / 60)
                    minute = int(mins % 60)
                    date_str = f"{year}-{month:02d}-{day:02d} {hour:02d}:{minute:02d}"

                    data.append({
                        'date': date_str,
                        'open': open_price,
                        'high': high_price,
                        'low': low_price,
                        'close': close_price,
                        'volume': volume,
                        'amount': amount
                    })
            
            # print(f"成功解析 {lc1_path}，共 {len(data)} 条记录")
            return data
            
        except Exception as e:
            print(f"解析 {lc1_path} 失败: {str(e)}")
            return None

    def find_5percent_rise_days(self, data, stock_code):
        """
        筛选符合条件的记录（基础方法，可在子类中重写）
        
        参数:
            data: 解析后的文件数据
            stock_code: 股票代码
            
        返回:
            符合条件的记录列表
        """
        # 基础实现返回空列表，子类应重写此方法
        return []
   

    def extract_stock_code(self, filename):
        """从文件名中提取股票代码（假设文件名格式如sz000099.lc1）"""
        # 使用正则表达式提取数字部分
        match = re.search(r'\d+', filename)
        if match:
            return match.group()
        return filename  # 如果提取失败，返回原始文件名

    def process_all_files(self):
        """处理目录下所有LC1文件"""
        print(f"正在处理目录: {self.lc1_dir}")
        
        # 检查目录是否存在
        if not os.path.isdir(self.lc1_dir):
            print(f"错误: 目录 {self.lc1_dir} 不存在")
            return False
        
        # 获取目录下所有.lc1文件
        lc1_files = [f for f in os.listdir(self.lc1_dir) if f.lower().endswith('.lc1')]
        
        if not lc1_files:
            print(f"错误: 在 {self.lc1_dir} 目录下未找到任何LC1文件")
            return False
        
        print(f"找到 {len(lc1_files)} 个LC1文件，开始处理...")
        
        # 重置结果列表
        self.all_results = []
        
        # 处理每个文件
        for file in lc1_files:
            file_path = os.path.join(self.lc1_dir, file)
            # 提取股票代码
            stock_code = self.extract_stock_code(file)
            # 解析文件
            data = self.parse_lc1_file(file_path)
            if data:
                # 查找符合条件的日期
                results = self.find_5percent_rise_days(data, stock_code)
                self.all_results.extend(results)
        
        # 按日期和股票代码排序结果
        self.all_results.sort(key=lambda x: (x['date'], x['stock_code']))
        return True

    def save_results(self, output_file="results.csv"):
        """保存结果到CSV文件"""
        if not self.all_results:
            print("没有可保存的结果")
            return False
        
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                # 写入表头
                header = ["股票代码", "日期", "开盘价", "最高价", "涨幅(%)"]
                f.write(",".join(header) + "\n")
                
                # 写入数据
                for item in self.all_results:
                    f.write(f"{item['stock_code']},{item['date']},{item['open']:.2f},{item['high']:.2f},{item['change_percent']:.2f}%\n")
            
            print(f"结果已保存至: {output_file}")
            return True
        except Exception as e:
            print(f"保存结果失败: {str(e)}")
            return False

    def print_results(self):
        """在控制台打印结果"""
        if self.all_results:
            print(f"\n共找到 {len(self.all_results)} 条符合条件的记录:")
            print("股票代码\t日期\t\t\t开盘价\t最高价\t涨幅(%)")
            print("-" * 80)
            for item in self.all_results:
                print(f"{item['stock_code']}\t{item['date']}\t{item['open']:.2f}\t{item['high']:.2f}\t{item['change_percent']:.2f}%")
        else:
            print("\n未找到任何符合条件的记录")


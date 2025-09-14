import struct
import os
import re
from tqdm import tqdm
import time
import pandas as pd
from lc1_to_duckdb_minline import LC1ToDuckDBImporter

if __name__ == "__main__":
    lc1_directory = "/mnt/c/new_tdx/vipdoc/sh/fzline/"
    importer = LC1ToDuckDBImporter(lc1_directory, "stock_fzline_data.duckdb", '.lc5')
    
    if importer.connect_db():
        importer.import_to_db(batch_size=50000, commit_interval=20)
        print(f"数据库中总记录数: {importer.get_record_count()}")
        importer.sample_query()
        importer.close_db()

    lc1_directory = "/mnt/c/new_tdx/vipdoc/sz/fzline/"
    importer = LC1ToDuckDBImporter(lc1_directory, "stock_fzline_data.duckdb", '.lc5')
    
    if importer.connect_db():
        importer.import_to_db(batch_size=50000, commit_interval=20)
        print(f"数据库中总记录数: {importer.get_record_count()}")
        importer.sample_query()
        importer.close_db()
    
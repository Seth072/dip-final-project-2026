"""One-command reproduction from the project root; input photos are committed."""
from pathlib import Path
import subprocess
import sys

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    for command in [['record_environment.py'],['q1_conv_freq/main.py'],
                    ['q2_edge/main.py'],['q3_stitching/main.py']]:
        subprocess.run([sys.executable,*command],cwd=root,check=True)
    print('全部实验完成。结果位于 results/，可执行 python build_report.py 更新 Markdown 报告。')

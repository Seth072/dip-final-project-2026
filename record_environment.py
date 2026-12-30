from pathlib import Path
import ctypes
import importlib.metadata
import os
import platform
import sys
from common import write_json

class MEMORYSTATUSEX(ctypes.Structure):
    _fields_=[('dwLength',ctypes.c_ulong),('dwMemoryLoad',ctypes.c_ulong),
               ('ullTotalPhys',ctypes.c_ulonglong),('ullAvailPhys',ctypes.c_ulonglong),
               ('ullTotalPageFile',ctypes.c_ulonglong),('ullAvailPageFile',ctypes.c_ulonglong),
               ('ullTotalVirtual',ctypes.c_ulonglong),('ullAvailVirtual',ctypes.c_ulonglong),
               ('ullAvailExtendedVirtual',ctypes.c_ulonglong)]

if __name__=='__main__':
    if sys.platform=='win32':
        import winreg
        mem=MEMORYSTATUSEX();mem.dwLength=ctypes.sizeof(mem)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
        ram=mem.ullTotalPhys/1024**3
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    else:
        cpu=platform.processor() or platform.machine()
        try:
            ram=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/1024**3
        except (ValueError,AttributeError):
            ram=0.
    env={'os':platform.platform(),'python':platform.python_version(),'cpu':cpu,
         'logical_processors':os.cpu_count(),'ram_gib':round(ram,2),
         'packages':{m:importlib.metadata.version(m) for m in ('numpy','opencv-python','matplotlib')},
         'opencv_threads_q3':1,'timing_note':'非独占系统，墙钟耗时；Q1 预热后交替顺序重复 5 次，Q3 特征提取预热后重复 3 次。'}
    write_json(Path(__file__).parent/'results/environment.json',env)
    print(env)

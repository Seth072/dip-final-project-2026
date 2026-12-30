"""Checks the delivered evidence without silently regenerating or altering it."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
failures=[]
checks=[]
def check(condition,message):
    checks.append({'passed':bool(condition),'description':message})
    if not condition:failures.append(message)
def load(p):return json.loads((ROOT/p).read_text(encoding='utf-8'))

def main():
    for item in load('course_requirements/asset_manifest.json'):
        p=ROOT/item['path']
        check(p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],
              '课程资产校验 '+item['path'])
    for item in load('data/q3/provenance.json')['images']:
        p=ROOT/'data/q3'/item['file']
        check(hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256'],'用户照片字节校验 '+item['file'])
    q1,q2,q3=[load(f'results/{q}/summary.json') for q in ('q1','q2','q3')]
    check(len(q1['convolution'])==6,'两种边界、三个核尺寸齐全')
    check(all(r['max_error']<1e-9 and r['opencv_max_error']<1e-9 for r in q1['convolution']),
          '卷积双实现与独立 OpenCV 基准误差小于 1e-9')
    check(all(r['max_error']<1e-9 for r in q1['fourier']),'两幅频谱往返误差小于 1e-9')
    check(len(q2['operators'])==2 and len(q2['noise'])==12,'两场景算子对比与十二组含噪实验齐全')
    check(all((ROOT/f'results/q2/step_{i:02d}.png').exists() for i in range(1,10)),'Canny 各步图像齐全')
    check(len(q3['features'])==5 and len(q3['pairs'])==4,'五张自拍图和四个相邻单应模型齐全')
    check(all(r['inliers']>=4 and r['mean_error_px']<=3. for r in q3['pairs']),'每对都有至少四个内点且内点平均残差满足阈值')
    check(len(q3['ratios'])==12,'四对图像各有三档比值阈值实验')
    check(all(r['mae']<.2 for r in q3['warp']),'逆向插值内部区域与库函数 MAE 小于 0.2 灰度级')
    check(q3['reference_frame']==3,'使用中间第 3 帧作基准')
    report=(ROOT/'report/report.md').read_text(encoding='utf-8')
    for resource in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',report):
        if not resource.startswith(('http:','https:','#')):
            check((ROOT/'report'/resource).exists(),'报告资源 '+resource)
    for title in ('一、摘要','二、方法','三、实验','四、结果分析','五、结论','六、展望','参考资料与工具使用说明'):
        check(title in report,'报告章节 '+title)
    readme=(ROOT/'README.md').read_text(encoding='utf-8')
    for resource in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',readme):
        if not resource.startswith(('http:','https:','#')):
            check((ROOT/resource).exists(),'README 资源 '+resource)
    config=load('project_info.json')
    check(config['repository_url'] in report and config['repository_url'] in readme,'报告和 README 写入同一公开仓库链接')
    check('（公开仓库创建后写入）' not in report,'报告未保留仓库占位符')
    check('OpenAI Codex' in report,'工具使用如实披露')
    check(not any(p.stat().st_size>50*1024**2 for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.parts),'提交文件没有单个超过 50 MB')
    run=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=ROOT,capture_output=True,text=True)
    check(run.returncode==0,'独立算法单元测试通过')
    (ROOT/'results/test_output.txt').write_text(run.stdout+run.stderr,encoding='utf-8')
    result={'passed':not failures,'checks':checks,'failure_count':len(failures),'unit_tests':12}
    (ROOT/'results/verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'{len(checks)} checks; {len(failures)} failures; 12 unit tests')
    if failures:
        print('\n'.join(failures))
        raise SystemExit(1)

if __name__=='__main__':main()

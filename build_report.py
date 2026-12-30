"""读取实验记录，更新报告和运行说明。"""
from pathlib import Path
import json
import re

ROOT=Path(__file__).resolve().parent
REPORT=ROOT/'report'
REPORT.mkdir(exist_ok=True)
def load(name):return json.loads((ROOT/name).read_text(encoding='utf-8'))
q1,q2,q3=[load(f'results/{q}/summary.json') for q in ('q1','q2','q3')]
env=load('results/environment.json')
config=load('project_info.json') if (ROOT/'project_info.json').exists() else {}
repo=config.get('repository_url','（公开仓库创建后写入）')
name=config.get('name','________________')
student=config.get('student_id','________________')
parts=[]
def text(s):parts.append(s.strip()+'\n')
def heading(s,level=2):text('#'*level+' '+s)
def table(headers,rows):
    text('| '+' | '.join(map(str,headers))+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+
         '\n'.join('| '+' | '.join(str(x).replace('|','／').replace('\n',' ') for x in row)+' |' for row in rows))
def fig(caption,path):
    text(f'![{caption}](../results/{path})\n\n{caption}')
def formula(s):text('$$\n'+s+'\n$$')
def pct(x):return f'{100*x:.2f}%'
def fmt(x,n=4):return f'{x:.{n}f}'
def scientific(x):return f'{x:.3e}'

heading('数字图像处理期末大作业实验报告',1)
text('空域卷积、频域幅相分析、边缘检测与电梯厅多图像拼接')
text(f'姓名：{name}　　学号：{student}\n\nGit 公开仓库：{repo}\n\n实验日期：2026 年 12 月 31 日')
heading('一、摘要')
r31=next(r for r in q1['convolution'] if r['border']=='replicate' and r['k']==31)
errors=[r['mean_error_px'] for r in q3['pairs']]
text(f'''这次实验围绕课程的三个问题展开，分别比较卷积的数值结果与运行效率、观察幅度和相位对图像重建的影响，并完成边缘检测与多图像拼接。程序用 Python 和 NumPy 写出二维卷积、可分离卷积、Canny 五步流程、归一化直接线性变换与随机抽样一致估计，并用 OpenCV 作数值参照。卷积测试采用两种边界处理，最大误差均小于 10⁻¹²，31×31 核在边缘复制条件下的实测加速比为 {r31['speedup']:.2f}。建筑图和遥感图上的 Canny 交并比分别为 {q2['operators'][0]['iou']:.3f}、{q2['operators'][1]['iou']:.3f}。第三题使用五张电梯厅自拍图，以第 3 帧为基准完成拼接，相邻图像内点平均重投影误差为 {min(errors):.3f}～{max(errors):.3f} 像素。拼接图中，墙面标牌附近的配准较好，电梯门上的标识仍有错位，主要问题出现在多平面结构与反光区域。''')
text('关键词：可分离卷积；幅度谱与相位谱；Canny；单应矩阵；全景拼接')

heading('二、方法')
heading('2.1 卷积定义与边界处理',3)
text('二维卷积的计算式如下。f(x,y) 表示输入图像在横坐标 x、纵坐标 y 处的灰度，g(x,y) 是输出，h(i,j) 是卷积核，i、j 是核内相对中心的横纵偏移，r=(K−1)/2 是半径，K 是奇数核边长。H、W 分别表示图像高度和宽度。')
formula(r'g(x,y)=\sum_{j=-r}^{r}\sum_{i=-r}^{r} h(i,j)f(x-i,y-j)')
text('这里按数学卷积翻转卷积核，再在像素邻域累加。高斯核中心对称，翻转前后相同，因此另外用非对称核和单像素脉冲测试卷积方向。Sobel 差分核同样需要注意符号：本实现的一维差分向量取 [1,0,−1]，这样经过真正的卷积后，向右、向下变亮对应正梯度。')
text('二维直接卷积在代码中显式遍历 K² 个系数，每次对一张像素切片做乘加；可分离卷积先沿行计算，再沿列计算。NumPy 只把互不依赖的像素运算向量化，没有调用 filter2D、GaussianBlur 或 sepFilter2D 代替核心计算。后面的计时对应这一向量化实现。')
text('一维高斯向量的构造式如下。t 是距核中心的整数偏移，σ 是标准差，gσ(t) 是归一化后的一维权重。把两个一维向量做外积，就得到二维高斯核。归一化在有限窗口内完成，系数之和为 1。')
formula(r'g_\sigma(t)=\frac{\exp[-t^2/(2\sigma^2)]}{\sum_{s=-r}^{r}\exp[-s^2/(2\sigma^2)]},\qquad h(i,j)=g_\sigma(i)g_\sigma(j)')
text('若核能分解成纵向向量 v 与横向向量 u 的外积，直接卷积约需 HWK² 次乘加，两次一维卷积约需 2HWK 次，理论运算量比为 K/2。高斯核满足精确可分离条件，一般二维核采用低秩分解时则会引入近似误差。')
text('边界提供补零、边缘复制和镜像三种方式，正式对比使用前两种。补零相当于认为图外灰度为零，靠近画面边缘时会把黑色混进平均值；复制则把最外一行或一列延伸出去。高斯核和为 1 能保持常量图在复制边界下不变，但不保证任意图像在补零边界下整幅均值严格不变。')

heading('2.2 傅里叶变换与幅相重建',3)
text('离散傅里叶变换（DFT）把图像写成不同频率复指数基函数的叠加。F(u,v) 是频域复系数，u、v 分别是横、纵频率索引，虚数单位记作 𝑗，满足 𝑗²=−1。')
formula(r'F(u,v)=\sum_{y=0}^{H-1}\sum_{x=0}^{W-1}f(x,y)\exp\{-\mathrm{j}2\pi(ux/W+vy/H)\}')
text('程序采用 fft2 后接 fftshift，把直流分量移到频谱中心；逆变换先 ifftshift 再 ifft2。对本题偶数尺寸图像，还核对了变换前乘 (−1)^(x+y) 的结果，两种中心化方式的差值为零。逆中心化使用 ifftshift，奇数尺寸的往返测试也通过了校验。')
text('用 A(u,v)=|F(u,v)| 表示幅度，φ(u,v)=arg F(u,v) 表示相位，便有 F=A exp(𝑗φ)。完整重建保留两者；仅幅度实验把 φ 设为 0；仅相位实验把 A 设为 1；交换实验则把一幅图的 A 和另一幅图的 φ 组合。逆变换先检查虚部残差，再保留实部。仅相位及幅相交换的显示用各图自己的最小最大值线性拉伸，浮点原值另外保存。')
text('幅度谱用 log(1+A) 显示，相位用 [−π,π] 的固定色标。低频尤其是直流分量通常比高频大得多，如果直接按幅度最大值显示，很多有意义的高频系数都会挤在接近黑色的位置。对数压缩仅用于显示，重建仍使用原始频谱。')

heading('2.3 Canny 边缘检测流程',3)
text('Canny 的流程是：自实现高斯平滑 → Sobel 梯度 → 非极大值抑制 → 双阈值分类 → 八邻域滞后连接。前两步复用第一题的可分离卷积，所有中间数组保持双精度浮点数，只有保存图片或调用参照接口时才转换类型。')
text('Gx、Gy 分别表示水平和竖直梯度，M 是梯度幅值，θ 是相对横轴的方向角。图像坐标约定为横向向右、纵向向下，斜向邻点的选取也按这个约定处理。')
formula(r'M=\sqrt{G_x^2+G_y^2},\qquad \theta=\operatorname{atan2}(G_y,G_x)')
text('非极大值抑制（NMS）把方向折到 [0°,180°)，按 22.5°、67.5°、112.5°、157.5° 划成四组，与左右、右下左上、上下、左下右上邻点比较。前向用严格大于，后向用大于等于，避免一段平顶响应被整片保留下来。最外一圈直接清零，后面分析官方差异时也保留这条边界约定。')
text('插值版 NMS 还沿真实方向 (cosθ,sinθ) 走一个像素，在前后位置做双线性插值再比较。插值作用于梯度幅值场，边缘仍输出在整数像素网格上。连续方向比较减少了方向量化，也会改变保留的像素位置。')
text('设 Tlow、Thigh 为低、高阈值，要求 0<Tlow<Thigh。NMS 响应达到高阈值的是强边缘，达到低阈值但未达高阈值的是弱边缘，其余是非边缘。广度优先搜索（BFS）先把全部强边缘加入队列，每取出一点就检查八邻域，把未访问的弱边缘加入结果和队列。这样能走过任意长度的弱边链，而不是只连接与强点直接相邻的一层。')
text('第二类参照算子采用高斯拉普拉斯（LoG）：先平滑，再和四邻域离散拉普拉斯核卷积。过零点逻辑由程序显式判断四组相邻方向是否异号，同时要求两点响应差至少为 3，避免平坦区的极小波动都被画成边缘；一个过零对只保留绝对响应较小的一侧，减少双边。Sobel 则直接对同一平滑后的梯度幅值作单阈值判断。')
text('官方 Canny 的主要比较使用梯度输入接口：把自实现 Gx、Gy 四舍五入成 int16，交给 OpenCV，并设 L2gradient=True。这样平滑和梯度一致，差别主要来自 NMS、整数化、边界和连接规则。另做一组更接近日常调用的图像输入接口对照：把同一平滑结果取整后交给官方 Canny。两组结果分别列出，用于观察后半段流程差异和图像取整的影响。')

heading('2.4 特征匹配与归一化单应估计',3)
text('第三题先提取尺度不变特征变换（SIFT）的关键点、尺度、主方向和描述子，再用欧氏距离做暴力最近邻匹配。粗匹配对每个源描述子只取最近的一个；精匹配取前两个邻居，比较最近距离 d₁ 与次近距离 d₂，仅保留 d₁/d₂<r 的点对，其中 r 是比值阈值。若两个候选同样相似，单纯的最近邻距离再小也不太可靠。')
text('单应矩阵把同一平面在两张图上的坐标联系起来。p=(x,y,1)ᵀ 是源图齐次坐标，p′ 是目标图坐标，H 是 3×3 单应矩阵，λ 是用于齐次归一化的非零尺度。')
formula(r'\lambda\mathbf p^{\prime}=\mathbf H\mathbf p,\qquad x^{\prime}=\frac{h_{11}x+h_{12}y+h_{13}}{h_{31}x+h_{32}y+h_{33}},\quad y^{\prime}=\frac{h_{21}x+h_{22}y+h_{23}}{h_{31}x+h_{32}y+h_{33}}')
text('直接线性变换（DLT）对每一对对应点建立两条线性约束，叠成 Ah=0。这里 h 是把 H 的九个元素依次排成的向量，A 是由对应点坐标组成的系数矩阵。求解前，把源点和目标点分别移到各自质心，再缩放到距原点平均距离为 √2，用奇异值分解（SVD）取最小奇异值对应的右奇异向量。最后执行 H=T目标⁻¹ H归一化 T源，恢复原坐标；T源、T目标分别是两组坐标的归一化变换。')
text('随机抽样一致（RANSAC）每次抽四对点求候选模型，跳过重复、近共线等退化样本，再看全部匹配中有多少点的前向重投影距离不超过 3 像素。先比较内点数，再以内点残差中位数打破平局；找到好的共识集后用内点重新估计，保留更优候选。抽样次数根据当前内点比例自适应缩短，上限 5000 次，置信度 0.995，随机种子固定。OpenCV findHomography 仅用作独立参考。')
text('四点样本全部为内点的概率近似为 w⁴。若希望至少一次抽中纯内点样本的概率为 p，理论迭代数为下式；w 是当前估计的内点率，p 为目标置信度，N 为迭代次数。迭代数估计以独立抽样及当前内点率为前提。')
formula(r'N\geq\frac{\log(1-p)}{\log(1-w^4)}')

heading('2.5 统一画布、逆向采样与融合',3)
text('把相邻矩阵 Hᵢ,ᵢ₊₁ 统一定义为第 i 帧映射到第 i+1 帧，选第 3 帧作基准。第 1 帧到基准的矩阵为 H₂,₃H₁,₂，第 2 帧为 H₂,₃；第 4 帧为 H₃,₄⁻¹，第 5 帧为 H₃,₄⁻¹H₄,₅⁻¹。以上采用列向量约定，矩阵从右向左依次作用。')
text('把所有图的四角投影到基准，取向下取整的最小坐标 xmin、ymin，以及向上取整的最大坐标 xmax、ymax。画布宽高分别为 xmax−xmin+1、ymax−ymin+1，平移矩阵 T 的平移分量为 −xmin、−ymin。最后用 THᵢ 投影，不对负坐标直接裁掉。程序还检查投影地平线是否穿过源图，并限制画布最大像素数，以免一个错误模型生成异常大的图。')
text('自实现透视变换逐块遍历目标画布，通过 (THᵢ)⁻¹ 找到源图浮点位置。对源位置四周的像素按横纵小数部分加权，得到双线性插值。有效范围另存掩膜，不把“灰度为零”当成无效：电梯图里黑色区域本来就是合法内容。对照 OpenCV 时只比较两种掩膜共同有效、再向内腐蚀一圈的区域，避免把边界插值约定不同混成主体数值误差。')
text('必做结果按顺序直接覆盖，同时另输出羽化融合结果。羽化权重取有效区域到边界的距离，重叠像素按权重归一化平均。融合后亮度接缝会减轻，几何错位的表现见结果分析。')

heading('三、实验')
heading('3.1 环境、计时与复现约定',3)
table(['项目','实测环境'],[['操作系统',env['os']],['处理器',env['cpu']],
    ['逻辑处理器 / 系统可用物理内存',f"{env['logical_processors']} / {env['ram_gib']} GiB"],
    ['解释器',f"Python {env['python']}"],['NumPy / OpenCV / Matplotlib',
    ' / '.join(env['packages'][m] for m in ('numpy','opencv-python','matplotlib'))],
    ['计算精度','核心卷积、频谱与几何运算为 float64'],['计时方法','perf_counter 墙钟时间，Q1 预热后重复 5 次，Q3 特征提取预热后重复 3 次'],
    ['随机性控制','自实现 RANSAC 固定种子；OpenCV 种子 2026，第三题线程数为 1']])
text('实验未独占处理器，绝对耗时会受到后台负载、缓存状态和库内部实现的影响。第一题交替调整两种方法的执行顺序，并记录均值和标准差；两种卷积的计时都包含填充和输出分配，不包含读图、画图和保存文件。第三题记录当前参数下 SIFT 与 ORB 的特征数量及提取耗时。')
text('从项目根目录执行 python run_all.py 可重新运行三题；python -m unittest discover -s tests -v 执行算法校验。12 个小测试专门检查非对称卷积的方向、三种边界可分离等价性、正斜坡梯度符号、奇偶尺寸频谱往返、长弱边链与孤岛、过零对比阈值、大坐标归一化、含 30% 外点的稳健估计、矩阵链方向以及黑色像素有效性。报告表格读取同一份结果 JSON，修改实验后执行 python build_report.py 可同步更新。')

heading('3.2 测试图和自拍图',3)
table(['数据','尺寸与通道','用途与来源'],[
    ['lena_512.png','512×512，8 位灰度','课程统一数据，卷积与 Sobel'],
    ['lena_256.png / cameraman_256.png','均为 256×256，8 位灰度','课程统一数据，幅相交换'],
    ['building.png','868×600，8 位灰度','课程灰度版 OpenCV 建筑样例'],
    ['pan_town.png','512×512，8 位灰度','课程提供的 LandCover.ai 村镇裁片'],
    ['building_noise_s15 / s30','868×600，8 位灰度','课程固定含噪图，未自行重新采样'],
    ['自拍 01.jpg～05.jpg','原始 1706×1280，处理 1100×825，彩色','五张电梯厅自拍图，按视角从左向右排序']])
text('课程测试图的原始来源和许可保留在 data/SOURCES.md，另保存下载清单和 SHA-256 校验值。自拍照片只改成 01～05 的顺序名称，原始字节保留，处理尺寸在程序读入后等比缩放。文件没有 EXIF，因此不填写拍摄设备、拍摄时间或曝光参数，也不推断是否锁定了对焦。')
fig('图 1　五张自拍图的处理后输入，依次从左侧电梯门转向墙面与右侧门框。','q3/inputs.jpg')
table(['帧','输入尺寸','处理尺寸','SIFT 点数','4×4 网格占用数'],[[r['frame'],f"{r['original_w']}×{r['original_h']}",f"{r['processed_w']}×{r['processed_h']}",r['sift_count'],r['occupied_cells_4x4']] for r in q3['features']])
text('这组图的相邻重叠明显偏大，墙面标牌和呼梯面板在多帧里重复出现。按估计单应矩阵，把前一帧有效区域投到后一帧，覆盖目标画面的比例约为 '+ '、'.join(pct(r['target_coverage']) for r in q3['pairs'])+'。上述覆盖率由单应模型估计。本组照片的重叠高于课程建议的 30%～50%，采集时对重叠控制不足；实验沿用这些照片，分析低纹理墙面和多平面结构带来的问题。')

heading('3.3 参数表与评价指标',3)
table(['实验','固定与变化参数'],[
    ['卷积','K=5、15、31；σ=(K−1)/6；补零与边缘复制；每组重复 5 次'],
    ['频域','256×256；fftshift 中心化；完整、仅幅度、仅相位和双向交换'],
    ['Canny 基础','σ=1.5，核长 2ceil(3σ)+1=11；建筑阈值 40/100，村镇 30/75'],
    ['Sobel / LoG','同样先平滑；Sobel 阈值分别 100、75；LoG 过零响应差阈值 3'],
    ['平滑尺度实验','噪声 15、30；固定阈值 40/100；σ=0.8、1.5、3.0'],
    ['双阈值实验','固定 σ=1.5；阈值 20/50、40/100、60/150'],
    ['特征提取','SIFT、ORB 均设 nfeatures=5000，长边 1100；预热后重复提取 3 次'],
    ['匹配与几何','L2 最近邻；比值 0.6、0.75、0.9；主结果用 0.75'],
    ['RANSAC','前向重投影阈值 3 px，置信度 0.995，上限 5000 次'],
    ['画布与融合','第 3 帧基准；直接覆盖、逆向双线性、距离权重羽化分别输出']])
text('数值误差都在浮点输出上计算。设 Aₙ、Bₙ 为第 n 个像素的两种结果，Npix 为像素总数，最大绝对误差 Emax 与均方根误差 RMSE 定义如下。速度比 S 中的 t二维、t分离是相同设置下的平均耗时。')
formula(r'E_{\max}=\max_n|A_n-B_n|,\qquad \operatorname{RMSE}=\sqrt{\frac{1}{N_{\mathrm{pix}}}\sum_n(A_n-B_n)^2},\qquad S=t_d/t_s')
text('式中的 td、ts 分别对应前述二维直接卷积与可分离卷积耗时。')
text('对二值边缘，E 是待比较边缘集合，R 是参考集合，|·| 表示像素个数。边缘占比为 |E|/Npix，交并比（IoU）为交集除以并集，精确率为交集除以 |E|，召回率为交集除以 |R|。本实验没有人工标注的真值边缘，故这些精确率和召回率只是相对于参考结果的一致性指标，不能当成真实识别准确率。')
formula(r'\operatorname{IoU}=\frac{|E\cap R|}{|E\cup R|},\qquad P=\frac{|E\cap R|}{|E|},\qquad R_c=\frac{|E\cap R|}{|R|}')
text('Rc 表示召回率，避免与参考集合 R 混淆。噪声实验的主要参考是“同参数无噪图输出”，以便看当前配置受噪声影响多少；同时保存相对固定 σ=1.5、阈值 40/100 无噪结果的 IoU，用于识别平滑尺度变大后整套边缘本身发生的变化。')
text('几何误差采用前向重投影距离 eᵢ=‖π(Hpᵢ)−qᵢ‖₂，其中 pᵢ 是源点齐次坐标，qᵢ 是目标点的二维坐标，π 表示除以第三坐标得到二维位置。内点率为满足 eᵢ≤3 的点数除以输入匹配总数，内点平均误差只对这部分点求均值。无粗差剔除与 RANSAC 的对照统一在同一组 RANSAC 共识点上计算误差。像素插值对照的平均绝对误差（MAE）按 RGB 三通道和共同有效像素取平均；它描述插值差异，不描述配准精度。')

heading('四、结果分析')
heading('4.1 卷积误差与运行效率',3)
table(['边界','K','σ','最大误差','RMSE','直接 / ms','分离 / ms','加速比'],[
    ['补零' if r['border']=='zero' else '复制',r['k'],fmt(r['sigma'],3),scientific(r['max_error']),scientific(r['rmse']),fmt(r['direct_ms'],3),fmt(r['separable_ms'],3),fmt(r['speedup'],2)] for r in q1['convolution']])
text('两种边界、三个核尺寸的最大误差都不到 10⁻¹²，远低于一个 8 位灰度级。比较使用未经截断的 float64 输出。误差主要来自乘加次序不同引起的浮点舍入；核越大，参与累加的项越多，最大误差也略有增长。与 OpenCV 独立参考的差值同样在 10⁻¹² 量级。')
fig('图 2　卷积耗时与加速比。误差棒表示五次测量的标准差，计时包含填充和输出分配。','q1/timing.png')
text(f'以复制边界为例，K=31 的二维卷积平均为 {r31["direct_ms"]:.3f} ms，可分离卷积为 {r31["separable_ms"]:.3f} ms，加速 {r31["speedup"]:.2f} 倍。理论 K/2 为 15.5，实测值较高，主要因为 K/2 只统计乘加次数，实际耗时还包括逐核系数循环、临时数组读写、内存布局、缓存和分配。小核时固定开销占比更高，大核时二维方法要反复访问很多切片，二者的每次乘加成本不完全一样。')
fig('图 3　31×31 高斯核在左上边界的局部比较。三个子图使用相同灰度范围。','q1/boundary_comparison.png')
text('补零的上缘和左缘确实更暗，尤其两条边交汇处最明显。原因是邻域里同时混入两个方向的零值，而不是高斯核没有归一化。复制边界没有这圈黑带，边缘纹理则被延伸到图外。对需要保持画面边缘亮度的平滑任务，复制或镜像通常更合适；若图外本来就是零背景，补零反而是有意义的假设。')
fig('图 4　Sobel 水平、竖直梯度及幅值。前两图零值为中灰，正负值共用对称显示尺度。','q1/sobel_gradients.png')
text('水平梯度在左右方向灰度变化大的轮廓处明显，竖直梯度则更强调上下变化；两者合成的幅值对方向不作正负区分。若直接把含负值梯度截断到 0～255，会丢掉一半符号信息。本图采用 127.5+127.5G/max|G| 的对称映射，因此亮暗两侧都能看到。')

heading('4.2 幅度与相位对重建结果的影响',3)
fig('图 5　两幅测试图的原图、中心化对数幅度谱和相位谱。相位采用循环色图。','q1/spectra.png')
table(['图像','完整重建最大误差','虚部最大绝对值','两种中心化最大差值'],[[r['image'],scientific(r['max_error']),scientific(r['imaginary_max']),scientific(r['centering_equivalence_error'])] for r in q1['fourier']])
text('完整重建误差约为 10⁻¹³，虚部也只有数值舍入量级。往返误差验证了中心化与逆变换的顺序。')
fig('图 6　完整、仅幅度及仅相位重建。后两列分别线性拉伸显示。','q1/reconstructions.png')
fig('图 7　双向幅相交换。幅度来自图题前半部分，相位来自后半部分。','q1/phase_swap.png')
text('交换后，Cameraman 的相位配上 Lena 的幅度，主要轮廓仍更像拿相机的人；反向组合更容易认出 Lena 的人物结构。仅幅度图虽然有明暗起伏，却没有稳定的原始物体位置；仅相位图对比度有所变化，许多轮廓仍能辨认。相位决定不同频率的波在什么位置叠加成边缘，丢掉它就把原来的空间对齐关系打乱了。')
text('幅度给出各频率成分的强弱，影响纹理尺度、对比度和能量分布。两组交换图中，相位来源图的轮廓更容易辨认。仅相位的 Lena 原始数值范围约为 '+f"[{q1['fourier'][0]['phase_only_min']:.5f},{q1['fourier'][0]['phase_only_max']:.5f}]"+'，直接转为 8 位整型后显示接近黑色，因此这里用线性拉伸展开数值范围。图像能量的比较使用原始数组或频谱。')

heading('4.3 边缘检测结果与算子对比',3)
fig('图 8　建筑图 Canny 中间结果：平滑、幅值、方向、NMS、强弱分类和最终连接均单独保留。','q2/canny_steps.png')
text('图 8 中，梯度幅值把窗框、墙线等结构都加亮了，但一条边往往有数个像素宽。NMS 才把宽响应压成细线；双阈值先把局部可信程度区分开，BFS 再补上与强结构相连的弱段。橙色弱边缘并不会全部留下，最后只有能沿八邻域追溯到强边缘的部分被接受。')
table(['图像','自实现占比','官方占比','共享梯度 IoU','精确率','召回率','图像接口 IoU'],[
    [r['image'],pct(r['edge_fraction']),pct(r['reference_fraction']),fmt(r['iou']),fmt(r['precision']),fmt(r['recall']),fmt(r['image_api_iou'])] for r in q2['operators']])
text('建筑图的共享梯度 IoU 为 0.9733，村镇为 0.9346，说明大部分像素位置一致。图像接口的 IoU 则降到 0.9237 和 0.8022，特别是较弱的村镇纹理受取整影响更明显：先把平滑图取整再计算梯度，与先计算浮点梯度再取整，并不是同一个操作。两组 IoU 的差距反映了输入取整顺序的影响。')
text('剩余差别还可能来自 OpenCV 的定点方向判别、平顶比较规则、幅值平方与阈值比较的实现细节，以及本实现清零外边框。这里两侧都采用欧氏幅值，已经排除了 L1/L2 范数混用这一常见原因。共享梯度实验主要隔离 NMS 与连接阶段的实现差异。')
fig('图 9　建筑局部的四类检测方法及插值 NMS 对照，统一截取窗框与斜边区域。','q2/building_crops.png')
fig('图 10　村镇局部对比，屋顶、道路与植被细碎纹理对阈值更敏感。','q2/pan_town_crops.png')
text('从边缘宽度看，Sobel 单阈值容易保留整条梯度带，Canny 经过 NMS 后更细。连续性方面，滞后连接能沿强窗框延续到稍弱的部分，纯高阈值则容易断开。LoG 通过过零定位边界，但二阶响应对局部灰度起伏较敏感，植被区能看到更多碎线；提高过零差值阈值会干净一些，也会漏掉浅淡屋顶。')
table(['图像','NMS 方式','边缘占比','相对官方 IoU'],[[r['image'],r['method'],pct(r['edge_fraction']),fmt(r['iou'])] for r in q2['nms']])
text('插值版的边缘占比更低，与四方向官方参考的 IoU 也更低。沿真实方向比较会抑制部分量化法保留的点，也可能使边缘移动一个像素。这里的 IoU 下降与像素集合变化有关；插值版的定位效果还需要带准确边界的斜边测试来评价。')

heading('4.4 噪声、平滑尺度与阈值的影响',3)
table(['设定噪声 σn','实测均值误差','实测标准差','RMSE','PSNR / dB'],[[r['sigma_set'],fmt(r['mean_error']),fmt(r['actual_std']),fmt(r['rmse']),fmt(r['psnr_db'],2)] for r in q2['noise_statistics']])
text('峰值信噪比（PSNR）按 20log₁₀(255/RMSE) 计算，255 是 8 位灰度峰值。固定含噪图的实测标准差略低于设定值，均值也不是严格为零，原因是加噪后做了取整和 [0,255] 截断；例如高亮像素的正向噪声更容易被截掉。实测值与课程来源文件给出的核验数据吻合。')
fig('图 11　固定阈值 40/100 的平滑尺度实验。两行分别为噪声标准差 15 和 30。','q2/noise_sigma.png')
table(['噪声 σn','平滑 σ','边缘占比','同参数无噪 IoU','固定基准 IoU'],[[r['noise'],r['sigma'],pct(r['edge_fraction']),fmt(r['iou']),fmt(r['iou_fixed_baseline'])] for r in q2['noise'] if r['experiment']=='sigma'])
text('强噪声下，σ=0.8 时边缘占比达到 27.39%，很多细小随机起伏也越过了阈值；σ 增到 1.5 后占比降到 6.70%，到 3.0 时为 3.36%。平滑确实抑制了噪声，和同参数无噪图的 IoU 也从 0.1834 升至 0.6627。与此同时，两幅图都经过了更强的平滑，细节保留情况还可结合固定基准观察。')
text('采用固定的 σ=1.5 无噪结果作基准时，σ=3 的 IoU 约为 0.20，两组噪声下的结果接近。这说明尺度变化本身已经挪动或抹掉了不少原有边缘。细窗框的两侧被平均后会靠近、合并甚至消失，边缘位置也可能偏移。增大 σ 提高了抗噪稳定性，也损失了部分定位精度和细结构。')
fig('图 12　固定 σ=1.5 的三组双阈值结果。低高阈值比例均为 0.4。','q2/noise_threshold.png')
table(['噪声 σn','阈值低/高','边缘占比','同参数无噪 IoU','固定基准 IoU'],[[r['noise'],f"{r['low']}/{r['high']}",pct(r['edge_fraction']),fmt(r['iou']),fmt(r['iou_fixed_baseline'])] for r in q2['noise'] if r['experiment']=='threshold'])
fig('图 13　平滑尺度、阈值与一致性的关系；主曲线均以同参数的无噪输出作参考。','q2/noise_curves.png')
text('提高阈值会过滤弱响应，强噪声下 20/50、40/100、60/150 的边缘占比分别为 15.29%、6.70%、5.01%，同参数 IoU 逐渐上升。较高阈值适合保留主要建筑线，浅色细线则更容易遗漏。正文和 CSV 同时保留固定基准 IoU，以观察这一变化。')
text('双阈值把幅值大小与连通关系结合起来。只有一个高阈值，真实边缘的弱段会断；只有一个低阈值，背景噪声容易成片进入。现在用高阈值提供可靠种子，用低阈值允许弱段延伸，再要求八邻域连通，许多孤立噪声会被去掉。与真实边缘相连的噪声仍可能被保留。')

heading('4.5 特征分布与比值阈值',3)
fig('图 14　五帧 SIFT 特征可视化。圆圈表示尺度，短线表示主方向。','q3/keypoints.jpg')
table(['帧','SIFT 数','SIFT / ms','ORB 数','ORB / ms'],[[r['frame'],r['sift_count'],fmt(r['sift_ms'],2),r['orb_count'],fmt(r['orb_ms'],2)] for r in q3['features']])
text('SIFT 点集中在文字标牌、警示贴、呼梯按钮和墙面划痕附近，白墙和光滑电梯门区域则少得多。后几帧虽然还剩几百个点，但它们并没有覆盖整幅画面；4×4 网格占用数最低只有 8 个。约束集中在标牌附近，可能使远处门框和画面四角的投影不稳定。ORB 在当前参数下提取的点更多；本实验对 ORB 的比较限于特征数量与提取耗时，拼接主结果使用 SIFT。')
table(['图像对','r=0.60 保留/内点率','r=0.75 保留/内点率','r=0.90 保留/内点率'],[
    [pair,*[f"{r['retained']} / {pct(r['inlier_rate'])}" for r in q3['ratios'] if r['pair']==pair]] for pair in [p['pair'] for p in q3['pairs']]])
text('比值阈值放宽后，保留匹配数都增加，但内点率没有跟着上升。以 4–5 为例，r=0.6 只有 100 对，内点率 88%；r=0.9 保留 353 对，内点率却降到约 43%。文字、重复图案和相似按钮容易产生描述子接近的错误对应。r=0.6 过严又可能丢掉模糊、视角变化较大的真实匹配，因此主结果采用折中阈值 0.75。')
for i in range(4):
    fig(f'图 {15+i}　相邻帧 {i+1}–{i+2} 的粗匹配与精匹配。绿色为主模型内点，红色为超过 3 像素的外点；连线为均匀抽样展示。',f'q3/matches_{i+1}_{i+2}.jpg')
text('粗匹配图里的部分红线跨过了不同文字行、门上贴纸和墙面标牌，明显没有对应到同一物理位置。红绿分类是相对当前单应模型的判断，不是逐点人工真值；在多平面场景里，某些红线也可能是另一平面上的真实对应，只是不能被当前模型同时解释。')

heading('4.6 单应估计误差与抗粗差效果',3)
table(['图像对','粗匹配','精匹配','自实现内点','内点率','自实现误差 / px','官方内点','官方误差 / px'],[
    [r['pair'],r['coarse_count'],r['fine_count'],r['inliers'],pct(r['inlier_rate']),fmt(r['mean_error_px']),r['opencv_inliers'],fmt(r['opencv_mean_error_px'])] for r in q3['pairs']])
text('两种 RANSAC 使用同样的 3 像素前向阈值统计内点，但最小样本、采样顺序和最后的优化步骤不同，所以不要求模型元素或共识点集合逐项相等。1–2 和 3–4 的平均角点投影差分别约为 12.94、11.04 像素，明显大于它们各自的内点残差。差异主要体现在拟合区域之外，表明这些区域对模型参数较敏感。')
text('表中 H 均为“前一帧 → 后一帧”，按 h₃₃=1 归一化。每个矩阵以三行列出，主系数保留六位小数，微小透视项用科学计数法，防止只保留四位小数时把约 10⁻⁵ 的元素直接舍成零。机器可读全精度值保存在 results/q3/summary.json。')
for r in q3['matrices']:
    heading('相邻矩阵 '+r['pair'],4)
    table(['行','第 1 列','第 2 列','第 3 列'],[[i+1,*[(f'{v:.8e}' if i==2 and j<2 else f'{v:.6f}') for j,v in enumerate(row)]] for i,row in enumerate(r['custom_H'])])
rb=q3['robustness']
fig('图 19　放宽比值阈值至 0.9 后，普通 DLT 与 RANSAC 投影边框的对照。红框普通估计，绿框稳健估计。','q3/ransac_vs_ordinary.jpg')
text(f"抗粗差实验选了 {rb['pair']}，共有 {rb['matches']} 对匹配，RANSAC 判定外点 {rb['outliers']} 对。普通 DLT 不剔除外点，所有点都参与求解；在同一组 RANSAC 共识点上，平均误差达到 {rb['ordinary_mean_on_ransac_consensus_px']:.2f} 像素，而稳健估计为 {rb['ransac_mean_on_ransac_consensus_px']:.3f} 像素。普通估计试图兼顾彼此冲突的约束，结果投影边界严重变形。RANSAC 则先找能被同一个模型解释的大组点，再在这组点中估计，从而降低错误对应对最小二乘估计的影响。")
text('这组实验用的是照片实际产生的宽松匹配，没有人为合成外点。RANSAC 得到的是解释主要匹配的单应模型。本组照片的门和墙处于不同深度，模型估计稳定后仍有局部错位。')

heading('4.7 全景拼接与接缝分析',3)
text(f"第 3 帧作基准时，全局画布为 {q3['canvas_size'][0]}×{q3['canvas_size'][1]}，平移补偿为横向 +{int(q3['translation'][0][2])}、纵向 +{int(q3['translation'][1][2])} 像素。最终保存直接覆盖、OpenCV 模型参照、自实现逆向采样和羽化融合四份结果。")
fig('图 20　自实现单应模型的直接覆盖全景。保留完整画布，显示投影边界与接缝。','q3/panorama.jpg')
fig('图 21　相同模型下的羽化融合全景。墙面亮度接缝减轻，电梯门的贴纸和上方圆形构件出现多重影像。','q3/panorama_feather.jpg')
fig('图 22　接缝附近的局部比较：直接覆盖与羽化结果使用相同坐标裁片。','q3/seam_crops.jpg')
text('直接覆盖图的墙面有亮度阶跃，顶边和底边呈不规则形状，左侧电梯门上的警示贴也没有完全重合。羽化后，硬接缝变柔和了，但贴纸变成几层半透明影子，上方的圆形构件也重复出现。同一物体在不同帧中投影到不同位置，加权平均后形成了重影。')
table(['相邻帧','全局重叠像素数','RGB 重叠区 MAE / 灰度级'],[[r['pair'],r['overlap_pixels'],fmt(r['overlap_mae_rgb'],3)] for r in q3['seams']])
text('重叠区域的平均差约为 7.74～19.29 个灰度级，其中包含曝光、反光、几何错位及插值等因素。电梯门是金属反射面，亮斑会随视角移动；门面、墙面和突出按钮又处于不同深度。如果拍摄时光心发生位移，同一个单应矩阵就难以同时解释它们。即使相机接近纯旋转，反射图案本身也不一定固定在物体表面。')
text('中间帧通常能缩短两侧的变换链和相对观察角度，减少把所有远端图像投到某一端视平面时的放大。为比较本组图像的参考帧选择，分别以第 1、3、5 帧生成全景，结果如下。投影面积比是单帧四角形成的多边形面积除以原图面积，用来观察缩放趋势，不等同于局部形变的完整指标。')
table(['基准帧','画布宽×高','最小面积比','最大面积比'],[[r['reference'],f"{r['width']}×{r['height']}",fmt(r['min_projected_area_ratio']),fmt(r['max_projected_area_ratio'])] for r in q3['references']])
text('以第 1 帧为基准时最大面积比约 1.60；第 3 帧为基准时最大为 1，画布也较紧凑。本组图像采用中间帧后放大程度减小，但最小面积比约为 0.54，部分图像仍有明显压缩。各基准的全景图都保留在 results/q3/reference_*.jpg，便于直接核对。')
table(['帧','共同有效内部像素','双线性 MAE','双线性 RMSE','最大差'],[[r['frame'],r['valid_interior_pixels'],fmt(r['mae'],5),fmt(r['rmse'],5),fmt(r['max_error'],0)] for r in q3['warp']])
text('自实现逆向双线性插值与 OpenCV 的内部区域 MAE 约 0～0.027，最大像素差不超过 3。参考帧只作整数平移，因此误差为零。其余小差别与 OpenCV 的插值查表和小数位量化有关；边界使用的有效支持条件也略有区别，所以表中明确排除了边缘一圈。这一对照验证了逆向采样实现的数值一致性。')

heading('五、结论')
text(f'第一，二维高斯卷积与两次一维卷积在同样边界和同样浮点精度下等价。本组最大差不到 10⁻¹²，31×31 核在复制边界下加速 {r31["speedup"]:.2f} 倍。核越大，可分离的优势越明显；实际耗时还受内存访问和固定开销影响，与理论运算量比 K/2 存在差别。边界处理对画面边缘亮度的影响也较明显。')
text('第二，幅相交换保留下来的主要轮廓更接近相位来源图，幅度影响频率能量和对比度。中心化与逆中心化通过了数值往返校验。')
text('第三，Canny 的细线来自 NMS，弱边延续来自高低阈值加八邻域连接。自实现与共享梯度官方参考具有较高一致性。增大平滑尺度和提高阈值都能压制噪声，其中平滑尺度的增大对细窗框和边缘位置的影响更明显。')
text('第四，比值测试与 RANSAC 显著减轻了误匹配影响，五帧照片已完成中间帧基准的链式投影。内点平均误差低于 0.5 像素，电梯门贴纸仍出现重复与错位。特征分布集中、场景多平面和反光变化比继续微调插值更值得优先处理。羽化适合减轻接缝，无法修复视差。')

heading('六、展望')
text('卷积部分可以增加快速傅里叶变换（FFT）频域卷积，比较大核下的运行效率。实现时要先把图像和核补到至少 H+K−1、W+K−1，再按锚点正确裁切，否则得到的是循环卷积。可分离高斯已经很快，频域法是否划算还应计入正逆变换与补零开销，后续可通过核尺寸扫描确定实际转折点。')
text('边缘部分可以把固定阈值换成分位数或噪声尺度驱动的自适应阈值，同时加入带容差的边缘匹配指标。当前 IoU 对一像素位移很敏感，插值 NMS 即使更贴近真实斜线，也可能被逐像素参考扣分。若要进一步判断定位质量，应制作带准确边界的合成斜边测试，或引入人工标注；同时记录细线召回和伪边数量，共同评价抗噪与细节保留效果。')
text('拼接部分首先应该改进数据采集：选择纹理分布更均匀的近似平面，保持光心尽量固定，减少沿墙移动，并控制重叠而不是让大部分画面反复出现。现有照片可尝试对 SIFT 作网格均匀采样，减少文字标牌对模型的支配；用不相邻帧约束做全局优化，抑制链式误差累积。若必须保留门与墙的视差，则需要局部单应、网格形变或深度相关方法，单一 H 的能力有限。')
text('亮度问题应在几何基本对齐之后再处理。可以先估计重叠区增益、避开饱和反光，再用最优接缝和多频段金字塔融合减轻亮度阶跃。对当前错位明显的贴纸，直接提高羽化范围只会扩散重影，因此更合理的顺序是先处理几何，再做曝光补偿，最后融合。')

heading('参考资料与工具使用说明')
text('［1］zhangshaoming-tongji，数字图像处理课程公开仓库，期末大作业考试题与数据来源说明。实验要求和第一、二题输入来自该仓库，访问日期为 2026 年 12 月 31 日。\n\nhttps://github.com/zhangshaoming-tongji/DIP/tree/main/exam')
text('［2］OpenCV 官方文档：图像滤波、Canny、SIFT、特征匹配、findHomography 与 warpPerspective。官方接口仅用于允许调用的特征提取、显示辅助及对照。\n\nhttps://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html\n\nhttps://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html\n\nhttps://docs.opencv.org/4.x/d1/de0/tutorial_py_feature_homography.html')
text('［3］NumPy 官方文档：numpy.fft.fft2、fftshift 与 ifftshift，作为变换、中心化和数据类型约定的参考。\n\nhttps://numpy.org/doc/stable/reference/routines.fft.html')
text('［4］课程随附 data/SOURCES.md。building 来源于 OpenCV 官方样例，pan_town 来自 LandCover.ai 裁片；许可证与课程说明原样保留，数据不重新授权。')
text('工具使用说明：代码与文档整理使用 Codex 辅助，后续调试、复现与结果核验由本人负责。')

heading('附录：代码与证据索引')
table(['要求','核心代码','结果证据'],[
    ['二维卷积、可分离和边界','q1_conv_freq/core.py','results/q1/convolution_metrics.csv、timing.png'],
    ['幅相分析','q1_conv_freq/main.py','results/q1/spectra.png、reconstructions.png、phase_swap.png'],
    ['Canny 五步','q2_edge/core.py','results/q2/canny_steps.png、step_01～09.png'],
    ['过零与多算子','q2_edge/core.py、main.py','results/q2/*_operators.png、*_crops.png'],
    ['噪声控制实验','q2_edge/main.py','results/q2/noise_metrics.csv、noise_sigma.png、noise_threshold.png'],
    ['SIFT、粗精匹配','q3_stitching/main.py','results/q3/features.csv、ratio_sweep.csv、matches_*.jpg'],
    ['归一化 DLT + RANSAC','q3_stitching/geometry.py','results/q3/pair_metrics.csv、summary.json、ransac_vs_ordinary.jpg'],
    ['画布、逆向采样、融合','q3_stitching/geometry.py、main.py','results/q3/panorama*.jpg、warp_metrics.csv'],
    ['独立数值校验','tests/test_algorithms.py','results/verification.json']])
(REPORT/'report.md').write_text('\n'.join(parts),encoding='utf-8')

readme=f'''# 数字图像处理期末大作业

[阅读完整实验报告](report/report.md) · [PDF 报告](report/report.pdf) · [Word 可编辑版](report/report.docx)

姓名：{name}　学号：{student}  
公开仓库：{repo}

本项目包含卷积与频谱分析、完整 Canny、五张电梯厅自拍图的特征匹配与透视拼接。课程截止说明为 1 月 11 日 08:00，结合本次发布时间对应 2027 年 1 月 11 日；以课程平台正式通知为准。

## 环境与运行

实测：{env['os']}，{env['cpu']}，内存 {env['ram_gib']} GiB，Python {env['python']}。依赖固定在 requirements.txt。核心算法使用 NumPy，OpenCV 用于允许的 SIFT/ORB、匹配、参照实验与图像编解码。

```bash
python -m pip install -r requirements.txt
python run_all.py
python -m unittest discover -s tests -v
python verify_project.py
python build_report.py
```

分题运行：

```bash
python q1_conv_freq/main.py --data data/q1 --out results/q1 --repeats 5
python q2_edge/main.py --data data/q2 --out results/q2
python q3_stitching/main.py --data data/q3 --out results/q3 --max-side 1100
```

程序已兼容含中文路径。第三题按文件名排序读入 01.jpg～05.jpg，以第 3 帧为基准。测试照片和课程数据已包含在仓库，运行无需重新下载；prepare_photos.py 只用于记录初次整理过程，复现时无需执行。所有输入图与结果均小于 50 MB。

## 目录

```text
q1_conv_freq/       自实现直接、可分离卷积，Sobel，DFT 幅相实验
q2_edge/            Canny 五步、插值 NMS、LoG 过零和噪声实验
q3_stitching/       SIFT/ORB、匹配、归一化 DLT、RANSAC、逆向投影和羽化
data/               课程固定测试图、五张自拍图及来源清单
results/            原始数值 CSV/JSON、各步图像和全景
report/             六章节实验报告与工具说明
tests/              针对方向、连通和几何的独立数值用例
run_all.py          依次执行三题
build_report.py     读取 JSON 更新报告与运行说明
verify_project.py   核验输入校验值、结果和报告资源
```

## 主要结果

31×31 复制边界高斯核：直接与分离最大误差 {r31['max_error']:.3e}，实测加速 {r31['speedup']:.2f} 倍。Canny 共享梯度参考 IoU：建筑 {q2['operators'][0]['iou']:.4f}，村镇 {q2['operators'][1]['iou']:.4f}。五帧拼接画布 {q3['canvas_size'][0]}×{q3['canvas_size'][1]}，主模型各相邻对内点平均重投影误差 {min(errors):.3f}～{max(errors):.3f} px。

![直接覆盖全景](results/q3/panorama.jpg)

照片中的电梯门、墙面和突出面板不完全共面，直接覆盖仍有局部错位和亮度阶跃；羽化减轻硬接缝但会产生重影。报告包含这些缺陷、与 OpenCV 的独立对照、普通 DLT 抗粗差失败案例以及参考帧敏感性，不把小的内点误差当成全局无误差。

## 自实现与对照边界

- 核心卷积没有调用 filter2D/GaussianBlur/sepFilter2D；filter2D 只在第一题独立数值参照使用。
- Canny 核心的平滑、梯度、NMS、双阈值和 BFS 全部直接实现；官方 Canny 仅在对照中调用。
- DLT/RANSAC 主结果来自 geometry.py；findHomography 只用于参考模型。
- 自实现逆向双线性透视变换与 warpPerspective 的内部区域比较，MAE 约 0～0.027 灰度级；另输出羽化融合。
- 报告表格与原始 CSV/JSON 对应。重新运行后，可执行 build_report.py 同步表格；Word/PDF 需另行更新排版。

## 来源和工具说明

课程要求与数据：zhangshaoming-tongji/DIP 的 exam 目录，原说明保留在 course_requirements/ 和 data/SOURCES.md；自拍图的原文件名和 SHA-256 见 data/q3/provenance.json。数据按原许可使用，尤其 pan_town 的 CC BY-NC-SA 4.0 不改变。

代码与文档整理使用 Codex 辅助，后续调试、复现与结果核验由本人负责。
'''
(ROOT/'README.md').write_text(readme,encoding='utf-8')
print('Report updated:',len(''.join(parts)),'characters')

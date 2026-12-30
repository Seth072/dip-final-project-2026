from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import read_image,save_image,panel,stretch,write_csv,write_json,edge_metrics
from q2_edge.core import canny, log_edges, classify, hysteresis, nms_interpolated

def _official(steps, low, high):
    # Shared, rounded gradients isolate NMS/hysteresis differences, avoiding an
    # implicit Gaussian inside Canny (OpenCV's image overload does not add one).
    gx = np.rint(steps['gx']).astype(np.int16)
    gy = np.rint(steps['gy']).astype(np.int16)
    return cv2.Canny(gx,gy,low,high,L2gradient=True) != 0

def run(data,out):
    data,out = Path(data),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    all_metrics, comparisons, nms_rows = [], [], []
    for name, low, high, crop in [('building',40,100,(250,150,470,330)),
                                 ('pan_town',30,75,(180,130,340,290))]:
        a = read_image(data/f'{name}.png')
        steps = canny(a,1.5,low,high)
        official = _official(steps,low,high)
        rounded_input = np.rint(steps['smooth']).clip(0,255).astype(np.uint8)
        official_image = cv2.Canny(rounded_input,low,high,apertureSize=3,L2gradient=True) != 0
        log, response = log_edges(a,1.5,3.)
        sobel = steps['magnitude'] >= high
        interpolated = hysteresis(classify(nms_interpolated(steps['magnitude'],steps['direction']),low,high))
        metric = {'image':name,'sigma':1.5,'low':low,'high':high,**edge_metrics(steps['edges'],official),
                  'image_api_iou':edge_metrics(steps['edges'],official_image)['iou']}
        all_metrics.append(metric)
        for method, result in [('NMS4',steps['edges']),('NMS插值',interpolated)]:
            nms_rows.append({'image':name,'method':method,**edge_metrics(result,official)})
        methods = [('原图',a),('Sobel 单阈值',sobel),('LoG 过零点（对比阈值 3）',log),
                   ('自实现 Canny',steps['edges']),('OpenCV Canny（共享梯度）',official),
                   ('自实现插值 NMS',interpolated)]
        panel(out/f'{name}_operators.png',methods,3)
        x0,y0,x1,y1=crop
        panel(out/f'{name}_crops.png',[(title,arr[y0:y1,x0:x1]) for title,arr in methods],3)
        for title,result in [('canny',steps['edges']),('sobel',sobel),('log',log),('opencv',official),('interpolated',interpolated)]:
            save_image(out/f'{name}_{title}.png',result)
        if name == 'building':
            hsv = np.zeros((*a.shape,3),np.uint8)
            hsv[:,:,0] = np.rint((steps['direction']%(2*np.pi))*179/(2*np.pi)).astype(np.uint8)
            hsv[:,:,1] = 255
            hsv[:,:,2] = stretch(steps['magnitude'])
            direction = cv2.cvtColor(hsv,cv2.COLOR_HSV2RGB)
            state_rgb = np.zeros((*a.shape,3),np.uint8)
            state_rgb[steps['state']==1] = (255,160,0)
            state_rgb[steps['state']==2] = (255,255,255)
            stages=[('a 原图',a),('b 高斯平滑 σ=1.5',steps['smooth']),
                    ('c 梯度幅值',stretch(steps['magnitude'])),('d 梯度方向（色相）',direction),
                    ('e 四方向非极大值抑制',stretch(steps['nms'])),
                    ('f 双阈值：白=强，橙=弱',state_rgb),
                    ('g 八邻域 BFS 最终边缘',steps['edges']),
                    ('h OpenCV Canny（共享梯度）',official),
                    ('i 插值 NMS 最终边缘',interpolated)]
            panel(out/'canny_steps.png',stages,3,size=4.8)
            for i,(title,arr) in enumerate(stages):
                if arr.ndim==3:
                    arr = cv2.cvtColor(arr,cv2.COLOR_RGB2BGR)
                save_image(out/f'step_{i+1:02d}.png',arr)
        print('Q2',name,'IoU',metric['iou'], flush=True)
    write_csv(out/'operator_metrics.csv',all_metrics)
    write_csv(out/'nms_metrics.csv',nms_rows)
    clean = read_image(data/'building.png')
    fixed_baseline = canny(clean,1.5,40,100)['edges']
    noise_rows, sigma_grid, threshold_grid, noise_stats = [], [], [], []
    for level in (15,30):
        noisy = read_image(data/f'building_noise_s{level}.png')
        residual = noisy.astype(float)-clean.astype(float)
        rmse=float(np.sqrt(np.mean(residual**2)))
        noise_stats.append({'sigma_set':level,'mean_error':float(residual.mean()),
                            'actual_std':float(residual.std()),'rmse':rmse,'psnr_db':float(20*np.log10(255/rmse))})
        for sigma in (.8,1.5,3.):
            steps=canny(noisy,sigma,40,100)
            matched_clean=canny(clean,sigma,40,100)['edges']
            metric=edge_metrics(steps['edges'],matched_clean)
            noise_rows.append({'experiment':'sigma','noise':level,'sigma':sigma,'low':40,'high':100,
                               **metric,'iou_fixed_baseline':edge_metrics(steps['edges'],fixed_baseline)['iou']})
            sigma_grid.append((f'噪声 {level}，σ={sigma}\nIoU={metric["iou"]:.3f}，占比={metric["edge_fraction"]:.3f}',steps['edges']))
        for low,high in ((20,50),(40,100),(60,150)):
            steps=canny(noisy,1.5,low,high)
            matched_clean=canny(clean,1.5,low,high)['edges']
            metric=edge_metrics(steps['edges'],matched_clean)
            noise_rows.append({'experiment':'threshold','noise':level,'sigma':1.5,'low':low,'high':high,
                              **metric,'iou_fixed_baseline':edge_metrics(steps['edges'],fixed_baseline)['iou']})
            threshold_grid.append((f'噪声 {level}，阈值 {low}/{high}\nIoU={metric["iou"]:.3f}，占比={metric["edge_fraction"]:.3f}',steps['edges']))
        print('Q2 noise experiments',level,flush=True)
    panel(out/'noise_sigma.png',sigma_grid,3,size=5)
    panel(out/'noise_threshold.png',threshold_grid,3,size=5)
    write_csv(out/'noise_metrics.csv',noise_rows)
    write_json(out/'noise_statistics.json',noise_stats)
    fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for level in (15,30):
        for experiment,index in [('sigma',0),('threshold',1)]:
            subset=[r for r in noise_rows if r['noise']==level and r['experiment']==experiment]
            xs=[r['sigma'] if experiment=='sigma' else r['high'] for r in subset]
            ax[index].plot(xs,[r['iou'] for r in subset],'o-',label=f'噪声 σn={level}')
    ax[0].set(xlabel='高斯标准差 σ',ylabel='同参数无噪参考 IoU',title='固定阈值 40/100')
    ax[1].set(xlabel='高阈值（低阈值为其 0.4 倍）',ylabel='同参数无噪参考 IoU',title='固定平滑 σ=1.5')
    for a in ax:
        a.legend()
        a.grid(alpha=.25)
    fig.savefig(out/'noise_curves.png')
    plt.close(fig)
    write_json(out/'summary.json',{'operators':all_metrics,'nms':nms_rows,'noise':noise_rows,'noise_statistics':noise_stats,
                                 'baseline_note':'IoU uses clean output with the same parameters; fixed baseline IoU also saved.'})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/q2')
    p.add_argument('--out',default='results/q2')
    args=p.parse_args()
    run(args.data,args.out)

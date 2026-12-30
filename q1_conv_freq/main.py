from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from time import perf_counter
import cv2
import numpy as np
import matplotlib.pyplot as plt
from common import read_image, save_image, panel, stretch, write_csv, write_json
from q1_conv_freq.core import (gaussian_vector, convolve2d, convolve_separable,
                               sobel_gradients, centered_dft, centered_idft)

def run(data, out, repeats=5):
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    image = read_image(data/'lena_512.png').astype(np.float64)
    rows, borders = [], {}
    for border in ('zero', 'replicate'):
        for k in (5,15,31):
            sigma = (k-1)/6
            g = gaussian_vector(k, sigma)
            kernel = np.outer(g, g)
            direct = convolve2d(image, kernel, border)
            separated = convolve_separable(image, g, g, border)
            dtimes, stimes = [], []
            # Warm-up precedes timing. Interleave order to reduce systematic drift.
            for repeat in range(repeats):
                funcs = [(convolve2d, (image,kernel,border), dtimes),
                         (convolve_separable, (image,g,g,border), stimes)]
                if repeat%2:
                    funcs.reverse()
                for func, args, times in funcs:
                    start = perf_counter()
                    func(*args)
                    times.append((perf_counter()-start)*1000)
            diff = direct-separated
            # OpenCV is used only as an independent numeric reference.
            official = cv2.filter2D(image, -1, kernel[::-1,::-1],
                         borderType=cv2.BORDER_CONSTANT if border == 'zero' else cv2.BORDER_REPLICATE)
            row = dict(border=border, k=k, sigma=sigma, kernel_sum=float(kernel.sum()),
                       max_error=float(np.abs(diff).max()), rmse=float(np.sqrt(np.mean(diff**2))),
                       direct_ms=float(np.mean(dtimes)), separable_ms=float(np.mean(stimes)),
                       direct_std_ms=float(np.std(dtimes)), separable_std_ms=float(np.std(stimes)),
                       speedup=float(np.mean(dtimes)/np.mean(stimes)), theoretical_speedup=k/2,
                       opencv_max_error=float(np.max(np.abs(direct-official))), repeats=repeats)
            rows.append(row)
            save_image(out/f'gaussian_k{k}_{border}.png', direct)
            np.savetxt(out/f'kernel_{k}.csv', kernel, delimiter=',', fmt='%.17g')
            if k == 31:
                borders[border] = direct
            print('Q1 convolution', border, k, row['max_error'], 'speedup', round(row['speedup'],2), flush=True)
    write_csv(out/'convolution_metrics.csv', rows)
    gray_range=('gray',{'vmin':0,'vmax':255})
    panel(out/'boundary_comparison.png', [('原图左上角',image[:100,:180],*gray_range),
          ('补零 K=31：边缘变暗',borders['zero'][:100,:180],*gray_range),
          ('边缘复制 K=31',borders['replicate'][:100,:180],*gray_range)], 3)
    fig, ax = plt.subplots(1,2, figsize=(11,4), constrained_layout=True)
    r = [x for x in rows if x['border']=='replicate']
    ks = [x['k'] for x in r]
    ax[0].errorbar(ks,[x['direct_ms'] for x in r], yerr=[x['direct_std_ms'] for x in r], marker='o',label='二维直接卷积')
    ax[0].errorbar(ks,[x['separable_ms'] for x in r], yerr=[x['separable_std_ms'] for x in r], marker='s',label='可分离卷积')
    ax[0].set(xlabel='核边长 K',ylabel='时间 / ms',title=f'512×512，边缘复制，{repeats} 次均值±标准差')
    ax[0].legend()
    ax[1].plot(ks,[x['speedup'] for x in r], 'o-',label='实测')
    ax[1].plot(ks,np.array(ks)/2, '--',label='理论 K/2')
    ax[1].set(xlabel='核边长 K',ylabel='加速比',title='直接卷积耗时 / 可分离卷积耗时')
    ax[1].legend()
    fig.savefig(out/'timing.png')
    plt.close(fig)
    gx, gy = sobel_gradients(image)
    scale = max(np.abs(gx).max(),np.abs(gy).max())
    displayx, displayy = 127.5+127.5*gx/scale, 127.5+127.5*gy/scale
    panel(out/'sobel_gradients.png', [('水平梯度（零值为中灰）',displayx,*gray_range),
           ('竖直梯度（零值为中灰）',displayy,*gray_range), ('梯度幅值（线性拉伸）',stretch(np.hypot(gx,gy)))],3)
    fft_images = [read_image(data/n).astype(float) for n in ('lena_256.png','cameraman_256.png')]
    spectra = [centered_dft(a) for a in fft_images]
    figures, reconstruct, fft_rows = [], [], []
    for name, a, f in zip(('Lena','Cameraman'),fft_images,spectra):
        mag, phase = np.abs(f), np.angle(f)
        figures += [(name+' 原图',a), (name+' 对数幅度谱',np.log1p(mag)),
                    (name+' 相位谱 [-π,π]',(phase+np.pi)/(2*np.pi),'twilight')]
        full = centered_idft(mag*np.exp(1j*phase))
        only_mag = centered_idft(mag)
        only_phase = centered_idft(np.exp(1j*phase))
        for label, value in [('full',full),('magnitude_only',only_mag),('phase_only',only_phase)]:
            np.save(out/f'{name.lower()}_{label}.npy',value.real)
        reconstruct += [(name+' 完整重建',full.real),
                         (name+' 仅幅度（线性拉伸）',stretch(only_mag.real)),
                         (name+' 仅相位（线性拉伸）',stretch(only_phase.real))]
        yy, xx = np.indices(a.shape)
        checker = (-1.)**(xx+yy)
        fft_rows.append({'image':name, 'max_error':float(np.abs(full.real-a).max()),
            'imaginary_max':float(np.abs(full.imag).max()),
            'centering_equivalence_error':float(np.abs(np.fft.fft2(a*checker)-f).max()),
            'phase_only_min':float(only_phase.real.min()),'phase_only_max':float(only_phase.real.max()),
            'magnitude_only_min':float(only_mag.real.min()),'magnitude_only_max':float(only_mag.real.max())})
    swapped = [centered_idft(np.abs(spectra[0])*np.exp(1j*np.angle(spectra[1]))),
               centered_idft(np.abs(spectra[1])*np.exp(1j*np.angle(spectra[0])))]
    panel(out/'spectra.png',figures,3)
    panel(out/'reconstructions.png',reconstruct,3)
    panel(out/'phase_swap.png', [('Lena 幅度 + Cameraman 相位',stretch(swapped[0].real)),
                               ('Cameraman 幅度 + Lena 相位',stretch(swapped[1].real))],2)
    write_json(out/'fourier_metrics.json',fft_rows)
    write_json(out/'summary.json',{'convolution':rows, 'fourier':fft_rows})

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data',default='data/q1')
    p.add_argument('--out',default='results/q1')
    p.add_argument('--repeats',type=int,default=5)
    args = p.parse_args()
    if args.repeats < 2:
        p.error('耗时实验至少重复两次')
    run(args.data,args.out,args.repeats)

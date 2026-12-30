from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import argparse
from time import perf_counter
import cv2
import numpy as np
from common import read_image,save_image,panel,write_csv,write_json
from q3_stitching.geometry import (dlt,ransac_homography,reprojection_errors,project_points,
                                   global_transforms,canvas_geometry,inverse_warp_bilinear)

def rgb(a):
    return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)

def match_points(matches,kp1,kp2):
    return (np.array([kp1[m.queryIdx].pt for m in matches],float),
            np.array([kp2[m.trainIdx].pt for m in matches],float))

def draw_links(a,b,kpa,kpb,matches,mask=None,maximum=90):
    """Evenly sample input order; include outliers explicitly when a mask exists."""
    if mask is None:
        ids=np.linspace(0,len(matches)-1,min(maximum,len(matches)),dtype=int)
    else:
        inside,outside=np.flatnonzero(mask),np.flatnonzero(~mask)
        oi=outside[np.linspace(0,len(outside)-1,min(25,len(outside)),dtype=int)] if len(outside) else []
        ni=inside[np.linspace(0,len(inside)-1,min(maximum-len(oi),len(inside)),dtype=int)] if len(inside) else []
        ids=np.array(list(ni)+list(oi),int)
    h=max(a.shape[0],b.shape[0]); w=a.shape[1]+b.shape[1]
    canvas=np.zeros((h,w,3),np.uint8)
    canvas[:a.shape[0],:a.shape[1]]=a
    canvas[:b.shape[0],a.shape[1]:]=b
    for i in ids:
        m=matches[i]
        p=tuple(np.rint(kpa[m.queryIdx].pt).astype(int))
        q=np.rint(kpb[m.trainIdx].pt).astype(int);q[0]+=a.shape[1]
        color=(60,210,60) if mask is None or mask[i] else (40,40,240)
        cv2.line(canvas,p,tuple(q),color,1,cv2.LINE_AA)
        cv2.circle(canvas,p,3,color,1,cv2.LINE_AA)
        cv2.circle(canvas,tuple(q),3,color,1,cv2.LINE_AA)
    return canvas

def stitch(images,pairwise,reference,custom=False,feather=False):
    transforms=global_transforms(pairwise,reference)
    size,t=canvas_geometry(images,transforms)
    canvas=np.zeros((size[1],size[0],3),np.uint8)
    total=np.zeros_like(canvas,dtype=float)
    denominator=np.zeros(canvas.shape[:2],float)
    warps,masks=[],[]
    for a,h in zip(images,transforms):
        if custom:
            warped,mask=inverse_warp_bilinear(a,t@h,size)
        else:
            warped=cv2.warpPerspective(a,t@h,size,flags=cv2.INTER_LINEAR)
            mask=cv2.warpPerspective(np.ones(a.shape[:2],np.uint8),t@h,size,
                                    flags=cv2.INTER_NEAREST)!=0
        canvas[mask]=warped[mask]
        if feather:
            # Padding ensures a finite distance even for a frame filling canvas.
            distance=cv2.distanceTransform(np.pad(mask.astype(np.uint8),1),cv2.DIST_L2,3)[1:-1,1:-1]
            weight=np.where(mask,np.maximum(distance,1e-3),0)
            total+=warped*weight[:,:,None]
            denominator+=weight
        warps.append(warped);masks.append(mask)
    if feather:
        canvas=np.rint(total/np.maximum(denominator[:,:,None],1e-12)).clip(0,255).astype(np.uint8)
    return canvas,warps,masks,transforms,t

def run(data,out,max_side=1100):
    data,out=Path(data),Path(out)
    out.mkdir(parents=True,exist_ok=True)
    paths=sorted(p for p in data.iterdir() if p.suffix.lower() in ('.jpg','.jpeg','.png'))
    if not 3<=len(paths)<=5:
        raise ValueError(f'需要 3～5 张按文件名排序的连续图像，目前 {len(paths)} 张')
    images,features,feature_rows=[],[],[]
    sift=cv2.SIFT_create(nfeatures=5000)
    orb=cv2.ORB_create(nfeatures=5000)
    for i,path in enumerate(paths):
        raw=read_image(path,False)
        scale=min(1.,max_side/max(raw.shape[:2]))
        a=cv2.resize(raw,(round(raw.shape[1]*scale),round(raw.shape[0]*scale)),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        # Warm up both implementations before a three-run average; exclude
        # one-time allocator / backend startup costs from the speed comparison.
        sift.detectAndCompute(gray,None)
        orb.detectAndCompute(gray,None)
        sift_times,orb_times=[],[]
        for _ in range(3):
            start=perf_counter();kp,descriptor=sift.detectAndCompute(gray,None);sift_times.append((perf_counter()-start)*1000)
            start=perf_counter();okp,od=orb.detectAndCompute(gray,None);orb_times.append((perf_counter()-start)*1000)
        elapsed,orb_ms=float(np.mean(sift_times)),float(np.mean(orb_times))
        if descriptor is None or len(kp)<4:
            raise ValueError(f'{path.name} 特征点不足')
        cell=np.zeros((4,4),bool)
        for point in kp:
            x,y=point.pt
            cell[min(3,int(y/a.shape[0]*4)),min(3,int(x/a.shape[1]*4))]=True
        feature_rows.append({'frame':i+1,'file':path.name,'original_w':raw.shape[1],'original_h':raw.shape[0],
            'processed_w':a.shape[1],'processed_h':a.shape[0],'sift_count':len(kp),'sift_ms':elapsed,
            'orb_count':len(okp),'orb_ms':orb_ms,'occupied_cells_4x4':int(cell.sum()),'timing_repeats':3})
        save_image(out/f'keypoints_{i+1:02d}.jpg',cv2.drawKeypoints(a,kp,None,flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS))
        images.append(a);features.append((kp,descriptor))
    panel(out/'inputs.jpg',[(f'第 {i+1} 帧，{a.shape[1]}×{a.shape[0]}',rgb(a)) for i,a in enumerate(images)],3)
    panel(out/'keypoints.jpg',[(f'第 {i+1} 帧：{len(kp)} 个 SIFT 点',rgb(read_image(out/f'keypoints_{i+1:02d}.jpg',False))) for i,(kp,_) in enumerate(features)],3)
    matcher=cv2.BFMatcher(cv2.NORM_L2)
    pairwise,cv_pairwise,pair_rows,ratio_rows,matrices=[],[],[],[],[]
    loose_case=None
    for i in range(len(images)-1):
        kp1,d1=features[i];kp2,d2=features[i+1]
        knn=matcher.knnMatch(d1,d2,k=2)
        coarse=[m[0] for m in knn if len(m)]
        good=[m for m,n in knn if m.distance<.75*n.distance]
        source,target=match_points(good,kp1,kp2)
        h,inside,stats=ransac_homography(source,target,seed=2026+i)
        hc,mc=cv2.findHomography(source,target,cv2.RANSAC,3.,maxIters=5000,confidence=.995)
        if hc is None:
            raise ValueError('OpenCV 参考模型失败')
        cv_errors=reprojection_errors(hc,source,target)
        # Re-evaluate both models at exactly the same Euclidean 3 px criterion.
        cin=cv_errors<=3.
        corners=np.array([[0.,0.],[images[i].shape[1]-1.,0.],
                         [images[i].shape[1]-1.,images[i].shape[0]-1.],[0.,images[i].shape[0]-1.]])
        corner_delta=np.linalg.norm(project_points(h,corners)-project_points(hc,corners),axis=1)
        overlap=cv2.warpPerspective(np.ones(images[i].shape[:2],np.uint8),h,
                        (images[i+1].shape[1],images[i+1].shape[0]),flags=cv2.INTER_NEAREST)
        row={'pair':f'{i+1}-{i+2}','coarse_count':len(coarse),'ratio':.75,'fine_count':len(good),**stats,
              'opencv_inliers':int(cin.sum()),'opencv_mean_error_px':float(cv_errors[cin].mean()),
              'corner_difference_mean_px':float(corner_delta.mean()),
              'target_coverage':float((overlap!=0).mean())}
        pair_rows.append(row);pairwise.append(h);cv_pairwise.append(hc)
        matrices.append({'pair':row['pair'],'maps':'frame_i_to_frame_i_plus_1','custom_H':h.tolist(),'opencv_H':hc.tolist()})
        for ratio in (.6,.75,.9):
            selected=[m for m,n in knn if m.distance<ratio*n.distance]
            ps,pt=match_points(selected,kp1,kp2)
            hr,mr,sr=ransac_homography(ps,pt,seed=2126+i)
            ratio_rows.append({'pair':row['pair'],'ratio':ratio,'retained':len(selected),**sr})
        cs,ct=match_points(coarse,kp1,kp2)
        coarse_mask=reprojection_errors(h,cs,ct)<=3.
        coarse_draw=draw_links(images[i],images[i+1],kp1,kp2,coarse,coarse_mask)
        fine_draw=draw_links(images[i],images[i+1],kp1,kp2,good,inside)
        panel(out/f'matches_{i+1}_{i+2}.jpg',[(f'最近邻粗匹配 {len(coarse)}；红线=模型外点',rgb(coarse_draw)),
               (f'比值 0.75 后 {len(good)}，内点 {inside.sum()}；绿线=内点',rgb(fine_draw))],1,size=11)
        loose=[m for m,n in knn if m.distance<.9*n.distance]
        ps,pt=match_points(loose,kp1,kp2)
        _,lm,ls=ransac_homography(ps,pt,seed=2126+i)
        if loose_case is None or (~lm).mean()>loose_case[0]:
            loose_case=((~lm).mean(),i,ps,pt,lm)
        print('Q3',row,flush=True)
    _,idx,ps,pt,selection=loose_case
    robust,inside,rs=ransac_homography(ps,pt,seed=3126)
    ordinary=dlt(ps,pt)
    # Fair evaluation: exactly the same robust consensus for both models.
    e_ordinary=reprojection_errors(ordinary,ps,pt)
    e_robust=reprojection_errors(robust,ps,pt)
    robustness={'pair':f'{idx+1}-{idx+2}','ratio':.9,'matches':len(ps),'outliers':int((~inside).sum()),
                'ordinary_mean_on_ransac_consensus_px':float(e_ordinary[inside].mean()),
                'ransac_mean_on_ransac_consensus_px':float(e_robust[inside].mean()),
                'ordinary_H':ordinary.tolist(),'ransac_H':robust.tolist()}
    corners=np.array([[0.,0.],[images[idx].shape[1]-1.,0.],
                      [images[idx].shape[1]-1.,images[idx].shape[0]-1.],[0.,images[idx].shape[0]-1.]])
    boundary_images=[]
    for title,h,color in [('普通 DLT：未剔除粗差',ordinary,(0,0,255)),('自实现 RANSAC + DLT',robust,(0,220,0))]:
        drawn=images[idx+1].copy()
        corner=project_points(h,corners)
        corner=np.clip(corner,-100000,100000)
        cv2.polylines(drawn,[np.rint(corner).astype(np.int32)],True,color,3,cv2.LINE_AA)
        boundary_images.append((title,rgb(drawn)))
    panel(out/'ransac_vs_ordinary.jpg',boundary_images,2)
    reference=len(images)//2
    direct,warps,masks,transforms,t=stitch(images,pairwise,reference)
    cvpan,_,_,_,_=stitch(images,cv_pairwise,reference)
    feather,_,_,_,_=stitch(images,pairwise,reference,feather=True)
    custom,custom_warps,custom_masks,_,_=stitch(images,pairwise,reference,custom=True)
    size=(direct.shape[1],direct.shape[0])
    warp_metrics=[]
    for i,(a,h,own,ownmask,library,libmask) in enumerate(zip(images,transforms,custom_warps,custom_masks,warps,masks)):
        interior=cv2.erode((ownmask&libmask).astype(np.uint8),np.ones((3,3),np.uint8))!=0
        residual=own[interior].astype(float)-library[interior].astype(float)
        warp_metrics.append({'frame':i+1,'valid_interior_pixels':int(interior.sum()),
                             'mae':float(np.abs(residual).mean()),'rmse':float(np.sqrt(np.mean(residual**2))),
                             'max_error':float(np.abs(residual).max())})
    seam_rows=[]
    seam_panels=[]
    for i in range(len(images)-1):
        overlap=masks[i]&masks[i+1]
        difference=np.abs(warps[i].astype(float)-warps[i+1].astype(float)).mean(axis=2)
        seam_rows.append({'pair':f'{i+1}-{i+2}','overlap_pixels':int(overlap.sum()),
                          'overlap_mae_rgb':float(difference[overlap].mean())})
    # Show two real seams, not arbitrary visually pleasant patches.
    for i in (1,len(images)-1):
        edge=(masks[i].astype(np.uint8)-cv2.erode(masks[i].astype(np.uint8),np.ones((3,3),np.uint8)))!=0
        overlap_previous=np.logical_or.reduce(masks[:i])
        yy,xx=np.nonzero(edge&overlap_previous)
        if len(xx):
            middle=len(xx)//2
            cx,cy=int(xx[middle]),int(yy[middle])
            x0,y0=max(0,cx-130),max(0,cy-110)
            x1,y1=min(direct.shape[1],x0+260),min(direct.shape[0],y0+220)
            seam_panels += [(f'第 {i+1} 帧边界，直接覆盖',rgb(direct[y0:y1,x0:x1])),
                            (f'相同区域，羽化融合',rgb(feather[y0:y1,x0:x1]))]
    if seam_panels:
        panel(out/'seam_crops.jpg',seam_panels,2)
    save_image(out/'panorama.jpg',direct)
    save_image(out/'panorama_feather.jpg',feather)
    save_image(out/'panorama_custom_warp.jpg',custom)
    save_image(out/'panorama_opencv_model.jpg',cvpan)
    panel(out/'panorama_comparison.jpg',[('自实现 DLT/RANSAC，直接覆盖',rgb(direct)),
          ('OpenCV 单应估计，直接覆盖',rgb(cvpan)),('自实现模型，羽化融合',rgb(feather))],1,size=12)
    reference_rows=[]
    for ref in (0,reference,len(images)-1):
        candidate,_,_,hs,tr=stitch(images,pairwise,ref)
        save_image(out/f'reference_{ref+1}.jpg',candidate)
        scales=[]
        for a,h in zip(images,hs):
            c=np.array([[0.,0.],[a.shape[1]-1.,0.],[a.shape[1]-1.,a.shape[0]-1.],[0.,a.shape[0]-1.]])
            polygon=project_points(h,c).astype(np.float32)
            scales.append(float(abs(cv2.contourArea(polygon))/((a.shape[1]-1)*(a.shape[0]-1))))
        reference_rows.append({'reference':ref+1,'width':candidate.shape[1],'height':candidate.shape[0],
                               'min_projected_area_ratio':min(scales),'max_projected_area_ratio':max(scales)})
    write_csv(out/'features.csv',feature_rows)
    write_csv(out/'pair_metrics.csv',pair_rows)
    write_csv(out/'ratio_sweep.csv',ratio_rows)
    write_csv(out/'warp_metrics.csv',warp_metrics)
    write_csv(out/'seam_metrics.csv',seam_rows)
    write_csv(out/'reference_metrics.csv',reference_rows)
    summary={'features':feature_rows,'pairs':pair_rows,'ratios':ratio_rows,'matrices':matrices,
             'robustness':robustness,'reference_frame':reference+1,'canvas_size':list(size),
             'translation':t.tolist(),'global_transforms':[h.tolist() for h in transforms],
             'warp':warp_metrics,'seams':seam_rows,'references':reference_rows}
    write_json(out/'summary.json',summary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/q3')
    p.add_argument('--out',default='results/q3')
    p.add_argument('--max-side',type=int,default=1100)
    args=p.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(2026)
    run(args.data,args.out,args.max_side)

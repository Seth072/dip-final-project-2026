"""Copy user-provided images in observed left-to-right order; keep provenance."""
from pathlib import Path
import hashlib
import shutil
import cv2
from common import read_image,write_json

FILES=['c4316807f34f11588a4a6000aa512065.jpg','05128ea1f1f45d2e2ad9beb8e222d114.jpg',
       '32ec9646b322034b336a5356e27a0479.jpg','dc692a8cbf37163c56ca8b6eed947cf5.jpg',
       'fdd2fc04e9ef44cd8174ea5cf931677b.jpg']

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    destination=base/'data/q3'
    destination.mkdir(parents=True,exist_ok=True)
    records=[]
    for i,name in enumerate(FILES,1):
        source=base.parent/name
        a=read_image(source,False)
        target=destination/f'{i:02d}.jpg'
        shutil.copyfile(source,target)
        records.append({'frame':i,'file':target.name,'source_filename':name,
                        'width':a.shape[1],'height':a.shape[0],
                        'sha256':hashlib.sha256(source.read_bytes()).hexdigest()})
    write_json(destination/'provenance.json',{'source':'用户提供的自拍图像，按观察到的视角从左到右排序',
        'scene':'电梯厅，金属电梯门、墙面标牌与呼梯面板',
        'capture_device':'文件未包含 EXIF，未推断设备、拍摄时间和曝光参数',
        'estimated_overlap_note':'高重叠序列；程序另记录单应模型下的几何覆盖比例，该值不是实测相机转角',
        'images':records})
    print('Prepared',len(records),'user images')

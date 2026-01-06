# import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11/yolo11n-HSFPN-ELA-CA.yaml')
    # model.load('yolo11n.pt') # loading pretrain weights
    model.train(data='data/data_voc2007.yaml',
                # data='data/data1.yaml',
                cache=False,
                imgsz=640,
                epochs=300,
                batch=8,
                close_mosaic=0,
                workers=8,
                # device='0',
                optimizer='SGD', # using SGD
                # patience=0, # set 0 to close earlysatop.
                # resume=True,
                # amp=False, # close amp
                # fraction=0.2,
                project='runs/train',
                name='data_voc2007-v11n-HSFPN-ELA-CA',
                )
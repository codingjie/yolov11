import os
os.environ['CUDA_VISIBLE_DEVICES'] = '7'

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11/yolo11m.yaml')
    # model.load('yolo11n.pt') # loading pretrain weights
    model.train(data='data/data-person_box.yaml',
                cache=False,
                imgsz=640,
                epochs=300,
                batch=8,
                close_mosaic=0,
                workers=8,
                # device='0',
                optimizer='SGD', # using SGD
                # patience=0, # set 0 to close earlystop.
                # resume=True,
                # amp=False, # close amp
                # fraction=0.2,
                project='runs/train',
                name='person_box-v11m',
                )

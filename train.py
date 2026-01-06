import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO


if __name__ == '__main__':
    model = YOLO('ultralytics/cfg/models/11/yolo11m.yaml')
    # model.load('yolo11n.pt') # loading pretrain weights
    # model.train(data='data/data_voc2007.yaml',
    #             cache=False,
    #             imgsz=640,
    #             epochs=200,
    #             batch=8,
    #             close_mosaic=0,
    #             workers=8,
    #             # device='0',
    #             optimizer='SGD', # using SGD
    #             # patience=0, # set 0 to close earlystop.
    #             # resume=True,
    #             # amp=False, # close amp
    #             # fraction=0.2,
    #             project='runs/train',
    #             name='data1-v11m',
    #             )
    model = YOLO('runs/train/data_voc2007-v10n/weights/best.pt')
    model.val(data='data/data_voc2007.yaml',
              split='train',
              imgsz=640,
              batch=8,
              # iou=0.7,
              # rect=False,
              # save_json=True, # if you need to cal coco metrice
              project='runs/test',
              name='exp',
              )
    model.val(data='data/data_voc2007.yaml',
              split='val',
              imgsz=640,
              batch=8,
              # iou=0.7,
              # rect=False,
              # save_json=True, # if you need to cal coco metrice
              project='runs/test',
              name='exp',
              )
    model.val(data='data/data_voc2007.yaml',
              split='test',
              imgsz=640,
              batch=8,
              # iou=0.7,
              # rect=False,
              # save_json=True, # if you need to cal coco metrice
              project='runs/test',
              name='exp',
              )

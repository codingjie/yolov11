import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo11n-pose.pt")
    model.track(source=r'd91ac3ecdda9844f4d92bd1471d564f2.mp4',
                imgsz=640,
                project='runs/track',
                name='exp',
                save=True,
                show=True,
                show_conf=True,
                show_boxes=False,
                show_labels=False
                )

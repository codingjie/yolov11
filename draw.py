import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Read the CSV files
df_old = pd.read_csv('/mnt/SPC/yolo11-main/runs/train/data_voc2007-v11n/results.csv')
df_new = pd.read_csv('/mnt/SPC/yolo11-main/results.csv')

# Extract required columns
epoch_old = df_old['epoch']
box_loss_old = df_old['train/box_loss']
cls_loss_old = df_old['train/cls_loss']
dfl_loss_old = df_old['train/dfl_loss']
map50_old = df_old['metrics/mAP50(B)']

epoch_new = df_new['epoch']
box_loss_new = df_new['train/box_loss']
cls_loss_new = df_new['train/cls_loss']
dfl_loss_new = df_new['train/dfl_loss']
map50_new = df_new['metrics/mAP50(B)']

# Compute total Loss for each model
total_loss_old = (box_loss_old + cls_loss_old + dfl_loss_old)*0.1
total_loss_new =( box_loss_new + cls_loss_new + dfl_loss_new)*0.1

# Plot Loss comparison
plt.figure(figsize=(10, 5))
plt.plot(epoch_old, total_loss_old, label='YOLOv11n', color='blue')
plt.plot(epoch_new, total_loss_new, label='MSSFN', color='red')
plt.xlabel('Epoch')
plt.ylabel('Loss')
# plt.title('Loss Comparison (Old vs New Model)')
plt.legend()
plt.grid(True)
plt.savefig('loss_comparison.png')
plt.close()

# Plot Precision comparison with Y-axis ticks from 0 to 1, interval 0.1
plt.figure(figsize=(10, 5))
plt.plot(epoch_old, map50_old, label='YOLOv11n', color='blue')
plt.plot(epoch_new, map50_new, label='MSSFN', color='red')
plt.xlabel('Epoch')
plt.ylabel('mAP50(B)')
#plt.title('Precision Comparison (Old vs New Model)')
plt.yticks(np.arange(0, 1.1, 0.1))  # Y-axis from 0 to 1, step 0.1
plt.legend()
plt.grid(True)
plt.savefig('precision_comparison.png')
plt.close()
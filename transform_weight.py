import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect.c2f_transfer import replace_c2f_with_c2f_v2, replace_c2f_v2_with_c2f

# 该代码用于 将 Ultralytics YOLO 模型中 C2f_v2 结构转换回 C2f 结构，验证转换前后输出一致性，并保存转换后的模型权重文件
if __name__ == '__main__':
    input = torch.randn((1, 3, 640, 640))

    # C2f_V2 -> C2f
    model_v2_weight_path = 'runs/train/exp/weights/best.pt'
    model = YOLO(model_v2_weight_path)
    model.model.eval()
    pre_res = model.model(input)[0]
    replace_c2f_v2_with_c2f(model.model)
    model.model.eval()
    after_res = model.model(input)[0]
    print(torch.mean(pre_res - after_res))
    torch.save({'model':model.model.half()}, f'{model_v2_weight_path[:model_v2_weight_path.rfind(".")]}_notv2.pt')

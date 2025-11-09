# from ultralytics import RTDETR
from ultralytics import YOLO

# 加载你训练好的 OBB 模型
model = YOLO("./runs/detect/train8/weights/best.pt")

# 验证模型，指定数据集配置文件
metrics = model.val(data="Phone.yaml")

# 获取常用评估指标
print(metrics.box.map)      # map50-95(B)
print(metrics.box.map50)    # map50(B)
print(metrics.box.map75)    # map75(B)
print(metrics.box.maps)     # 每个类别的 map50-95(B)
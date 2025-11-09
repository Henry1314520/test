# from ultralytics import RTDETR
# # Load a model
# model = RTDETR("detrobb.yaml")  # load a pretrained model (recommended for training)
# # model = YOLO("/hy-tmp/all_res/train_code/ultralytics/cfg/models/11/yolo11-obb.yaml")  
# # Train the model
# results = model.train(data="DOTAv1.5.yaml", epochs=100, imgsz=640, batch=2, val=False)



from ultralytics import RTDETR
 
if __name__ == '__main__':
    model = RTDETR('ultralytics/cfg/models/rt-detr/rtdetr-resnet50.yaml')
    model.train(
                data='Phone.yaml',
                imgsz=640,
                epochs=400,
                batch=16,
                workers=8,
                device="0",
                optimizer='SGD',
                fraction=1,  # 只用50%的数据子集
                
            )

#nohup python -u train-detr.py >train_logs/rtdetr-res50_b16.log 2>&1 &
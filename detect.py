# -*- coding: utf-8 -*-

from ultralytics import YOLO

if __name__ == '__main__':

    # Load a model

    


    
    model = YOLO(model=r'runs/detect/train14/weights/best.pt')  
    model.predict(source=r'Phone/test/images',
                  save=True,
                  show=True,
                  device='0',
                  )
    model = YOLO(model=r'runs/detect/train14/weights/best.pt')  
    model.predict(source=r'Phone/val/images',
                  save=True,
                  show=True,
                  device='0',
                  )


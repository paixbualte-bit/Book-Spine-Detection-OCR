from ultralytics import YOLO
from roboflow import Roboflow
import os

# 1. Load a pre-trained model (yolov8n.pt is the smallest, fastest one)
model = YOLO('yolov8n.pt')

# 2. THIS IS YOUR ROBOFLOW CODE:
#    It will download your dataset and tell the script where to find it.
rf = Roboflow(api_key="FfBEBwQuPOekfMmU599Q")
project = rf.workspace("cnu-hmlab-syko-and-ash").project("book-spine-dataset-library")
version = project.version(3)
dataset = version.download("yolov8")

# 3. Train the model
#    The 'if __name__ == '__main__':' part is important for Windows
if __name__ == '__main__':
    results = model.train(
        # This 'data' line now uses your 'dataset.location'
        data=os.path.join(dataset.location, 'data.yaml'), 
        epochs=50,      # You can start with 100 epochs
        imgsz=640,       # Image size
        batch=8          # Adjust based on your computer's memory
    )
    
    print("-------------------------------------------------")
    print("Training complete!")
    print("Your trained model is saved at: 'runs/detect/train/weights/best.pt'")
    print("-------------------------------------------------")
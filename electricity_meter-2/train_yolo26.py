from ultralytics import YOLO

# Initialize the actual latest lightweight model (YOLO11 Nano)
# It will automatically download the ~5MB yolo11n.pt weights file
model = YOLO('yolo26n.pt') 

# Train using the dataset you exported from Roboflow (in YOLOv8 format)
results = model.train(
    data='data.yaml', 
    epochs=100,      
    imgsz=640,       
    batch=8,         
    device='cpu'     
)

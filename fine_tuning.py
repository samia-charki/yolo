from ultralytics import YOLO

# 🔹 تحميل الموديل pre-trained YOLOv8l
model = YOLO("weights/yolov8l.pt")

# 🔹 Fine-Tuning مع حماية ضد overfitting
model.train(
    data=r"C:\Users\HP PRO\PycharmProjects\test\yolo\data.yaml",  # path ديال data.yaml
    epochs=30,              # عدد epochs
    imgsz=640,              # حجم الصور
    batch=4,                # batch size (عدليه حسب RAM/GPU)
    freeze=[],       # تثبيت الطبقات الأولى (backbone) باش نستغلو المعرفة القديمة
    augment=True,           # تفعيل Data Augmentation (mosaic, flip, hsv...)
    patience=15,            # early stopping إذا loss ما تحسنش
    device="cpu",               # GPU=0 / CPU="cpu"
    workers=2,              # عدد الworkers
    name="fruitveg_finetune" # الاسم ديال training run
)
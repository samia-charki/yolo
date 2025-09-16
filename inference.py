import cv2
from ultralytics import YOLO

# 🔹 الموديلات
coco_model = YOLO("weights/yolov8l.pt")  # COCO (فيه banana, apple, orange, broccoli, carrot...)
custom_model = YOLO(r"weights/best.pt")  # الموديل ديالك

# 🔹 Dictionary ديال السعرات الحرارية لكل صنف (per 100g تقريباً)
CALORIES = {
    "apple": 52, "banana": 96, "beans": 31, "beetroot": 43, "cabbage": 25,
    "capsicum": 31, "carrot": 41, "cauliflower": 25, "corn": 86, "cucumber": 16,
    "eggplant": 25, "garlic": 149, "ginger": 80, "grape": 69, "jalapeno": 29,
    "kiwi": 61, "lemon": 29, "lettuce": 15, "onion": 40, "pear": 57,
    "pineapple": 50, "potato": 77, "spinach": 23, "tomato": 18, "turnip": 28,
    "orange": 47, "broccoli": 34
}

# 🔹 classes من COCO اللي بغينا نحتافضو بهم
COCO_FRUITS = ['banana', 'apple', 'orange', 'broccoli', 'carrot']

# 🔹 classes من dataset ديالك
MY_CLASSES = ['tomato', 'potato', 'capsicum', 'cucumber', 'spinach', 'beans',
              'beetroot', 'cabbage', 'cauliflower', 'corn', 'eggplant', 'garlic',
              'ginger', 'kiwi', 'lemon', 'onion', 'pineapple', 'lettuce']

# 🔹 list النهائية ديال classes المسموح بها
ALLOWED_CLASSES = COCO_FRUITS + MY_CLASSES

# 🔹 فتح الكاميرا
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

CONFIDENCE = 0.3

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔹 inference بجوج الموديلات
    results_coco = coco_model(frame, conf=CONFIDENCE, show=False)
    results_custom = custom_model(frame, conf=CONFIDENCE, show=False)

    annotated_frame = frame.copy()
    counts = {}

    # 🔹 دمج detections ديال coco + custom
    for res in [results_coco[0], results_custom[0]]:
        for box in res.boxes:
            cls_id = int(box.cls[0])
            cls_name = res.names[cls_id]

            if cls_name not in ALLOWED_CLASSES:
                continue

            # تحديث عدد القطع
            counts[cls_name] = counts.get(cls_name, 0) + 1

            # رسم box + label
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            cv2.rectangle(annotated_frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0,255,0), 2)
            cv2.putText(annotated_frame, cls_name, (xyxy[0], xyxy[1]-5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # 🔹 عرض counts + calories
    y0 = 30
    total_cal = 0
    for cls_name, count in counts.items():
        cal = CALORIES.get(cls_name, 0)
        total_cal += cal * count
        text = f"{cls_name}: {count} pcs, ~{cal} cal/100g"
        cv2.putText(annotated_frame, text, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        y0 += 30

    # 🔹 عرض total calories
    cv2.putText(annotated_frame, f"Total ~{total_cal} cal/100g", (10, y0+10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.imshow("YOLOv8 Fruits+Veg + Calories", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
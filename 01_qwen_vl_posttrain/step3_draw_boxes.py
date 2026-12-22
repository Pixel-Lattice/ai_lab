import cv2
import numpy as np

img = np.full((400, 400, 3), 255, dtype=np.uint8)

gt = [80, 80, 240, 240]
pred = [110, 100, 270, 260]

x1, y1 = max(gt[0], pred[0]), max(gt[1], pred[1])
x2, y2 = min(gt[2], pred[2]), min(gt[3], pred[3])
inter = max(0, x2 - x1) * max(0, y2 - y1)
union = (gt[2] - gt[0]) * (gt[3] - gt[1]) + (pred[2] - pred[0]) * (pred[3] - pred[1]) - inter
iou = inter / union

cv2.rectangle(img, (gt[0], gt[1]), (gt[2],gt[3]), (0, 255, 0), 3)
cv2.rectangle(img, (pred[0], pred[1]), (pred[2],pred[3]), (0, 0, 255), 3)

cv2.putText(img, "GT (Green)", (gt[0], gt[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 180, 0), 2)
cv2.putText(img, "Pred (Red)", (pred[0], pred[3] + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
cv2.putText(img, f"IoU = {iou:.2f}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

save_path = "01_qwen_vl_posttrain/demo_boxes.png"
cv2.imwrite(save_path, img)
print(f"画好啦！IoU = {iou:.2f}，图片已保存到: {save_path}")
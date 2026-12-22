gt = [0, 0, 10, 10]
pred = [5, 0, 15, 10]

x1 = max(gt[0], pred[0])
y1 = max(gt[1], pred[1])
x2 = min(gt[2], pred[2])
y2 = min(gt[3], pred[3])

inter = max(0, x2 - x1) * max(0, y2 - y1)

area_gt = (gt[2] - gt[0]) * (gt[3] - gt[1])
area_pred = (pred[2] - pred[0]) * (pred[3] - pred[1])
union = area_gt + area_pred - inter

iou = inter / union

print("重叠面积:", inter)
print("总面积:", union)
print("IoU 得分:", round(iou, 2))
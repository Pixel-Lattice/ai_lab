def compute_iou(gt, pred):
    x1 = max(gt[0], pred[0])
    y1 = max(gt[1], pred[1])
    x2 = min(gt[2], pred[2])
    y2 = min(gt[3], pred[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_gt = (gt[2] - gt[0]) * (gt[3] - gt[1])
    area_pred = (pred[2] - pred[0]) * (pred[3] - pred[1])
    union = area_gt + area_pred - inter

    if union == 0:
        return 0.0
    return inter / union

gt_box = [0, 0, 10, 10]
test_cases = [
    ("第1题-几乎重合", [1, 0, 11, 10]),
    ("第2题-偏了一半", [5, 0, 15, 10]),
    ("第3题-完全跑偏", [20, 20, 30, 30]),
]

passed = 0
for name, pred_box in test_cases:
    score = compute_iou(gt_box, pred_box)
    status = "通过" if score >= 0.5 else "未通过"
    if score >= 0.5:
        passed = passed + 1
    print(f"{name} -> IoU = {score:.2f} ({status})")

acc = passed / len(test_cases) * 100
print(f"总计通过 {passed}/{len(test_cases)} 题, Acc@0.5 = {acc:.1f}%")
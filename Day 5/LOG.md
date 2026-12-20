## Day 5

### What I Learned Today
- Properly splitting data into a **training set** (used to learn `w` and `b`) and an unseen **test set** (used to measure real-world performance without data leakage).
- Evaluating a binary classification model using **Accuracy** and a **Confusion Matrix** (`TP`, `TN`, `FP`, `FN`).
- Understanding the difference between **True Positives (TP)**, **True Negatives (TN)**, **False Positives (FP)**, and **False Negatives (FN)**.
- Fixing loop-scope indentation so evaluation metrics print once after checking every test example instead of inside the loop.

### Full Code Snippet

```python
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

train_hours = [1, 2, 3, 4, 5, 6]
train_passed = [0, 0, 0, 1, 1, 1]

test_hours = [1.5, 2.5, 3.8, 5.5]
test_passed = [0, 0, 1, 1]

w, b, lr = 0.0, 0.0, 0.1
n = len(train_hours)

for epoch in range(2000):
    w_grad_sum, b_grad_sum = 0, 0
    for i in range(n):
        pred = sigmoid((w * train_hours[i]) + b)
        diff = pred - train_passed[i]
        b_grad_sum += diff
        w_grad_sum += diff * train_hours[i]

    b = b - lr * (b_grad_sum / n)
    w = w - lr * (w_grad_sum / n)

tp = tn = fp = fn = 0

for i in range(len(test_hours)):
    prob = sigmoid((w * test_hours[i]) + b)
    pred_class = 1 if prob >= 0.5 else 0
    actual = test_passed[i]

    if pred_class == 1 and actual == 1:
        tp += 1
    elif pred_class == 0 and actual == 0:
        tn += 1
    elif pred_class == 1 and actual == 0:
        fp += 1
    else:
        fn += 1

accuracy = ((tp + tn) / len(test_hours)) * 100
print(f"Accuracy: {accuracy:.1f}%  TP: {tp}  TN: {tn}  FP: {fp}  FN: {fn}")
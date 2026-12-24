## Day 6

### What I Learned Today
- Moving beyond basic **Accuracy** to understand why it can be misleading on tricky or imbalanced datasets.
- Implementing **Binary Cross-Entropy (Log Loss)** from scratch to heavily penalize confident wrong predictions, using an `eps` clamp (`1e-15`) to prevent `math.log(0)` errors.
- Calculating **Precision** (when the model predicts Pass, how often it is right), **Recall** (out of all real Passes, how many it caught), and **F1-Score** (the harmonic balance between Precision and Recall).
- Testing the trained Logistic Regression model on a trickier held-out test set where borderline cases (`3.2` hours passed, `3.7` hours failed) produce real **False Positives (`FP`)** and **False Negatives (`FN`)**.

### Full Code Snippet

```python
import math

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

train_hours = [1, 2, 3, 4, 5, 6]
train_passed = [0, 0, 0, 1, 1, 1]

test_hours = [1.5, 2.5, 3.2, 3.7, 4.5, 5.5]
test_passed = [0, 0, 1, 0, 1, 1]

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
loss_sum = 0.0
eps = 1e-15

for i in range(len(test_hours)):
    prob = sigmoid((w * test_hours[i]) + b)
    p = max(eps, min(1 - eps, prob))
    actual = test_passed[i]

    loss_sum += -(actual * math.log(p) + (1 - actual) * math.log(1 - p))

    pred_class = 1 if prob >= 0.5 else 0
    if pred_class == 1 and actual == 1:
        tp += 1
    elif pred_class == 0 and actual == 0:
        tn += 1
    elif pred_class == 1 and actual == 0:
        fp += 1
    else:
        fn += 1

log_loss = loss_sum / len(test_hours)
accuracy = ((tp + tn) / len(test_hours)) * 100
precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

print("Log Loss:", log_loss)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)
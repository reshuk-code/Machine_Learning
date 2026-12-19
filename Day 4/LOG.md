## Day 4

### What I Learned Today
- Transitioning from **Regression** (predicting continuous numbers) to **Classification** (predicting binary Yes/No outcomes: `1` or `0`).
- Understanding **Logistic Regression** using the study-hours vs. pass/fail dataset (`hours` and `passed`).
- Learning how the **Sigmoid function** ($\sigma(z) = \frac{1}{1 + e^{-z}}$) squashes any raw number into a probability between `0` and `1` (0% to 100%).
- Using a **decision boundary** (`0.5` / 50%) to turn a probability into a final class prediction (`1` = Pass, `0` = Fail).
- Applying the exact same **Gradient Descent** update pattern (`b_grad_sum += diff`, `w_grad_sum += diff * hours[i]`) to optimize weights for classification.

### Full Code Snippet

```python
import math

hours = [1, 2, 3, 4, 5, 6]
passed = [0, 0, 0, 1, 1, 1]  # 0 = Fail, 1 = Pass

w = 0.0
b = 0.0
lr = 0.1
n = len(hours)

def sigmoid(z):
    return 1 / (1 + math.exp(-z))

for epoch in range(2000):
    w_grad_sum = 0
    b_grad_sum = 0

    for i in range(n):
        z = (w * hours[i]) + b
        pred = sigmoid(z)
        diff = pred - passed[i]

        b_grad_sum += diff
        w_grad_sum += diff * hours[i]

    b = b - (lr * (b_grad_sum / n))
    w = w - (lr * (w_grad_sum / n))

prob = sigmoid(w * 3.5 + b)
print(f"Chance of passing: {prob * 100:.1f}%")
print("Prediction:", 1 if prob >= 0.5 else 0)
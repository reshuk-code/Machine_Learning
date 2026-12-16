## Day 3

### What I Learned Today
- Upgrading from Simple Linear Regression to **Multiple Linear Regression** ($y = w_1 x_1 + w_2 x_2 + b$) using multiple input features (`plates` and `km`).
- Modeling a real-world food delivery bill where $w_1$ represents **price per plate**, $w_2$ represents **delivery fee per km**, and $b$ represents the **base packaging fee**.
- Computing separate gradients (`w1_grad_sum`, `w2_grad_sum`, `b_grad_sum`) so each feature's weight updates independently based on its own contribution to the error.
- Catching and fixing loop-scope indentation bugs so parameter updates run inside every training epoch.

### Full Code Snippet

```python
plates = [1, 2, 3, 4]
km = [1, 3, 2, 4]

bill = [190, 380, 510, 720]

w1 = 0.0
w2 = 0.0
b = 0.0
lr = 0.01
n = len(bill)

for epoch in range(2000):
    w1_grad_sum = 0
    w2_grad_sum = 0
    b_grad_sum = 0

    for i in range(n):
        pred = (w1 * plates[i]) + (w2 * km[i]) + b
        diff = pred - bill[i]

        b_grad_sum = b_grad_sum + diff
        w1_grad_sum = w1_grad_sum + (diff * plates[i])
        w2_grad_sum = w2_grad_sum + (diff * km[i])

    b = b - (lr * (b_grad_sum / n))
    w1 = w1 - (lr * (w1_grad_sum / n))
    w2 = w2 - (lr * (w2_grad_sum / n))

print(b, w1, w2)
## Day 2

### What I Learned Today
* Moving from a single ratio to **Simple Linear Regression** ($y = m \cdot x + b$) using `stop_signs` and `time_taken`.
* Understanding **Bias ($b$)** (baseline value when input is $0$) and **Slope ($m$)** (rate of change per stop sign).
* Understanding **MSE (Mean Squared Error)** loss and why squaring errors penalizes large mistakes.
* Implementing **Gradient Descent** from scratch to automatically optimize $m$ and $b$ over multiple epochs using a **learning rate (`lr`)**.

### Full Code Snippet

    stop_signs = [1, 2, 3, 4]
    time_taken = [15, 25, 45, 60]

    m = 0.0
    b = 0.0
    lr = 0.01
    n = len(stop_signs)

    for epoch in range(1000):
        m_grade_sum = 0
        b_grade_sum = 0

        for i in range(n):
            prediction = (m * stop_signs[i]) + b
            difference = prediction - time_taken[i]

            b_grade_sum = b_grade_sum + difference
            m_grade_sum = m_grade_sum + (difference * stop_signs[i])

        avg_b_grade = b_grade_sum / n
        avg_m_grade = m_grade_sum / n

        b = b - (lr * avg_b_grade)
        m = m - (lr * avg_m_grade)

    print("Final b:", b, "Final m:", m)

### Line-by-Line Explanation

#### 1. Training Data & Initial Parameters

    stop_signs = [1, 2, 3, 4]
    time_taken = [15, 25, 45, 60]

    m = 0.0
    b = 0.0
    lr = 0.01
    n = len(stop_signs)

* `stop_signs` is our input feature ($x$) and `time_taken` is our target output ($y$).
* `m` (slope) and `b` (bias/intercept) start at `0.0` as our blind initial guess.
* `lr = 0.01` is the **learning rate**, controlling how big of a step the model takes when updating `m` and `b`.
* `n` stores the number of training examples (`4`).

#### 2. Training Loop (Epochs) & Blame Counters

    for epoch in range(1000):
        m_grade_sum = 0
        b_grade_sum = 0

* Repeats the learning process `1,000` times (`epoch`).
* Resets `m_grade_sum` and `b_grade_sum` to `0` at the start of every round so we can accumulate fresh gradients across all data points.

#### 3. Predict & Measure Signed Error (`difference`)

        for i in range(n):
            prediction = (m * stop_signs[i]) + b
            difference = prediction - time_taken[i]

* Uses the line formula $y = m \cdot x + b$ to predict `time_taken` for each route.
* Subtracts the actual `time_taken[i]` from `prediction`. Keeping the `+` or `-` sign tells the model which direction to adjust.

#### 4. Accumulate Gradients (Assign Blame)

            b_grade_sum = b_grade_sum + difference
            m_grade_sum = m_grade_sum + (difference * stop_signs[i])

* Adds `difference` to `b_grade_sum` because `b` shifts every prediction equally.
* Adds `difference * stop_signs[i]` to `m_grade_sum` because `m` is multiplied by `stop_signs[i]`, meaning routes with more stop signs magnify mistakes in `m`.

#### 5. Average Gradients & Update `b` and `m`

        avg_b_grade = b_grade_sum / n
        avg_m_grade = m_grade_sum / n

        b = b - (lr * avg_b_grade)
        m = m - (lr * avg_m_grade)

* Runs **after** the inner loop finishes summing all `4` routes
# My Machine Learning Logbook

## Day 1

### What I Learned Today
- Working with training data (`hours` and `marks`).
- Calculating ratios and averages to find a basic weight.
- Making predictions on new inputs.
- Measuring prediction error.
- Understanding **MAE (Mean Absolute Error)**.

---

### Full Code Snippet

```python
hours = [1, 2, 3, 4]
marks = [15, 25, 45, 60]
errors = []

hours.append(5)
marks.append(90)

ratios = []
for i in range(len(hours)):
    ratio = marks[i] / hours[i]
    ratios.append(ratio)

average = sum(ratios) / len(ratios)
new_hours = 5
prediction = new_hours * average
actual_mark = 90
error = actual_mark - prediction

for i in range(len(hours)):
    prediction = hours[i] * average
    error = abs(marks[i] - prediction)
    errors.append(error)

err_avg = sum(errors) / len(errors)
print(err_avg)
```

---

### Line-by-Line Explanation

#### 1. Declaration of Training Data (`hours` and `marks`)
```python
hours = [1, 2, 3, 4]
marks = [15, 25, 45, 60]
```
- `hours` is the input feature list and `marks` is the target output list.

#### 2. Create an Empty List to Store Errors
```python
errors = []
```
- Initializes an empty list where we will store the absolute error for each data point later.

#### 3. Add New Values Using `.append()`
```python
hours.append(5)
marks.append(90)
```
- `.append(value)` adds a new item to the end of an existing list in place without having to rewrite the whole list.
- Here, we add `5` to `hours` and `90` to `marks`.

#### 4. Create an Empty List for Ratios
```python
ratios = []
```
- Initializes an empty list to store the marks-per-hour ratio for each student.

#### 5. Calculate Marks-per-Hour Ratio for Each Data Point
```python
for i in range(len(hours)):
    ratio = marks[i] / hours[i]
    ratios.append(ratio)
```
- Loops through every index `i` in `hours`.
- Divides `marks[i]` by `hours[i]` to find how many marks were earned per hour of study, then stores the result in `ratios`.

#### 6. Find the Average Ratio (Our Model's Weight)
```python
average = sum(ratios) / len(ratios)
```
- Adds all values in `ratios` using `sum()` and divides by the total count (`len()`).
- This `average` acts as our simple model's weight ($w$) to predict future marks.

#### 7. Make a Single Prediction and Check Its Raw Error
```python
new_hours = 5
prediction = new_hours * average
actual_mark = 90
error = actual_mark - prediction
```
- Predicts the score for `5` hours of study by multiplying `new_hours * average`.
- Compares the `actual_mark` (`90`) against our `prediction` to see how far off the guess was.

#### 8. Calculate Absolute Errors Across All Data Points
```python
for i in range(len(hours)):
    prediction = hours[i] * average
    error = abs(marks[i] - prediction)
    errors.append(error)
```
- Loops through every item in the dataset and calculates the model's `prediction`.
- Uses `abs()` (absolute value) so negative and positive errors are both treated as positive distances, preventing them from canceling each other out.
- Appends each error to the `errors` list.

#### 9. Calculate and Print Mean Absolute Error (MAE)
```python
err_avg = sum(errors) / len(errors)
print(err_avg)
```
- Averages all values in `errors` to produce the **Mean Absolute Error (MAE)**—a single number showing how many marks off our model is on average.
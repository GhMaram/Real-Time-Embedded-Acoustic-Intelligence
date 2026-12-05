from sklearn.tree import DecisionTreeClassifier

# Training data: example movement intensity
X = [[0.1], [0.2], [0.3],
     [1.2], [1.5], [1.8],
     [3.5], [4.0], [4.5]]

# Correct activities for each example
y = ["Sitting", "Sitting", "Sitting",
     "Walking", "Walking", "Walking",
     "Running", "Running", "Running"]

# Create the ML model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X, y)

# Predict new activities
test_data = [[0.25], [1.6], [4.2]]

predictions = model.predict(test_data)

for value, activity in zip(test_data, predictions):
    print(f"Movement: {value[0]} -> {activity}")
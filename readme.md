# KNN on the Iris Dataset

## What it does

In this project, I explore the Iris dataset and classify flowers into 3 classes: Setosa, Versicolor and Virginica. The model uses the length and width of the petals and sepals to decide which class a flower belongs to.

## How I did it

To classify a new flower, KNN measures the distance between it and the flowers in the training set. The K nearest flowers then vote, and the species with the most votes wins.

I started with an 80:20 split and K = 3. I used 5-fold cross-validation on the training data to compare odd values of K from 1 to 19, and plotted the average scores. I later changed to a stratified split, so the training and test sets have the same proportion of each species.

For evaluation, I used accuracy, precision, recall, a classification report and a confusion matrix, displayed as a heatmap.

## Results

These results are from the original (non-stratified) 80:20 split:

- Best K value: 3
- Cross-validation score: approximately 95.8%
- Test accuracy: 100% (30 out of 30 test flowers)

With the stratified split, K = 5 and K = 7 performed best. This shows that the best K can change with the split, and a single small test set can't guarantee the same accuracy every time.

## How to run it

1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Install the libraries: `pip install -r requirements.txt`
4. Run the code: `python Iris.py`

On a Mac, you may need `pip3` and `python3`.

## Try your own flower

Enter the sepal and petal length and width in cm, and the model predicts the species. Close any graph window if the program is waiting on it.

## What's next

I will try Support Vector Machine (SVM) and Decision Tree on the same Iris dataset and compare their performance with KNN.
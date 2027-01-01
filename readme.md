# KNN on the Iris dataset

## What it does
In this project, I explore the Iris data and classify flowers into 3 classes: setosa, versicolor and virginica. The model uses the length and width of the petals and sepals to decide which class a flower belongs to.

## How I did it
To classify a new flower, KNN measures the distance from it to each flower in the training set. The K nearest flowers then vote, and the species with the most votes wins.

I used an 80:20 split to train and test my model. For evaluation I used accuracy,precision and a confusion matrix, shown as a heatmap because it is easier to read.

## Results
With K = 3 and no standardisation, the model classified all 30 test flowers correctly (100% accuracy). This is a single small test set, so I don't expect it to always score 100%.

## How to run it
1. Download or clone this repository.
2. Open a terminal in the project folder.
3. Install the libraries: `pip install -r requirements.txt`
4. Run the code: `python Iris.py`

On a Mac, you may need `pip3` and `python3`.

## What's next
I will test more values of K using cross-validation to find the best one. After that, I will try SVM and a decision tree on the same dataset.
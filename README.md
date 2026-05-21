# Book-recommender-pipeline
This project implements a complete data science pipeline for analysing book ratings and building a recommendation system. It combines data cleaning, statistical analysis, feature engineering, similarity modelling, and machine learning to generate insights and personalised recommendations.

Book Recommendation & Data Analysis Project

# Overview

This project looks at book rating data and builds a simple recommendation system using Python. The main focus was understanding how to take raw data, clean it properly, explore it, and then use it to build something useful like a recommender.

It covers the full workflow from data processing through to modelling, rather than just focusing on one part.

## What the project does
- Merges book data with user ratings
- Cleans and prepares the dataset for analysis
- Analyses rating trends and reliability
- Builds a content-based recommendation system
- Compares two different recommendation approaches
- Trains a simple model to predict whether a user would like a book
- Data preparation

I started by loading two datasets:

- book metadata (titles, authors, genres, etc.)
- user ratings

These were merged using bookId so that each rating is linked to the correct book.

Missing values in categorical columns were filled with "Unknown" instead of dropping rows. This keeps the dataset size intact and avoids losing useful data.

## Analysis

For each book, I calculated:

- average rating
- number of ratings

I also added a simple reliability check:

books with at least 20 ratings are marked as “Reliable”

To go a bit further, I used bootstrap sampling to estimate a 95% confidence interval for the mean rating. This helps show how stable the average rating actually is.

I plotted rating count vs average rating, but in this dataset every book had roughly the same number of ratings, so there wasn’t much relationship to analyse.

Feature engineering

To build recommendations, I needed to convert text into something numerical.

I combined:

- Title
- Author
- Genre
- SubGenre
- Publisher

into a single string per book, then used CountVectorizer to turn that into vectors.

This allows books to be compared based on shared words and features.

## Recommendation system

I implemented two approaches:

1. Vector Space Model
Uses cosine similarity directly on the vectors
Returns the most similar books to a given title
2. KNN (Nearest Neighbours)
Uses NearestNeighbors from sklearn
Finds the closest books based on cosine distance

Both methods gave very similar results since they use the same underlying feature representation.

# Evaluation

Instead of just printing results, I added a couple of simple evaluation ideas:

### Coverage

Measures how many unique books the system recommends overall Personalisation
Checks whether different inputs lead to different recommendations

The system performs reasonably well here, different books lead to different types of recommendations, which is what you want.

### Predictive model

I also trained a small neural network to predict whether a user would “like” a book.

Ratings ≥ 3.6 → Like
Ratings < 3.6 → Dislike

The model gets high accuracy, but this is expected because the label is directly based on the rating. In a real system, you wouldn’t do it this way, this was mainly to demonstrate the workflow.

### Limitations
- All books have similar rating counts, so some analysis isn’t very meaningful
- The recommendation system relies only on content (no user behaviour)
- Similarity scores are often identical due to sparse features
- The neural network setup isn’t realistic (data leakage)


## Tools used
- Python
- Pandas / NumPy
- Matplotlib
- Scikit-learn
- TensorFlow (Keras)


## How to run

Install dependencies:
```bash
pip install pandas numpy matplotlib scikit-learn tensorflow
```

Then run the script:
``` bash
python your_script.py
```
Make sure these files are in the same directory:

- books_new.csv
- ratings.csv

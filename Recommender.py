import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors


###Q1#### Load, merge, inspect and clean data

books = pd.read_csv('books_new.csv')
ratings = pd.read_csv('ratings.csv')

#inner joined the data from the common column BookId so only books in ratings are kept
merged_df = pd.merge(books, ratings, how='inner', on="bookId")

#format check (rows(SAMPLES), columns(CATEGORIES))
print(f"books: {books.shape}  |  ratings: {ratings.shape}") # checking shape of data before merge
print(f"Merged shape:  {merged_df.shape}") # shape after merge

#Identify column types
num_cols = merged_df.select_dtypes(include=["int64", "float64"]).columns.tolist() # gets all numerical columns
cat_cols = merged_df.select_dtypes(include=["object"]).columns.tolist() # gets all categorical columns like strings
print(f"Numerical columns:  {num_cols}")
print(f"Categorical columns:  {cat_cols}")

#indentifying missing values
print(f"\nMissing values before treating:\n {(merged_df.isnull().sum())}")

#treating them (category -> unknown) instead of deleting them
for col in cat_cols:
	merged_df[col] = merged_df[col].fillna("Unknown") # in contrast to dropna which lead to more missing values

#ensures there are more missing values left
print(f"\nMissing values After treating:\n {(merged_df.isnull().sum())}")

#summaryv stats
merged_df.info()
print(merged_df.describe(include="all"))



###Q2### Average ratings, Top 10, Bootstrap confidence interval

#calculate AVERAGE RATING for each book and group by ID and title
# used method to aggregate mean & count of ratings
book_ratings = (
	merged_df.groupby(["bookId", "Title"])["rating"]
	.agg(avg_rating="mean", rating_count="count") # Included extra column for count (Used in Q3 for reccomender enginer)
	.reset_index())

#threshold of 20 ratings for significance measure
threshold = 20
book_ratings["significance"] = np.where(book_ratings["rating_count"] >= threshold,"Reliable", "Not Reliable")

#show TOP 10 average ratings
top10 = book_ratings.sort_values(by="avg_rating", ascending=False).head(10)
print(f"\nTop 10 ratings:\n{top10}")

#Bootstrap 95% CONFIDENCE INTERVAL for mean ratings
rate_data = merged_df["rating"].values 	  #taking only the ratings column
bootstrap_samples = 1000    #Take 1000 samples of size 100 (with replacement)
sample_size = 100

bootstrap_means = []

for _ in range(bootstrap_samples):
	sample = np.random.choice(rate_data, size=sample_size, replace=True)
	bootstrap_means.append(np.mean(sample))

confidence_interval = np.percentile(bootstrap_means, [2.5, 97.5])   #compute the 95% confidence interval
print(f"\nBootstrap 95% CI for mean rating: [{confidence_interval[0]:.3f}, {confidence_interval[1]:.3f}]")  #mean lies around 3.60-4.10

###Q3### Rating count vs Average rating, significance
#Included extra rating_count in book_ratings
#scatter graph to show the relationship between average rating and count
plt.figure(figsize=(10,5))
plt.scatter(book_ratings["rating_count"], book_ratings["avg_rating"], alpha=0.5) # scatter plots with a bit of gradient to visualise higher volume
plt.axvline(x=threshold, color="red", linestyle="--", label=f"Threshold: {threshold}") #line for count threshold
plt.xlabel("Rating Count")
plt.ylabel("Average Rating")
plt.title("Average Rating vs Rating Count")
plt.legend()
plt.savefig('avg_rating_vs_count.png', dpi=150)
plt.show()

#COMMENT ON RELATIONSHIP
# The dataset and graph shows there are exactly 100 reviews per book, so rating_count will be constant across books, as shown in the scatter plot
# above. No relationship between rating count and average rating can be observed. In a dataset with more variation rating_count, the threshold of 20
# will filter out unreliable averages based on the lack of reviews

####Q4### Binary like, combines features, cosine similarity matrix

features = ["Title", "Author", "Genre", "SubGenre", "Publisher"] # list of features

#(a.b) User Preference rating column like
merged_df["like"] = np.where(merged_df["rating"] >= 3.6, 1, -1) #convert rating if rating is greather than or equal to 3.6
print(merged_df[["rating", "like"]].head())

#(a) Book features used to find similarity
#merged dataset has multiple rows for each book, dropped duplcates and reset index to number rows correctly
book_features = (
merged_df[['bookId'] + features]
.drop_duplicates(subset='bookId')
.reset_index(drop=True)
.copy()
)

#add column to combine features into a single string seperated by a space
book_features["combined_features"] = book_features[features].agg(" ".join, axis=1)

cv = CountVectorizer() # converts each string into a word frequency vector
count_matrix = cv.fit_transform(book_features["combined_features"])
cosine_sim = cosine_similarity(count_matrix)

#show shape of matrix and show
print(f"\nCount matrix shape : {count_matrix.shape}")
print(f"Cosine Similarity shape : {cosine_sim.shape}")
print(book_features[["Title", "combined_features"]].head())

#(b) Recommend books similar to orientalism

#find index of "orientalism" in book_features by matching title
orientalism_indx = book_features[book_features["Title"] == "Orientalism"].index[0]
orientalism_vector = count_matrix[orientalism_indx]

#single matrix-vector multiply give similarity of orientalism vs every book
scores = cosine_similarity(orientalism_vector, count_matrix).flatten() #get similarity value for orientalism vs other books as a 1D array
sim_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)# sort similarity from highest to lowest

sim_scores = [s for s in sim_scores if s[0] != orientalism_indx][:10] #remove first index because thats orientalism itself and has a simlarity of 1

#collect titles and scores
recommendations = []

for indx, score in sim_scores: #for each index and score
	title = book_features.iloc[indx]["Title"] #get the Title
	recommendations.append((title, score)) # add the title and simliarity score

#turn into dataframe and print
recommendations_df = pd.DataFrame(recommendations, columns=["Title", "Score"])
print(f"\nTop 10 recommendations: \n{recommendations_df}")

## PART 3 - Building up and to evaluate a recommender engine ##

# build KNN model outside function so it's not redone every time its called
knn_model = NearestNeighbors(metric='cosine', algorithm='auto', n_neighbors=11)  # finds nearest 11 neighbours using cosine similarity
knn_model.fit(count_matrix)

###Q1### Vector Space Method
#function that takes in a book and gives the 10 most similar books

def vec_space_method(book_title):
	"""
	EFFICIENCY JUSTIFICATION
	books are represented as a sparse matrix using countVectorizer as most books won't be similar to any given title
	to recommend similar books, the input book vector is compared with the matrix of all books features
	matrix all book vectors in one matrix-vector copmuyte rather than looping through them one by one
	this is more efficient because vectorised linear algebra operations are faster and work well with sparse data like this
	"""

	vec_matches = book_features[book_features["Title"].str.strip().str.lower() == book_title.strip().lower()]
	if vec_matches.empty:
		print(f" {book_title} not found in dataset.")
		return pd.DataFrame(columns=["Title", "Similarity"])

	book_index = vec_matches.index[0]

	#compare the input vector to the matrix of all books
	vec_scores = cosine_similarity(count_matrix[book_index], count_matrix).flatten()

	# Sort descending, exclude the input book itself, take top 10
	ranked = sorted(enumerate(vec_scores), key=lambda x: x[1], reverse=True)
	ranked = [r for r in ranked if r[0] != book_index][:10]

	return pd.DataFrame([(book_features.iloc[i]['Title'], s) for i, s in ranked],columns=['Title', 'Similarity'])



###Q2### KNN Similarity

def knn_similarity(book_title):
	"""
	return 10 most similar books to book_title using the pre-made KNN model
	(cosine distance). Lower distance = Higher Similarity
	"""
	knn_matches = book_features[book_features["Title"].str.strip().str.lower() == book_title.strip().lower()]
	if knn_matches.empty:
		print(f"{book_title} not found in dataset.")
		return pd.DataFrame(columns=["Title", "Similarity"])

	book_index = knn_matches.index[0]

	distances, indices = knn_model.kneighbors(count_matrix[book_index], n_neighbors=11) #get nearest neighbours of that index, book itself is always neighbour 0

	results = [
	(book_features.iloc[indices[0][i]]['Title'], distances[0][i])
	for i in range(1, 11)
	]
	return pd.DataFrame(results, columns=['Title', 'Distance'])



#### Q3 Evaluation - coverage and personalisation
test_books = [
    "Fundamentals of Wavelets",
    "Orientalism",
    "How to Think Like Sherlock Holmes",
    "Data Scientists at Work"
]

vsm_results = {}
knn_results = {}

for book in test_books:
	vsm_results[book] = vec_space_method(book)
	knn_results[book] = knn_similarity(book)

	print(f"\nInput: '{book}' ")
	print("  Vector Space Method:")
	print(vsm_results[book].to_string(index=False))
	print("  KNN Similarity:")
	print(knn_results[book].to_string(index=False))


def compute_coverage(results_dict, total_books):

	"""
	Coverage = unique titles recommended across all queries / total books.
	A higher ratio means the system surfaces a broader range of the catalogue.
	"""

	all_titles = set()
	for df in results_dict.values():
		all_titles.update(df.iloc[:, 0].tolist())  # first column is always Title
	return len(all_titles) / total_books

total_books = len(book_features)
vsm_coverage = compute_coverage(vsm_results, total_books)
knn_coverage = compute_coverage(knn_results, total_books)

print(f"\nCoverage — VSM : {vsm_coverage:.2%}  |  KNN : {knn_coverage:.2%}")

# COVERAGE EVALUATION
# The recommender systems suggest books from multiple areas of the dataset.
# For example 'Fundamentals of Wavelets' returns signal processing and computer vision books and
# 'Orientalism' returns history and political literature books.
# recommendations focus on subject areas of books rather than
# repeating the same titles for each query, the system demonstrates good coverage.

# PERSONALISATION EVALUATION
# The recommendations vary depending on the input book, showing that the system
# adapts to different user preferences.
# For example 'Fundamentals of Wavelets' returns recommendations related to signal processing and computer vision.
# 'Orientalism' returns recommendations focused on history and political books.
# Because different users receive different recommendation lists, the system
# demonstrates good personalisation. it adapts well to the user's input

# Both recommender systems produce similar results because they rely on the same
# feature representation generated by CountVectorizer and use cosine similarity.
# The Vector Space Method directly compares vectors with high similarity scores, while the KNN model finds
# nearest neighbours with the lowest cosine distance.

# Many cosine similarity values are identical (e.g., 0.3333) because the feature
# vectors generated by CountVectorizer are sparse and several books share similar
# keyword overlaps. This limits the granularity of similarity scores.

###Q4: predict like

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # stop tensorflow startup messages
from tf_keras.models import Sequential
from tf_keras.layers import Dense
from sklearn.model_selection import train_test_split


# use only rating as the feature since bookId, Height and user_id are not
# meaningful predictors - like is derived from rating so this is the signal
model_df = merged_df[['rating', 'like']].copy()
model_df['like'] = model_df['like'].replace(-1, 0)

X = model_df[['rating']].values
y = model_df['like'].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {len(X_train)} | Test samples: {len(X_test)}")

# build ANN - 3 layers as shown in Lab 8
ann_model = Sequential()
ann_model.add(Dense(10, input_dim=1, activation='relu')) # input
ann_model.add(Dense(6, activation='relu')) # hidden
ann_model.add(Dense(1, activation='sigmoid')) # output

ann_model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
ann_model.fit(X_train, y_train, epochs=50, batch_size=10, verbose=0)

_, accuracy = ann_model.evaluate(X_test, y_test, verbose=0)
print(f'Accuracy: {accuracy * 100:.2f}%')

# show predictions for first 5 test cases
predictions = ann_model.predict(X_test, verbose=0)
print("\nSample predictions (first 5 test cases):")
for i in range(5):
	predicted = 1 if predictions[i] > 0.5 else 0
	print(f'  Predicted: {predicted}  |  Actual: {y_test[i]}')

# ACCURACY DISCUSSION:
# The ANN learns to predict like/dislike from a book's rating.
# It achieves high accuracy because the like label is directly derived
# from rating (>= 3.6 = like). In a real system, individual user ratings
# would not be available in advance - only book attributes would be used.
# Predictions here are based on average rating as a proxy for user preference.


def predict_like(book_title):
	"""
    Predict whether a user would like a book given its title.
    Looks up the book's average rating and feeds it into the trained ANN.
    Returns 'Like' or 'Dislike'.
    """
	match = book_ratings[book_ratings["Title"] == book_title]
	if match.empty:
		return f"'{book_title}' not found in dataset."

	avg_rating = match["avg_rating"].values[0]
	prob = ann_model.predict(np.array([[avg_rating]]), verbose=0)[0][0]
	return 'Like' if prob > 0.5 else 'Dislike'

# test with the 4 books from Q3
for book in test_books:
	print(f"  {book}: {predict_like(book)}")
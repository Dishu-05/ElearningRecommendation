import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
data = pd.read_csv("courses.csv")

print("Available Courses:")
print(data["course"])

# combine features
data["features"] = (
    data["subject"] + " " +
    data["difficulty"]
)

# convert text to numbers
cv = CountVectorizer()

matrix = cv.fit_transform(data["features"])

similarity = cosine_similarity(matrix)

def recommend(course_name):

    course_index = data[
        data.course == course_name
    ].index[0]

    scores = list(
        enumerate(
            similarity[course_index]
        )
    )

    sorted_scores = sorted(
        scores,
        key=lambda x:x[1],
        reverse=True
    )

    print("\nRecommended Courses:\n")

    for course in sorted_scores[1:6]:
        print(
            data.iloc[
                course[0]
            ].course
        )

course=input(
    "\nEnter course name: "
)

recommend(course)
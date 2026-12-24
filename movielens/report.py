from movielens_analysis import Movies, Ratings, Tags


if __name__ == "__main__":
    movies = Movies("dataset/movies.csv")
    ratings = Ratings("dataset/ratings.csv")
    tags = Tags("dataset/tags.csv")
    print("жанры", movies.dist_by_genres())
    print("оценки", ratings.Movies(ratings).dist_by_rating())
    print("частые теги", tags.most_popular(10))

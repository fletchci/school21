from pathlib import Path

from movielens_analysis import Movies, Ratings, Tags


def report():
    folder = Path(__file__).resolve().parent / 'dataset'
    movies = Movies(folder / 'movies.csv')
    ratings = Ratings(folder / 'ratings.csv')
    tags = Tags(folder / 'tags.csv')
    films = Ratings.Movies(ratings)
    users = Ratings.Users(ratings)
    print('зрителей:', sum(users.user_rating_distribution().values()))
    print('оценок:', sum(films.dist_by_rating().values()))
    print('жанры:', movies.dist_by_genres())
    print('оценки:', films.dist_by_rating())
    print('по числу оценок:', films.top_by_num_of_ratings(10))
    print('по среднему баллу, от 50 оценок:', films.top_by_ratings(10, min_count=50))
    print('по разбросу оценок, от 50 оценок:', films.top_controversial(10, min_count=50))
    print('частые теги:', tags.most_popular(10))


if __name__ == '__main__':
    report()

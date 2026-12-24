import pytest
from movielens_analysis import Movies, Ratings, Tags


@pytest.fixture
def ratings(tmp_path):
    movies = 'movieId,title,genres\n1,"a, b (2001)",drama|comedy\n2,c (2002),drama\n'
    (tmp_path / 'movies.csv').write_text(movies, encoding='utf-8')
    path = tmp_path / 'ratings.csv'
    rows = '1,1,1,0\n2,1,5,0\n3,1,5,0\n1,2,4,0\n2,3,2,0\n'
    path.write_text('userId,movieId,rating,timestamp\n' + rows, encoding='utf-8')
    return Ratings(path)


def test_titles(ratings):
    films = Ratings.Movies(ratings)
    assert films.top_by_num_of_ratings(3) == {'a, b (2001)': 3, 'c (2002)': 1, '3': 1}
    assert films.top_by_num_of_ratings(0) == {}


def test_scores(ratings):
    films = Ratings.Movies(ratings)
    assert films.top_by_ratings(1) == {'c (2002)': 4}
    assert films.top_by_ratings(1, min_count=2) == {'a, b (2001)': 3.67}
    assert films.top_by_ratings(1, 'median') == {'a, b (2001)': 5}
    assert films.top_controversial(2, min_count=2) == {'a, b (2001)': 3.56}
    assert films.dist_by_year() == {1970: 5}


def test_users(ratings):
    users = Ratings.Users(ratings)
    assert users.user_rating_distribution() == {2: 2, 1: 1}
    assert users.user_rating_stats('median') == {'1': 2.5, '2': 3.5, '3': 5}
    assert users.top_controversial_users(1) == {'1': 2.25}


def test_movies(ratings):
    films = Movies(ratings.path.with_name('movies.csv'))
    assert films.dist_by_genres() == {'drama': 2, 'comedy': 1}
    assert films.dist_by_release() == {'2001': 1, '2002': 1}
    assert len(films.file_reader(1)) == 1


def test_tags(tmp_path):
    path = tmp_path / 'tags.csv'
    rows = '1,1,"a, b",1\n2,1,c,1\n3,1,"a, b",2\n'
    path.write_text('userId,movieId,tag,timestamp\n' + rows, encoding='utf-8')
    tags = Tags(path)
    assert tags.most_popular(1) == {'a, b': 2}
    assert tags.most_words_and_longest(1) == ['a, b']
    assert tags.tags_with('b') == ['a, b']
    assert tags.most_popular(0) == {}


def test_full_file(tmp_path):
    path = tmp_path / 'ratings.csv'
    rows = '1,1,3,0\n' * 1000 + '2,1,5,0\n'
    path.write_text('userId,movieId,rating,timestamp\n' + rows, encoding='utf-8')
    assert Ratings.Movies(Ratings(path)).dist_by_rating() == {'3': 1000, '5': 1}

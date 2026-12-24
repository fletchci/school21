import os
import datetime
from collections import Counter, defaultdict


class Movies:
    def __init__(self, path_to_the_file):
        self.path = path_to_the_file

    def file_reader(self, count_lines=1000):
        result = []
        if not os.path.exists(self.path):
            raise FileNotFoundError("Файл не найден")
        with open(self.path, "r", encoding="utf-8") as f:
            for i in range(count_lines):
                read_file = f.readline()
                line = self.my_split_for_movies(read_file, ',')
                result.append(line)
        return result

    def my_split_for_movies(self, line, mrk):
        result = []
        flag = True
        temp = ''
        for char in line:
            if char == '"':
                flag = not flag
            elif char == mrk and flag:
                result.append(temp.strip())
                temp = ''
            else:
                temp += char
        result.append(temp.strip())
        return result

    def dist_by_release(self):
        release_years = {}
        lines = self.file_reader()
        for line in lines:
            if line == ['movieId', 'title', 'genres']:
                continue
            years = line[1][-5:-1]

            if years in release_years:
                release_years[years] += 1
            else:
                release_years[years] = 1
        release_years = dict(sorted(release_years.items(), key=lambda x: x[1], reverse=True))
        return release_years




    def dist_by_genres(self):
        genres = {}
        lines = self.file_reader()
        for line in lines:
            if line == ['movieId', 'title', 'genres']:
                continue
            gen = line[2].split('|')
            for g in gen:
                if g in genres:
                    genres[g] += 1
                else:
                    genres[g] = 1
        genres = dict(sorted(genres.items(), key=lambda x: x[1], reverse=True))
        return genres

    def most_genres(self, n):
        movies = {}
        lines = self.file_reader()
        for line in lines:
            if line == ['movieId', 'title', 'genres']:
                continue
            count_genres = len(line[2].split('|'))
            name_movi = line[1][:-6].strip()
            movies[name_movi] = count_genres
        movi = (sorted(movies.items(), key=lambda x: x[1], reverse=True))
        movies = dict(movi[:n])

        return movies


class Ratings:
    def __init__(self, path_to_the_file):
        self.path = path_to_the_file



    class Movies:
        def __init__(self, ratings):
            self.ratings = ratings

        def file_reader(self, count_lines=1000):
            result = []
            if not os.path.exists(self.ratings.path):
                raise FileNotFoundError("Файл не найден")
            with open(self.ratings.path, "r", encoding="utf-8") as f:
                for i in range(count_lines):
                    read_file = f.readline()
                    line = read_file.strip().split(',')
                    result.append(line)
            return result

        def dist_by_year(self):

            release_years = {}
            lines = self.file_reader()
            for line in lines:
                if line == ['userId', 'movieId', 'rating', 'timestamp']:
                    continue
                time = int(line[3])
                year = datetime.datetime.fromtimestamp(time).year
                if year in release_years:
                    release_years[year] += 1
                else:
                    release_years[year] = 1
            release_years = dict(sorted(release_years.items(), key=lambda x: x[0]))
            return release_years
        def dist_by_rating(self):
            ratings_distribution = {}
            lines = self.file_reader()
            for line in lines:
                if line == ['userId', 'movieId', 'rating', 'timestamp']:
                    continue
                rating = line[2]
                if rating in ratings_distribution:
                    ratings_distribution[rating] += 1
                else:
                    ratings_distribution[rating] = 1
            ratings_distribution = dict(sorted(ratings_distribution.items(), key=lambda x: x[0]))
            return ratings_distribution

        def id_to_name(self):
            id_to_title = {}
            mov = Movies("dataset/movies.csv")
            movies_lines = mov.file_reader()
            for row in movies_lines:
                if row == ['movieId', 'title', 'genres']:
                    continue
                id_to_title[row[0]] = row[1]
            return id_to_title

        def top_by_num_of_ratings(self, n):
            top_movies = {}
            lines = self.file_reader()
            for line in lines:
                if line == ['userId', 'movieId', 'rating', 'timestamp']:
                    continue
                rating = line[1]
                if rating in top_movies:
                    top_movies[rating] += 1
                else:
                    top_movies[rating] = 1
            sorted_movies = sorted(top_movies.items(), key=lambda x: x[1], reverse=True)
            id_to_title = self.id_to_name()
            top_movies = {}
            for movie_id, count in sorted_movies[:n]:
                if movie_id in id_to_title:
                    title = id_to_title[movie_id]
                else:
                    title = movie_id
                    top_movies[title] = count

            return top_movies


        def mean(self, array):
            array = sorted(array)
            n = len(array)
            if n % 2 == 1:
                return array[n // 2]
            else:
                return (array[n // 2 - 1] + array[n // 2]) / 2

        def top_by_ratings(self, n, metric='average'):
            ratings = {}
            top_movies = {}
            lines = self.file_reader()
            for line in lines:
                if line == ['userId', 'movieId', 'rating', 'timestamp']:
                    continue
                movie_id = line[1]
                rating_value = float(line[2])
                if movie_id not in ratings:
                    ratings[movie_id] = []
                ratings[movie_id].append(rating_value)
            for id, val in ratings.items():
                if metric == 'average':
                    average = sum(val)/len(val)
                    ratings[id] = round(average,2)
                elif metric == 'median':
                    median = self.mean(val)
                    ratings[id] = round(median,2)

            sorted_movies = sorted(ratings.items(), key=lambda x: x[1], reverse=True)

            id_to_title = self.id_to_name()
            top_movies = {}
            for movie_id, met in sorted_movies[:n]:
                if movie_id in id_to_title:
                    title = id_to_title[movie_id]
                    top_movies[title] = met
                else:
                    title = movie_id
                    top_movies[title] = met
            return top_movies

        def desp(self, ratings_dict):
            variance_dict = {}
            for movie_id, ratings in ratings_dict.items():
                mean = sum(ratings) / len(ratings)
                squared_diff = [(x - mean) ** 2 for x in ratings]
                variance = sum(squared_diff) / len(ratings)
                variance_dict[movie_id] = round(variance, 2)
            return variance_dict


        def top_controversial(self, n):
            movie_ratings = {}
            lines = self.file_reader()

            for line in lines:
                if line == ['userId', 'movieId', 'rating', 'timestamp']:
                    continue
                movie_id = line[1]
                rating = float(line[2])
                if movie_id not in movie_ratings:
                    movie_ratings[movie_id] = []
                movie_ratings[movie_id].append(rating)

            def calculate_variance(ratings):
                mean = sum(ratings) / len(ratings)
                return round(sum((x - mean) ** 2 for x in ratings) / len(ratings), 2)

            variances = {movie_id: calculate_variance(ratings)
                        for movie_id, ratings in movie_ratings.items()}

            sorted_variances = sorted(variances.items(), key=lambda x: x[1], reverse=True)

            id_to_title = self.id_to_name()
            result = {}

            for movie_id, variance in sorted_variances[:n]:
                title = id_to_title.get(movie_id, movie_id)
                result[title] = variance
            return result
    class Users(Movies):

        def __init__(self, ratings):
            self.ratings = ratings

        def user_rating_distribution(self):
            user_rating_counts = defaultdict(int)

            lines = self.file_reader()
            for line in lines:
                if line == ['userId', 'movieId', 'rating', 'timestamp']:
                    continue
                user_id = line[0]
                user_rating_counts[user_id] += 1

            distribution = defaultdict(int)
            for count in user_rating_counts.values():
                distribution[count] += 1

            return dict(distribution)

        def user_rating_stats(self, metric='average'):
            user_ratings = defaultdict(list)
            lines = self.file_reader()

            for line in lines:
                if line == ['userId', 'movieId', 'rating', 'timestamp']:
                    continue
                user_id = line[0]
                rating = float(line[2])
                user_ratings[user_id].append(rating)

            result = {}

            for user_id, ratings in user_ratings.items():
                if metric == 'average':
                    result[user_id] = round(sum(ratings) / len(ratings), 2)
                elif metric == 'median':
                    result[user_id] = round(self.mean(ratings), 2)

            return result

        def top_controversial_users(self, n):
            user_ratings = defaultdict(list)
            lines = self.file_reader()

            for line in lines:
                if line == ['userId', 'movieId', 'rating', 'timestamp']:
                    continue
                user_id = line[0]
                rating = float(line[2])
                user_ratings[user_id].append(rating)

            user_variances = {}
            for user_id, ratings in user_ratings.items():
                mean = sum(ratings) / len(ratings)
                squared_diffs = [(r - mean) ** 2 for r in ratings]
                variance = sum(squared_diffs) / len(ratings)
                user_variances[user_id] = round(variance, 2)

            sorted_users = sorted(user_variances.items(), key=lambda x: x[1], reverse=True)
            return dict(sorted_users[:n])
class Tags:
    def __init__(self, path_to_the_file):
        self.path = path_to_the_file

    def file_reader(self, count_lines=1000):
        result = []
        if not os.path.exists(self.path):
            raise FileNotFoundError("Файл не найден")
        with open(self.path, "r", encoding="utf-8") as f:
            for i in range(count_lines):
                read_file = f.readline()
                line = read_file.strip().split(',')
                result.append(line)
        return result

    def most_words(self, n):
        lines = self.file_reader()
        tag_word_count = {}
        for line in lines:
            if len(line) >= 3 and line[2]:
                tag = line[2].strip()
                words = tag.split()
                num_words = len(words)
                if tag in tag_word_count:
                    tag_word_count[tag] = max(tag_word_count[tag],num_words)
                else:
                    tag_word_count[tag] = num_words

        sorted_tags = sorted(tag_word_count.items(),
        key=lambda item: item[1], reverse=True)

        big_tags = dict(sorted_tags[:n])

        return big_tags

    def longest(self, n):
        lines = self.file_reader()
        tags = set()
        for line in lines:
            if len(line) >= 3 and line[2]:
                tags.add(line[2].strip())

        sorted_tags = sorted(tags, key=len, reverse=True)

        return sorted_tags[:n]

    def most_words_and_longest(self, n):
        top_words_dict = self.most_words(n_words)
        top_words_tags = set(top_words_dict.keys())
        longest_tags_list = self.longest_tags(n_length)
        longest_tags_set = set(longest_tags_list)

        intersection = list(top_words_tags.intersection(longest_tags_set))
        return intersection

    def most_popular(self, n):
        lines = self.file_reader()
        all_tags = []
        for line in lines:
            if len(line) >= 3 and line[2]:
                all_tags.append(line[2].strip())

        tag_counts = Counter(all_tags)

        popular_tags = dict(tag_counts.most_common())
        return popular_tags

    def tags_with(self, word):
        lines = self.file_reader()
        unique_tags = set()
        for line in lines:
            if len(line) >= 3 and line[2]:
                tag = line[2].strip()
                if word in tag:
                    unique_tags.add(tag)

        sorted_tags = sorted(list(unique_tags))
        return sorted_tags

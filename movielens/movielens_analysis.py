import csv
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from statistics import mean, median, pvariance


def read_rows(path, limit=None):
    with open(path, encoding='utf-8-sig', newline='') as file:
        rows = csv.reader(file)
        next(rows, None)
        for row in islice(rows, limit):
            if row:
                yield row


def top(scores, n):
    if n < 0:
        raise ValueError('n должно быть не меньше нуля')
    return dict(Counter(scores).most_common(n))


def average(values, metric):
    if metric == 'average':
        return mean(values)
    if metric == 'median':
        return median(values)
    raise ValueError('выбери average или median')


class table:
    def __init__(self, path):
        self.path = Path(path)

    def file_reader(self, count_lines=None):
        return list(read_rows(self.path, count_lines))


class Movies(table):
    def dist_by_release(self):
        years = Counter()
        for _, title, _ in read_rows(self.path):
            match = re.search(r'\((\d{4})\)\s*$', title)
            if match:
                years[match.group(1)] += 1
        return dict(years.most_common())

    def dist_by_genres(self):
        counts = Counter()
        for _, _, genres in read_rows(self.path):
            if genres and genres != '(no genres listed)':
                counts.update(genres.split('|'))
        return dict(counts.most_common())

    def most_genres(self, n):
        counts = {}
        for _, title, genres in read_rows(self.path):
            if genres and genres != '(no genres listed)':
                counts[title] = len(genres.split('|'))
        return top(counts, n)


class Ratings(table):
    class Movies(table):
        def __init__(self, ratings):
            super().__init__(ratings.path)
            self.ratings = ratings

        def dist_by_year(self):
            years = Counter()
            for _, _, _, stamp in read_rows(self.path):
                years[datetime.fromtimestamp(int(stamp), timezone.utc).year] += 1
            return dict(sorted(years.items()))

        def dist_by_rating(self):
            counts = Counter(row[2] for row in read_rows(self.path))
            return dict(sorted(counts.items(), key=lambda item: float(item[0])))

        def id_to_name(self):
            path = self.path.with_name('movies.csv')
            if not path.exists():
                return {}
            return {row[0]: row[1] for row in read_rows(path)}

        def ranked(self, scores, n):
            titles = self.id_to_name()
            result = {}
            for key, score in top(scores, n).items():
                title = titles.get(key, key)
                if title in result:
                    title = f'{title} [{key}]'
                result[title] = round(score, 2)
            return result

        def top_by_num_of_ratings(self, n):
            counts = Counter(row[1] for row in read_rows(self.path))
            return self.ranked(counts, n)

        def grouped(self, column=1, min_count=1):
            groups = defaultdict(list)
            for row in read_rows(self.path):
                groups[row[column]].append(float(row[2]))
            return {key: values for key, values in groups.items() if len(values) >= min_count}

        def top_by_ratings(self, n, metric='average', min_count=1):
            groups = self.grouped(min_count=min_count)
            scores = {key: average(values, metric) for key, values in groups.items()}
            return self.ranked(scores, n)

        def top_controversial(self, n, min_count=1):
            groups = self.grouped(min_count=min_count)
            scores = {key: pvariance(values) for key, values in groups.items()}
            return self.ranked(scores, n)

    class Users(Movies):
        def user_rating_distribution(self):
            counts = Counter(row[0] for row in read_rows(self.path))
            return dict(Counter(counts.values()))

        def user_rating_stats(self, metric='average'):
            groups = self.grouped(column=0)
            return {key: round(average(values, metric), 2) for key, values in groups.items()}

        def top_controversial_users(self, n):
            groups = self.grouped(column=0)
            scores = {key: pvariance(values) for key, values in groups.items()}
            return {key: round(value, 2) for key, value in top(scores, n).items()}


class Tags(table):
    def tags(self):
        for row in read_rows(self.path):
            tag = row[2].strip()
            if tag:
                yield tag

    def most_words(self, n):
        return top({tag: len(tag.split()) for tag in self.tags()}, n)

    def longest(self, n):
        return list(top({tag: len(tag) for tag in self.tags()}, n))

    def most_words_and_longest(self, n):
        words = self.most_words(n)
        return [tag for tag in self.longest(n) if tag in words]

    def most_popular(self, n):
        return top(Counter(self.tags()), n)

    def tags_with(self, word):
        return sorted({tag for tag in self.tags() if word in tag})

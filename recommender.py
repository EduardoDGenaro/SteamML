"""Content-based Steam catalog search and recommendations."""
import csv
import hashlib
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from tag_profiles import (
    CONTENT_REVIEW_FILENAME, EXCLUDED_CONTENT_TAGS, SEXUAL_CONTENT_TAG, TAG_FILENAME,
    hybrid_affinity, load_content_exceptions, load_tag_profiles, tag_label,
)

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
INDEX_SCHEMA = 1
INDEX_FILENAME = "steam_minilm.npz"
EMBEDDING_SIZE = 384


def normalized(value):
    return "".join(
        char for char in unicodedata.normalize("NFKD", value.casefold())
        if not unicodedata.combining(char)
    ).strip()


def items(value):
    return tuple(dict.fromkeys(part.strip() for part in (value or "").split(";") if part.strip()))


def looks_chinese_title(value):
    """Approximate title language from its script, which does not establish origin."""
    names = [unicodedata.name(char, "") for char in value]
    has_han = any(name.startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))
                  for name in names)
    return has_han and not any(name.startswith(("HIRAGANA", "KATAKANA", "HANGUL")) for name in names)


@dataclass(frozen=True)
class Game:
    appid: int
    name: str
    year: str
    genres: tuple[str, ...]
    tags: tuple[str, ...]
    categories: tuple[str, ...]
    reviews: int
    english: bool
    excluded_content: bool
    sexual_content: bool

    def card(self):
        return dict(appid=self.appid, name=self.name, year=self.year, genres=self.genres,
                    reviews=self.reviews)

def load_games(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        games = {}
        for row in csv.DictReader(source):
            if not row["appid"].isdigit() or not row["name"].strip():
                continue
            appid = int(row["appid"])
            genres, tags, categories = (items(row[key]) for key in ("genres", "steamspy_tags", "categories"))
            content_labels = {normalized(label).replace(" ", "_").replace("-", "_")
                              for label in genres + tags + categories}
            games[appid] = Game(
                appid, row["name"].strip(), row["release_date"][:4],
                genres, tags, categories,
                int(row["positive_ratings"]) + int(row["negative_ratings"]),
                row["english"].strip() == "1",
                bool(content_labels & EXCLUDED_CONTENT_TAGS),
                SEXUAL_CONTENT_TAG in content_labels,
            )
    if not games:
        raise ValueError("O catálogo não contém jogos.")
    return tuple(games.values())


def catalog_fingerprint(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def load_embeddings(path, games, fingerprint):
    try:
        with np.load(path, allow_pickle=False) as index:
            compatible = (
                index["schema"].item() == INDEX_SCHEMA
                and index["model"].item() == MODEL_ID
                and index["revision"].item() == MODEL_REVISION
                and index["catalog_sha256"].item() == fingerprint
                and np.array_equal(index["appids"], [game.appid for game in games])
            )
            if not compatible:
                raise ValueError("o índice não corresponde ao catálogo ou à revisão do modelo")
            embeddings = index["embeddings"]
            if (
                embeddings.shape != (len(games), EMBEDDING_SIZE)
                or embeddings.dtype != np.float32
                or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-4)
            ):
                raise ValueError("o índice contém vetores inválidos")
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as error:
        raise ValueError(
            f"Falha ao abrir {path.name}: {error}. Gere o índice com python build_index.py."
        ) from error
    embeddings.flags.writeable = False
    return embeddings


class Catalog:
    LIMIT = 8
    GENRE_MIN_REVIEWS = 350

    def __init__(self, path: Path, index_path: Path | None = None, tag_path: Path | None = None,
                 review_path: Path | None = None):
        source_games = load_games(path)
        source_embeddings = load_embeddings(
            index_path or path.with_name(INDEX_FILENAME), source_games, catalog_fingerprint(path)
        )
        exceptions = load_content_exceptions(review_path or path.with_name(CONTENT_REVIEW_FILENAME))
        reviewed = np.array([game.appid in exceptions for game in source_games], dtype=bool)
        excluded = np.array([
            game.excluded_content or (game.sexual_content and not incidental)
            for game, incidental in zip(source_games, reviewed)
        ], dtype=bool)
        self.tag_keys, self.tag_profiles, self.has_tags, eligible = load_tag_profiles(
            tag_path or path.with_name(TAG_FILENAME),
            tuple(game.appid for game in source_games),
            excluded, reviewed,
        )
        self.games = tuple(source_games[row] for row in eligible)
        self.embeddings = source_embeddings[eligible]
        self.embeddings.flags.writeable = False
        self.index = {game.appid: i for i, game in enumerate(self.games)}
        self.names = tuple(normalized(game.name) for game in self.games)
        self.reviews = np.array([game.reviews for game in self.games])
        self.genre_counts = np.array([len(game.genres) for game in self.games])
        self.supports_english = np.array([game.english for game in self.games], dtype=bool)
        self.allowed_titles = np.array([not looks_chinese_title(game.name) for game in self.games], dtype=bool)
        self.niche_limit = 50
        self.genre_profiles = self.build_genre_profiles()

    def matching_tags(self, profile, row):
        contribution = profile * self.tag_profiles[row]
        prominent = np.argsort(-contribution, kind="stable")[:3]
        return [tag_label(self.tag_keys[i]) for i in prominent if contribution[i] > 0]

    def build_genre_profiles(self):
        members = defaultdict(list)
        for row, game in enumerate(self.games):
            if self.has_tags[row]:
                for genre in game.genres:
                    members[genre].append(row)

        profiles = {}
        for genre, rows in members.items():
            centroid = self.tag_profiles[rows].mean(axis=0)
            centroid /= np.linalg.norm(centroid)
            indices = np.asarray(rows, dtype=np.intp)
            candidates = indices[self.allowed_titles[indices] & (self.reviews[indices] > self.GENRE_MIN_REVIEWS)]
            profiles[genre] = (centroid, candidates)
        return profiles

    def genre_recommendations(self, reference_row):
        groups = [
            self.genre_profiles[genre] for genre in sorted(self.games[reference_row].genres)
            if genre in self.genre_profiles
        ]
        if not groups:
            return []

        profile = np.sum([centroid for centroid, _ in groups], axis=0)
        profile /= np.linalg.norm(profile)
        overlap = np.zeros(len(self.games), dtype=np.int32)
        for _, candidates in groups:
            overlap[candidates] += 1
        overlap[reference_row] = 0
        candidates = np.flatnonzero(overlap)
        scores = np.clip(np.einsum("ij,j->i", self.tag_profiles[candidates], profile), 0, 1)
        appids = [self.games[row].appid for row in candidates]
        extra_genres = self.genre_counts[candidates] - overlap[candidates]
        # Broadly labeled games should not lead every combination by matching all of them.
        order = np.lexsort((appids, -scores, extra_genres, -overlap[candidates]))[:self.LIMIT]
        return [
            dict(self.games[candidates[i]].card(), score=round(float(scores[i]) * 100),
                 shared=self.matching_tags(profile, candidates[i]))
            for i in order
        ]

    def search(self, query):
        words = normalized(query).split()
        if not words:
            return []
        phrase = " ".join(words)
        matches = [i for i, name in enumerate(self.names) if all(word in name for word in words)]
        matches.sort(key=lambda i: (
            self.names[i] != phrase, not self.names[i].startswith(phrase),
            -self.games[i].reviews, self.names[i], self.games[i].appid
        ))
        return [self.games[i].card() for i in matches[:10]]

    def recommendations(self, appid):
        row = self.index[appid]
        reference = self.games[row]
        text_scores = np.clip(np.einsum("ij,j->i", self.embeddings, self.embeddings[row]), 0, 1)
        reference_has_tags = self.has_tags[row]
        tag_scores = np.clip(np.einsum("ij,j->i", self.tag_profiles, self.tag_profiles[row]), 0, 1)
        scores = hybrid_affinity(text_scores, tag_scores, reference_has_tags)
        candidates = np.flatnonzero(
            self.allowed_titles & self.supports_english & (scores > 0) & (np.arange(len(scores)) != row)
        )
        ranked = candidates[np.lexsort((candidates, -self.reviews[candidates], -scores[candidates]))]
        similar = ranked[:self.LIMIT]
        similar_set = set(similar)
        reference_tags, reference_genres = set(reference.tags), set(reference.genres)
        niche = [
            i for i in ranked
            if i not in similar_set and 0 < self.reviews[i] <= self.niche_limit and (
                tag_scores[i] > 0 if reference_has_tags
                else reference_tags.intersection(self.games[i].tags)
                or reference_genres.intersection(self.games[i].genres)
            )
        ][:self.LIMIT]

        def cards(rows):
            result = []
            for i in rows:
                game = self.games[i]
                shared = self.matching_tags(self.tag_profiles[row], i)
                shared = shared or list(dict.fromkeys(
                    [tag for tag in reference.tags if tag in game.tags]
                    + [genre for genre in reference.genres if genre in game.genres]
                    + [category for category in reference.categories if category in game.categories]
                ))
                result.append(dict(game.card(), score=round(float(scores[i]) * 100),
                                   shared=shared[:3]))
            return result

        return dict(reference=reference.card(), similar=cards(similar),
                    genre=self.genre_recommendations(row),
                    niche=cards(niche), niche_limit=self.niche_limit, model=MODEL_ID,
                    ranking="minilm-steamspy")

"""SteamSpy tag profiles for gameplay, setting and mood similarity."""
import csv
from pathlib import Path

import numpy as np

TAG_FILENAME = "steamspy_tag_data.csv"
CONTENT_REVIEW_FILENAME = "reviewed_content.csv"
TAG_SHARE = 0.65
TAG_LIMIT = 20
ACCESS_TAGS = ("early_access", "free_to_play")
EXCLUDED_CONTENT_TAGS = frozenset({
    "adult_only", "adult_only_sexual_content", "hentai", "pornography",
})
SEXUAL_CONTENT_TAG = "sexual_content"


def load_content_exceptions(path: Path):
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            return {int(row["appid"]) for row in csv.DictReader(source)}
    except FileNotFoundError:
        return set()
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"Falha ao ler as revisões de conteúdo em {path.name}: {error}.") from error


def load_tag_profiles(path: Path, appids, excluded_content, reviewed_incidental):
    try:
        with path.open(encoding="utf-8-sig", newline="") as source:
            header = next(csv.reader(source), [])
            if len(header) < 2 or header[0] != "appid" or len(set(header)) != len(header):
                raise ValueError("cabeçalho de tags inválido")
            table = np.loadtxt(source, delimiter=",", dtype=np.int32, ndmin=2)
        if table.shape[1] != len(header) or (table < 0).any():
            raise ValueError("colunas ou votos de tags inválidos")
        destination = {appid: row for row, appid in enumerate(appids)}
        votes = np.zeros((len(destination), len(header) - 1), dtype=np.float32)
        for record in table:
            row = destination.get(int(record[0]))
            if row is not None:
                votes[row] = record[1:]
        keys = tuple(header[1:])
        excluded_columns = [i for i, key in enumerate(keys) if key in EXCLUDED_CONTENT_TAGS]
        excluded_votes = (votes[:, excluded_columns] > 0).any(axis=1)
        if SEXUAL_CONTENT_TAG in keys:
            sexual_column = keys.index(SEXUAL_CONTENT_TAG)
            excluded_votes |= (votes[:, sexual_column] > 0) & ~reviewed_incidental
            # An approved game may retain the source tag without using it for affinity.
            votes[:, sexual_column] = 0
        eligible = np.flatnonzero(~(excluded_content | excluded_votes))
        if not len(eligible):
            raise ValueError("nenhum jogo atende à política de conteúdo do catálogo")
        votes = votes[eligible]
        votes[:, [i for i, key in enumerate(keys) if key in ACCESS_TAGS]] = 0
        if not votes.any():
            raise ValueError("os AppIDs das tags não correspondem ao catálogo")
    except (OSError, ValueError) as error:
        raise ValueError(f"Falha ao abrir {path.name}: {error}. Veja a seção Dados no README.") from error

    top = np.argsort(-votes, axis=1, kind="stable")[:, :TAG_LIMIT]
    leading_votes = np.take_along_axis(votes, top, axis=1)
    votes.fill(0)
    np.put_along_axis(votes, top, leading_votes, axis=1)

    # A square root dampens dominant votes. IDF discounts tags common across the catalog.
    frequency = np.count_nonzero(votes, axis=0)
    weights = np.sqrt(votes) * np.sqrt(np.log1p(len(eligible) / (1 + frequency)))
    profiles = weights.astype(np.float32)
    norms = np.linalg.norm(profiles, axis=1, keepdims=True)
    np.divide(profiles, norms, out=profiles, where=norms > 0)
    profiles.flags.writeable = False
    return keys, profiles, norms[:, 0] > 0, eligible


def hybrid_affinity(text_scores, tag_scores, reference_has_tags):
    if not reference_has_tags:
        return text_scores
    return TAG_SHARE * tag_scores + (1 - TAG_SHARE) * text_scores


def tag_label(key):
    labels = {
        "co_op": "Cooperativo", "fps": "FPS", "jrpg": "JRPG", "moba": "MOBA",
        "rpg": "RPG", "rts": "Estratégia em tempo real", "sci_fi": "Ficção científica",
        "pvp": "PvP", "pve": "PvE", "vr": "VR", "e_sports": "Esportes eletrônicos",
        "puzzle": "Quebra-cabeça", "first_person": "Primeira pessoa", "farming_sim": "Simulação de fazenda",
        "agriculture": "Agricultura", "relaxing": "Relaxante", "atmospheric": "Atmosférico",
        "story_rich": "Foco na história", "psychological_horror": "Terror psicológico",
        "survival_horror": "Terror de sobrevivência", "dark_fantasy": "Fantasia sombria",
        "pixel_graphics": "Pixel art", "team_based": "Equipes", "competitive": "Competitivo",
        "underwater": "Subaquático", "open_world": "Mundo aberto", "crafting": "Fabricação de itens",
        "exploration": "Exploração", "action": "Ação", "adventure": "Aventura", "indie": "Indie",
        "survival": "Sobrevivência", "horror": "Terror", "simulation": "Simulação",
        "strategy": "Estratégia", "multiplayer": "Multijogador", "hacking": "Hacking",
        "rogue_like": "Roguelike", "rogue_lite": "Roguelite",
        "city_builder": "Construção de cidades", "souls_like": "Soulslike",
        "singleplayer": "Um jogador", "platformer": "Plataforma",
    }
    return labels.get(key, key.replace("_", " ").strip().capitalize())

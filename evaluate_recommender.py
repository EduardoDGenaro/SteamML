import numpy as np
from pathlib import Path
from recommender import Catalog
from tag_profiles import hybrid_affinity

# Small fixed list of known analogues, selected before running the revised ranking.
# 2 = similar core loop and a related setting/mood; 1 = shares important parts of the experience.
CASES = {
    # Development set
    620: {400: 2, 239430: 2, 359100: 2, 219890: 2, 257510: 2, 499520: 2, 210970: 1},
    570: {386360: 2, 339280: 2, 1025580: 2, 235340: 2, 319570: 1, 771060: 1},
    413150: {432010: 2, 666140: 2, 730050: 2, 786580: 2, 840010: 2, 673950: 1},
    264710: {313120: 2, 648800: 2, 738520: 2, 313630: 1, 242760: 1, 361420: 1},
    57300: {22120: 2, 22180: 2, 282140: 2, 238320: 2, 391720: 1, 214490: 1, 418370: 1},
    367520: {332200: 2, 350070: 2, 387290: 2, 214770: 1, 588650: 1, 283640: 1},
    # Second group used to compare candidate rankings
    374320: {236430: 2, 335300: 2, 485510: 2, 378540: 2, 265300: 1, 283640: 1},
    646570: {557410: 2, 496620: 2, 698640: 2, 463980: 1, 456670: 1},
    255710: {24780: 2, 231140: 2, 242920: 1, 245620: 1, 48240: 1},
    227300: {270880: 2, 258760: 2, 263280: 1, 675010: 1},
    105600: {211820: 2, 280520: 2, 414190: 2, 263200: 1, 315460: 1},
    319630: {388880: 2, 481510: 2, 383870: 1, 501300: 1, 232430: 1},
    # Added after the blend was selected, before inspecting these rankings.
    219150: {274170: 2, 410110: 2, 464060: 1, 460950: 1, 489140: 1, 356570: 1},
    268500: {200510: 2, 223830: 2, 37030: 2, 243970: 1, 300550: 1, 365360: 1},
    391540: {420530: 2, 335670: 2, 559210: 1, 206440: 1, 337340: 1},
    220200: {870200: 2, 397340: 1, 244030: 1, 230290: 1, 544550: 1},
    252950: {321400: 2, 630160: 1, 458680: 1},
}


def dcg(grades):
    return sum(grade / np.log2(i + 2) for i, grade in enumerate(grades))


def main():
    catalog = Catalog(Path(__file__).resolve().parent / "data" / "steam.csv")
    low = (catalog.reviews > 0) & (catalog.reviews <= catalog.niche_limit)
    print(f"Tags: {len(catalog.tag_keys)}; jogos com tags: {catalog.has_tags.sum()}; "
          f"nicho com tags: {(catalog.has_tags & low).sum()}/{low.sum()}")
    report = {}
    comparison_size = 0
    for position, (app, judgments) in enumerate(CASES.items()):
        truth = {appid: grade for appid, grade in judgments.items() if appid in catalog.index}
        if app not in catalog.index or not truth:
            continue
        if position < 12:
            comparison_size += 1
        i = catalog.index[app]
        e = np.clip(np.einsum("ij,j->i", catalog.embeddings, catalog.embeddings[i]), 0, 1)
        t = np.clip(np.einsum("ij,j->i", catalog.tag_profiles, catalog.tag_profiles[i]), 0, 1)
        methods = {
            "MiniLM": e, "Tags": t, "Híbrido": hybrid_affinity(e, t, catalog.has_tags[i]),
            "Geométrico": np.sqrt(t * e), "Geométrico ponderado": t**.67 * e**.33,
        }
        ideal = dcg(sorted(truth.values(), reverse=True)[:8])
        production = catalog.recommendations(app)
        print("\n" + catalog.games[i].name)
        for name, score in methods.items():
            score = score.copy()
            score[i] = -1
            ranked = np.lexsort((np.arange(len(score)), -catalog.reviews, -score))
            top = ranked[:8]
            ids = [catalog.games[j].appid for j in top]
            gain = dcg([truth.get(a, 0) for a in ids]) / ideal
            report.setdefault(name, []).append((gain, sum(a in truth for a in ids)))
            print(name, f"{gain:.3f}", ", ".join(catalog.games[j].name for j in top[:4]))
            if name == "Híbrido":
                # Compare methods in the current catalog and check app eligibility separately.
                eligible = ranked[
                    catalog.allowed_titles[ranked] & catalog.supports_english[ranked] & (score[ranked] > 0)
                ]
                assert [catalog.games[j].appid for j in eligible[:catalog.LIMIT]] == [
                    card["appid"] for card in production["similar"]
                ]
        assert all(
            card["appid"] != app and 0 < card["reviews"] <= catalog.niche_limit
            and catalog.allowed_titles[catalog.index[card["appid"]]]
            and catalog.supports_english[catalog.index[card["appid"]]]
            and t[catalog.index[card["appid"]]] > 0
            for card in production["niche"]
        )
        assert not {c["appid"] for c in production["similar"]} & {c["appid"] for c in production["niche"]}
        reference_genres = set(production["reference"]["genres"])
        genre_order = [
            (len(reference_genres.intersection(card["genres"])),
             -len(set(card["genres"]) - reference_genres), card["score"])
            for card in production["genre"]
        ]
        assert all(
            card["appid"] != app and card["reviews"] > catalog.GENRE_MIN_REVIEWS and overlap > 0
            and catalog.allowed_titles[catalog.index[card["appid"]]]
            for card, (overlap, _, _) in zip(production["genre"], genre_order)
        )
        assert genre_order == sorted(genre_order, reverse=True)
        print("Nicho", len(production["niche"]), "; ".join(
            f'{g["name"]} ({g["reviews"]}; {", ".join(g["shared"])})' for g in production["niche"][:3]
        ))
    for name, lines in report.items():
        compared, checked = lines[:comparison_size], lines[comparison_size:]
        if compared:
            print(name, f"comparação ({len(compared)})", np.mean(compared, axis=0))
        if checked:
            print(name, f"verificação posterior ({len(checked)})", np.mean(checked, axis=0))
        print(name, f"total ({len(lines)})", np.mean(lines, axis=0))


if __name__ == "__main__":
    main()

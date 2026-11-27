# SteamML

SteamML is a local Steam game recommender. The interface opens with Portal 2. You can search for another title, use any recommendation as a new reference, or open the game page on Steam.

## How to run

Open PowerShell in the project folder and run the app using your Python environment:

```powershell
cd C:\Projs\Proj_SteamML
.\.venv\Scripts\python.exe app.py
```

The default address is [http://127.0.0.1:8000](http://127.0.0.1:8000). To use a different port, append `--port 8001` to the command. The app uses NumPy and Requests. `requirements.txt` also includes the dependencies for the exploratory data analysis notebook.

> [!NOTE]
> Large Kaggle CSV files and generated index artifacts are excluded from Git tracking. On a fresh clone, place `steam.csv`, `steam_description_data.csv`, and `steamspy_tag_data.csv` from the [Steam Store Games dataset](https://www.kaggle.com/nikdavis/steam-store-games) inside `data/`, then build `data/steam_minilm.npz` using `build_index.py` (see [Maintenance and files](#maintenance-and-files)).

Once the recommendation index is generated, search and ranking run locally. Cover art is loaded from Steam when an internet connection is available.

## Recommendations

Each section displays up to eight games. Cards show the cover image, shared attributes, and a link to Steam. Affinity is displayed on a 0 to 1 scale. Niche cards show the review count from the historical dataset.

| Section | How the list is built |
| --- | --- |
| **Similar games** | Ranks candidates by combining tag affinity and text similarity with the reference game. Cards highlight the shared tags that contributed most. |
| **Genre** | Builds a single list across all genres of the selected game. Prioritizes candidates with more genres in common and fewer extra genres. Within each group, ranks by tag affinity against the combined genre profile. |
| **Hidden gems** | Uses the same hybrid affinity to surface games with 1 to 50 reviews in the historical catalog. When the reference has valid tags, requires at least one tag in common. For references without those tags, falls back to original tags or shared genres. Titles already shown in Similar games are excluded. |

## Data and content filtering

The project uses **26,135 games** from a Steam snapshot collected around May 2019. AppID links the catalog, descriptions, community votes across 371 tags, and recommendation vectors. The `eda_steam.ipynb` notebook explores this same snapshot. Review counts, editions, and availability may differ from what Steam displays today. [Steam Store Games Dataset](https://www.kaggle.com/nikdavis/steam-store-games) · [SteamSpy Data Cleaning Notes](https://nik-davis.github.io/posts/2019/steamspy-data-cleaning/)

The filter excludes explicit adult sexual content labels. Games carrying the `Sexual Content` tag rely on a per-AppID exception verified in `data/reviewed_content.csv`. That tag is excluded from tag-based affinity scoring. Data files, search, and AppID routes all operate on the same filtered catalog.

### Exclusion review

The previous rule excluded any game with any vote on `Sexual Content`. That affected **Yakuza 0** and **Yakuza Kiwami**, which had 105 and 47 historical votes on that tag. Steam classifies both releases under action, adventure, and RPG and uses descriptor 1 for nudity or secondary sexual themes. Descriptors 3 and 4 indicate explicit or predominant sexual content. [Yakuza 0 on Steam](https://store.steampowered.com/api/appdetails?appids=638970&l=english) · [Yakuza Kiwami on Steam](https://store.steampowered.com/api/appdetails?appids=834530&l=english) · [Steamworks Content Descriptors](https://partner.steamgames.com/doc/api/ISteamUGC#EUGCContentDescriptorID)

The review cross-checked 985 exclusions against the source dataset and inspected 49 Steam store listings, including four control cases. **45 games returned to the catalog** and 940 remained excluded. Restored titles include both Yakuza entries, Assassin's Creed Odyssey, Far Cry 5, Tekken 7, and Final Fantasy XIV. The review applies to each specific edition, and missing descriptors on some store pages limit the available evidence.

## Model and scoring

The semantic component uses **Sentence-BERT with `sentence-transformers/all-MiniLM-L6-v2`**. Each input combines title, genres, tags, and HTML-stripped description. The builder uses the short description when it has at least 28 words and falls back to longer fields when needed. Input is capped at 96 tokens. The official quantized ONNX export runs on CPU, and mean pooling over valid token vectors produces a normalized 384-dimensional vector per game. [Model Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [ONNX Exports](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/main/onnx)

In the hybrid ranking, **65% of the score comes from tag similarity and 35% from MiniLM**. Each game profile keeps up to 20 tags. Square-root scaling over vote counts dampens dominance by top-voted tags, and catalog document frequency downweights generic ones. Access tags such as *Free to Play* and *Early Access* are excluded from scoring. If the reference game has no valid tags, hybrid sections fall back to MiniLM.

## Ranking evaluation

Historical evaluation compared five strategies across 17 reference titles. Relevance grades marked strong or partial similarity against known analogs. The **NDCG@8** metric gives higher weight to matches in top positions. [Metric Definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html)

| Strategy | Historical NDCG@8 | Known analogs per list of eight |
| --- | ---: | ---: |
| MiniLM alone | 0.143 | 0.65 |
| Community tags | **0.408** | 2.12 |
| Hybrid with 65% tags and 35% MiniLM | 0.402 | **2.18** |
| Geometric mean | 0.363 | 2.06 |
| Geometric mean with 67% tag weight | 0.381 | 2.12 |

Tags accounted for most of the gain on the sample. The hybrid strategy retrieved slightly more known analogs on average while preserving description text as a complementary signal. With the hybrid model, Dota 2 surfaced other MOBAs among top results and Stardew Valley surfaced farming games. Rocket League remained a difficult case because several candidates captured soccer while missing vehicular gameplay.

The sample is small and labels cover only known analogs. Promotional vocabulary and titles can still influence text similarity. The script evaluates the Similar games section and verifies consistency rules for Genre and Hidden gems. A fresh run uses the current catalog, so numbers may differ from the historical results above.

```powershell
.\.venv\Scripts\python.exe evaluate_recommender.py
```

## Interface and cover art

The reference game remains visible alongside search. All three lists update when the user selects a new title. Search provides keyboard-accessible suggestions, and the layout adapts from two columns on initial load to a single column on smaller screens. The interface uses Segoe UI, dark teal surfaces, mineral green controls, a 1,180 px maximum width, and horizontal cover art in a 460:215 aspect ratio. Transition animations respect reduced-motion preferences.

Steam provides cover art by AppID. The server queries `appdetails` for `header_image`, and the browser loads images as cards approach the viewport. The default cover comes from Steam's CDN, and cards indicate when cover art is unavailable. [Example Response for Portal 2](https://store.steampowered.com/api/appdetails?appids=620&l=english)

## Maintenance and files

Regenerate the index whenever replacing CSVs or changing text preprocessing. The builder uses ONNX Runtime and Tokenizers and runs the x86-64 AVX2 CPU export. Model files are stored in `data/.minilm-model`, and the builder downloads any missing files for the revision pinned in code. Restart the app after rebuilding. Run `build_index.py --help` to inspect paths, batch size, and thread options.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
.\.venv\Scripts\python.exe build_index.py
```

| Path | Role |
| --- | --- |
| `app.py` and `static/` | Local server, JSON routes, and HTML/CSS/JavaScript frontend. |
| `recommender.py` and `tag_profiles.py` | Catalog loading, tag profiles, filtering, and ranking. |
| `build_index.py` and `data/steam_minilm.npz` | Embedding generation and index validated by model revision, CSV checksum, and AppID order. |
| `data/steam.csv`, `data/steam_description_data.csv`, and `data/steamspy_tag_data.csv` | Catalog metadata, descriptions, and community tag votes. |
| `data/reviewed_content.csv` | Per-AppID reviewed content exceptions, with returned descriptors and Steam links. |
| `evaluate_recommender.py` and `eda_steam.ipynb` | Reproducible ranking evaluation and exploratory data analysis of the local catalog. |

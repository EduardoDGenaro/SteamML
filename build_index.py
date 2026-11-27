"""Generate local SteamML embeddings with the official MiniLM ONNX export."""
import argparse
import csv
import os
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import requests

from recommender import (
    EMBEDDING_SIZE, INDEX_FILENAME, INDEX_SCHEMA, MODEL_ID, MODEL_REVISION,
    catalog_fingerprint, load_games,
)

DATA = Path(__file__).resolve().parent / "data"
MODEL_FILE = "model_quint8_avx2.onnx"
MODEL_FILES = {"tokenizer.json": "tokenizer.json", MODEL_FILE: f"onnx/{MODEL_FILE}"}
TOKEN_LIMIT = 96


class DescriptionParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain_text(value):
    parser = DescriptionParser()
    parser.feed(value or "")
    parser.close()
    return " ".join(" ".join(parser.parts).split())


def descriptions(path, appids):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"steam_appid", "short_description"}.issubset(rows.fieldnames or []):
            raise ValueError("o CSV de descrições precisa ter steam_appid e short_description")
        for row in rows:
            raw_id = row["steam_appid"] or ""
            if not raw_id.isascii() or not raw_id.isdecimal():
                continue
            appid = int(raw_id)
            if appid not in appids or appid in result:
                continue
            short = plain_text(row.get("short_description"))
            # Some short descriptions are one-line announcements for updates or DLC.
            if len(short.split()) < 28:
                text = plain_text(row.get("about_the_game")) or short
            else:
                text = short
            text = text or plain_text(row.get("detailed_description"))
            if text:
                result[appid] = " ".join(text.split(maxsplit=86)[:86])
    if not result:
        raise ValueError("nenhuma descrição coincide com os AppIDs do catálogo")
    return result


def game_text(game, description):
    fields = [game.name, ", ".join(game.genres), ", ".join(game.tags), description]
    return ". ".join(field for field in fields if field)


def fetch_model(model_dir):
    model_dir.mkdir(parents=True, exist_ok=True)
    for filename, remote in MODEL_FILES.items():
        destination = model_dir / filename
        if destination.is_file():
            continue
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{remote}?download=true"
        print(f"Baixando {filename}…", flush=True)
        temporary = None
        try:
            with requests.get(url, stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=model_dir, delete=False) as output:
                    temporary = Path(output.name)
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
            temporary.replace(destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def encode(texts, model_dir, batch_size, threads):
    import onnxruntime
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=TOKEN_LIMIT)
    tokenizer.enable_padding(pad_id=tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    session = onnxruntime.InferenceSession(
        str(model_dir / MODEL_FILE), sess_options=options, providers=["CPUExecutionProvider"],
    )
    input_names = {tensor.name for tensor in session.get_inputs()}
    if not {"input_ids", "attention_mask"} <= input_names:
        raise ValueError("a assinatura ONNX do MiniLM é incompatível")

    embeddings = np.empty((len(texts), EMBEDDING_SIZE), dtype=np.float32)
    # Group similar lengths to keep padding and CPU work low.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for start in range(0, len(order), batch_size):
        rows = order[start:start + batch_size]
        tokens = tokenizer.encode_batch([texts[i] for i in rows])
        attention = np.asarray([token.attention_mask for token in tokens], dtype=np.int64)
        inputs = {
            "input_ids": np.asarray([token.ids for token in tokens], dtype=np.int64),
            "attention_mask": attention,
        }
        if "token_type_ids" in input_names:
            inputs["token_type_ids"] = np.asarray([token.type_ids for token in tokens], dtype=np.int64)
        hidden, = session.run(["last_hidden_state"], inputs)
        # The exported transformer returns token vectors. Pool over real tokens and normalize.
        weights = attention.astype(np.float32)
        pooled = np.einsum("btd,bt->bd", hidden, weights) / weights.sum(axis=1, keepdims=True)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("o MiniLM produziu vetores inválidos")
        embeddings[rows] = pooled / norms
        if start == 0 or (start // batch_size + 1) % 25 == 0 or start + batch_size >= len(order):
            print(f"Vetores: {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return embeddings


def write_index(path, games, embeddings, fingerprint):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            np.savez(output, schema=INDEX_SCHEMA, model=MODEL_ID, revision=MODEL_REVISION,
                     catalog_sha256=fingerprint, appids=[game.appid for game in games],
                     embeddings=embeddings)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=DATA / "steam.csv")
    parser.add_argument("--descriptions", type=Path, default=DATA / "steam_description_data.csv")
    parser.add_argument("--output", type=Path, default=DATA / INDEX_FILENAME)
    parser.add_argument("--model-dir", type=Path, default=DATA / ".minilm-model")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("--batch-size e --threads devem ser positivos")
    if args.output.resolve() in {args.catalog.resolve(), args.descriptions.resolve()}:
        parser.error("--output deve ser diferente dos CSVs de entrada")
    try:
        fingerprint = catalog_fingerprint(args.catalog)
        games = load_games(args.catalog)
        text_by_id = descriptions(args.descriptions, {game.appid for game in games})
        print(f"{len(text_by_id)}/{len(games)} jogos com descrição. Modelo: {MODEL_ID}.", flush=True)
        fetch_model(args.model_dir)
        vectors = encode([game_text(game, text_by_id.get(game.appid, "")) for game in games],
                         args.model_dir, args.batch_size, args.threads)
        if catalog_fingerprint(args.catalog) != fingerprint:
            raise ValueError("o catálogo mudou durante a geração")
        write_index(args.output, games, vectors, fingerprint)
    except (ImportError, OSError, ValueError, requests.RequestException) as error:
        parser.exit(1, f"Falha ao gerar o índice: {error}\n")
    print(f"Índice gravado em {args.output}.", flush=True)


if __name__ == "__main__":
    main()

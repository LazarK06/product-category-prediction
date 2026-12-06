"""Predict product categories from titles using the trained pipeline."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from features import TitleStats  # noqa: F401; registers the transformer used by the saved pipeline

DEFAULT_MODEL = Path(__file__).parent / "model" / "product_category_model.pkl"

def predict_category(title: str, model_path: str | Path = DEFAULT_MODEL) -> str:
    if not title or not title.strip():
        raise ValueError("Unesite naziv proizvoda koji nije prazan.")
    model = joblib.load(model_path)
    return str(model.predict(pd.DataFrame({"title": [title.strip()]}))[0])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Putanja do .pkl modela")
    parser.add_argument("--title", help="Naslov za jednokratno predviđanje")
    args = parser.parse_args()
    if args.title:
        print(predict_category(args.title, args.model))
        return
    print("Predikcija kategorije proizvoda (unesite 'izlaz' za kraj).")
    while True:
        try:
            title = input("Naziv proizvoda: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nKraj.")
            break
        if title.casefold() in {"izlaz", "exit", "quit"}:
            break
        if not title:
            print("Naslov ne može biti prazan.")
            continue
        try:
            print(f"Predviđena kategorija: {predict_category(title, args.model)}")
        except FileNotFoundError:
            print(f"Model nije pronađen: {args.model}. Prvo pokrenite train_model.py.")
            break

if __name__ == "__main__":
    main()

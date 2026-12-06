# Predikcija kategorije proizvoda na osnovu naslova

Projekat klasifikuje naziv proizvoda u jednu od 10 kategorija. Pipeline koristi naslov kao jedini ulaz, TF-IDF vektore reči i znakova i dodatne numeričke karakteristike naslova. U `product_category_analysis.ipynb` nalazi se analiza podataka, obrada, poređenje modela i evaluacija.

## Sadržaj

- `products.csv` — izvorni skup od 35.311 proizvoda
- `product_category_analysis.ipynb` — analiza i razvoj modela
- `features.py` — ponovljiv izvlačilac numeričkih karakteristika naslova
- `train_model.py` — čišćenje, poređenje i čuvanje najboljeg modela
- `predict_category.py` — interaktivno ili jednokratno predviđanje
- `model/product_category_model.pkl` — završni pipeline treniran na svim ispravnim redovima
- `model/metrics.json` — rezultati poređenja na izdvojenom test skupu

## Podešavanje

Potrebni su Python 3.10 ili noviji. U terminalu, iz direktorijuma projekta, pokrenite:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Treniranje

```bash
python train_model.py
```

Skripta koristi stratifikovanu 80/20 podelu i random seed 42, poredi logističku regresiju i linearni SVM po accuracy, macro-F1 i weighted-F1, zatim ponovo trenira model sa najboljim macro-F1 na svim dostupnim primerima. Model se čuva kao `model/product_category_model.pkl`, a detaljni izveštaji po klasama u `model/metrics.json`. Putanje se mogu promeniti opcijama `--data`, `--model` i `--metrics`.

## Predviđanje

Jednokratno:

```bash
python predict_category.py --title "bosch serie 4 kgv39vl31g"
```

Interaktivno:

```bash
python predict_category.py
```

Za izlaz unesite `izlaz`. Ako nedostaje model, pokrenite prvo treniranje. Funkciju `predict_category(title)` može uvesti i drugi Python fajl.

## Podaci i metodologija

Izvorni CSV sadrži 35.311 redova, 8 kolona i 13 zapisa oznaka. Tri aliasa se objedinjuju (`fridge` → `Fridges`, `CPU` → `CPUs`, `Mobile Phone` → `Mobile Phones`), čime ostaje 10 ciljnih kategorija. Nakon uklanjanja nedostajućih naslova ili oznaka ostaje 35.096 primera. Redovi bez naslova ili oznake se uklanjaju; drugi atributi nisu korišćeni kao ulaz jer nisu poznati u trenutku klasifikacije novog proizvoda.

Karakteristike uključuju rečne TF-IDF n-grame (1–2), znakovne n-grame (3–5) i dužinu naslova, broj reči, dužinu najduže reči, broj cifara i specijalnih znakova, broj akronima i prosečnu dužinu reči. Očuvani su brojevi i šifre proizvoda, pošto pomažu u razlikovanju modela.

Poređenje modela koristi istu stratifikovanu podelu. Macro-F1 je primarna metrika za izbor zato što kategorije nemaju jednak broj primera. Test uzorak služi samo za evaluaciju; odabrani model se potom trenira na celom očišćenom skupu.

## Rezultati

Na ovom skupu Linear SVM je postigao accuracy **0,9907**, macro-F1 **0,9902** i weighted-F1 **0,9907**. Logistička regresija je postigla accuracy **0,9853**, macro-F1 **0,9852** i weighted-F1 **0,9853**. Potpuni precision, recall i F1 izveštaji za svaku kategoriju nalaze se u `model/metrics.json`; notebook prikazuje i matricu zabune.

## Napomene

Za reprodukciju koristite verzije biblioteka navedene u `requirements.txt`. Pickle fajlovi treba da se učitavaju samo iz pouzdanog izvora.


## Notebook sa sačuvanim rezultatima

Za pregled rezultata otvorite `product_category_analysis_executed.ipynb`. Sadrži izlaze sa analizom, poređenjem modela, klasifikacionim izveštajem i matricama zabune.

Da ponovite analizu, iz korena projekta pokrenite:

```bash
pip install -r requirements.txt
jupyter notebook product_category_analysis_executed.ipynb
```

U Jupyter-u izaberite **Kernel → Restart & Run All**.

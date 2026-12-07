# DU4 – predikce ceny pražských bytů

## Výsledek

- Odevzdávaný soubor: **`submission.csv`** (sloupce `id`, `price`; 1020 řádků, cena v Kč).
- Odhad kvality z 5-násobné křížové validace na trénovacích datech:
  **MAPE ≈ 9,0 %** (`9.042 %`).

## Jak to funguje

Model je **LightGBM** (gradient boosting) trénovaný na **logaritmu ceny**.
Logaritmus se používá proto, že metrika MAPE je relativní chyba – chyba 500 tis. Kč
u bytu za 3 mil. je mnohem závažnější než u bytu za 20 mil. Při predikci se výsledek
vrací zpět pomocí `exp`.

### Vstupy modelu (feature engineering)

1. **Základní údaje o bytě** – výměra, počet místností a formát dispozice (`2+kk` vs `2+1`),
   podlaží, počet podlaží, poměr podlaží, zda jde o přízemí/poslední patro.
2. **Další plochy** – sklep, balkon, zahrada, parkování. Z nich je spočtená
   „efektivní podlahová plocha“ (balkon se počítá z poloviny, sklep z 30 %, zahrada z 10 %).
3. **Lokalita** – GPS souřadnice, vzdálenost od centra, číslo městské části
   (`Praha 3`), katastrální území (`Žižkov`) a ulice.
4. **Cena za m² v okolí** – pro každý byt se najde 20 nejbližších trénovacích bytů
   a spočítá se průměrná/mediánová cena za m² v okolí + vzdálenosti k nim.
   U trénovacích řádků se daný byt sám vyloučí, aby nevznikl únik informace.
5. **Občanská vybavenost** – počty a vzdálenosti POI (doktoři, školy, doprava, obchody…).
6. **Text inzerátu** – TF-IDF (slova i dvojice slov) zredukované pomocí SVD na 60 číselných
   složek + příznaky klíčových slov (luxus, rekonstrukce, panel, terasa, garáž, metro…).
7. **Čas** – na kdy byl inzerát poprvé/naposledy viděn, jak dlouho byl inzerován.

### Validace

Používá se 5-násobná křížová validace (`KFold`, shuffle). Výpočet ceny za m² v okolí
se dělá vždy jen z trénovací části daného foldu, takže nedochází k úniku dat.
Hlavní model pak trénuje na všech 5000 bytech a predikuje 1020 testovacích bytů.

## Soubory ve složce

- `appartments_train.csv`, `appartments_test.csv` – zadaná data.
- `model.py` – kompletní řešení (feature engineering + CV + finální model + zápis `submission.csv`).
- `submission.csv` – odevzdávaný výsledek.
- `requirements.txt` – potřebné Python balíčky.
- `.venv/` – připravené virtuální prostředí.

## Jak řešení spustit

```bash
cd "…/DU4"
.venv/bin/python model.py
```

Skript nejprve vypíše CV MAPE a poté znovu vytvoří `submission.csv`.
Pozn.: LightGBM je citlivý na přetížený stroj; při velkém vytížení CPU pomůže
omezit vlákna, např. `OMP_NUM_THREADS=2` a v `model.py` nastavit `n_jobs=2`.

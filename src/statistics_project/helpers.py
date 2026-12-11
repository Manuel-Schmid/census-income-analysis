"""Gemeinsame Hilfsfunktionen für alle Analyse-Notebooks (Census-Income KDD).

Bündelt mehrfach verwendeten Code an einer Stelle:
- Plot-Defaults, Seed und Farbpalette
- Laden des Rohdatensatzes (zuerst lokal aus ``census-income.data.gz``,
  mit automatischem Online-Fallback über ``ucimlrepo``)
- Laden/Erzeugen der 8 CPS-Zusatzspalten (zuerst lokal aus ``census_zusatz.csv.gz``,
  mit automatischem Online-Fallback über die NBER-CPS-Originaldateien 1994/1995)
- Bereinigung und Zusammenführen der Datensätze (NB01, Abschnitt 5)
- Wiederkehrende Formatierungs- und Statistik-Hilfsfunktionen
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable
import urllib.request
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# ---------------------------------------------------------------------------
# Globale Konventionen: Seed & Farbpalette
# ---------------------------------------------------------------------------

SEED = 2001

FARBE_VORHER = "#85837c"      # grau: Ausgangslage
FARBE_NACHHER = "#4a3aa7"     # violett: nach dem Schritt
FARBE_MITTELWERT = "#2a78d6"  # blau: Mittelwert
FARBE_MEDIAN = "#eb6834"      # orange: Median
FARBE_FRAUEN = "#eb6834"      # orange: Frauen
FARBE_MAENNER = "#2a78d6"     # blau: Männer
FARBE_STADT = "#4a3aa7"       # violett: Metropolregion
FARBE_LAND = "#85837c"        # grau: Ausserhalb Metropolregion
FARBE_NEUTRAL = "#52514e"     # dunkelgrau: neutral
FARBE_GRAU = FARBE_VORHER
FARBE_VIOLETT = FARBE_NACHHER
# Hinweis: FARBE_MEDIAN ist dasselbe Orange wie FARBE_FRAUEN. In Grafiken mit Frauen und Männern
# heben wir andere Linien deshalb mit FARBE_NEUTRAL hervor, damit Orange nur "Frauen" bedeutet.

QUELLE = "CPS März 1994 und 1995 (Einkommen 1993 und 1994)"

# ---------------------------------------------------------------------------
# Pfade & Spaltendefinitionen (relativ zum Paketordner, CWD-unabhängig)
# ---------------------------------------------------------------------------

PAKET_ORDNER = Path(__file__).resolve().parent
PROJEKT_ORDNER = PAKET_ORDNER.parent.parent
CPS_ORDNER = PROJEKT_ORDNER / "data"  # Projektordner/data, steht in .gitignore
LOKALE_DATEIEN = [
    PAKET_ORDNER / "dataset_census_income_kdd" / "census-income.data.gz",
    PAKET_ORDNER / "dataset_census_income_kdd" / "census-income.data",
]
ZUSATZ_DATEI = PAKET_ORDNER / "zusatzdaten" / "census_zusatz.csv.gz"

# Positionen in den originalen NBER-CPS-Rohdaten (Name, Startspalte, Länge)
# laut cpsmar94.ddf und cpsmar95.ddf.
_CPS_PERSON_GLEICH = [
    ("AAGE", 15, 2), ("AMARITL", 17, 1), ("ASEX", 20, 1), ("AHGA", 22, 2), ("ARACE", 25, 1),
    ("AREORGN", 27, 2), ("HHDREL", 34, 1), ("HHDFMX", 37, 2), ("MARSUPWT", 66, 8), ("ACLSWKR", 109, 1),
    ("AHRSPAY", 131, 4), ("AWKSTAT", 149, 1), ("AMJIND", 155, 2), ("ADTINK", 157, 2), ("AMJOCC", 159, 2),
    ("ADTOCC", 161, 2), ("WKSWORK", 171, 2), ("NOEMP", 226, 1), ("SEOTR", 249, 1), ("DIVVAL", 393, 5),
    ("FILESTAT", 657, 1), ("CAPGAIN", 689, 5), ("GAPLOSS", 694, 4), ("PENATVTY", 722, 3),
    ("PEMNTVTY", 725, 3), ("PEFNTVTY", 728, 3), ("PRCITSHP", 733, 1),
]
_CPS_PERSON_NEU = [("PTOTVAL", 440, 8), ("PEARNVAL", 448, 8), ("HRSWK", 181, 2), ("PERLIS", 468, 1)]
_CPS_HAUSHALT_NEU = [("HG_REG", 39, 1), ("HG_ST60", 40, 2), ("HMSA_R", 57, 1), ("HTOTVAL", 248, 8)]
_CPS_SCHLUESSEL = [
    "year", "AAGE", "ADTINK", "ADTOCC", "AHRSPAY", "CAPGAIN", "GAPLOSS", "DIVVAL",
    "GEWICHT", "NOEMP", "SEOTR", "WKSWORK",
]
_CPS_TEXTSPALTEN = [
    "AMARITL", "ASEX", "AHGA", "ARACE", "AREORGN", "HHDREL", "HHDFMX", "ACLSWKR", "AWKSTAT",
    "AMJIND", "AMJOCC", "FILESTAT", "PENATVTY", "PEMNTVTY", "PEFNTVTY", "PRCITSHP",
]
_CPS_NEUE_NAMEN = {
    "PTOTVAL": "TOTAL_INCOME", "PEARNVAL": "EARNINGS", "HRSWK": "HOURS_PER_WEEK",
    "HG_REG": "REGION", "HG_ST60": "STATE", "PERLIS": "POVERTY_LEVEL",
    "HTOTVAL": "HOUSEHOLD_INCOME", "HMSA_R": "METRO",
}
_CPS_STAATEN = {
    11: "Maine", 12: "New Hampshire", 13: "Vermont", 14: "Massachusetts", 15: "Rhode Island", 16: "Connecticut",
    21: "New York", 22: "New Jersey", 23: "Pennsylvania", 31: "Ohio", 32: "Indiana", 33: "Illinois",
    34: "Michigan", 35: "Wisconsin", 41: "Minnesota", 42: "Iowa", 43: "Missouri", 44: "North Dakota",
    45: "South Dakota", 46: "Nebraska", 47: "Kansas", 51: "Delaware", 52: "Maryland",
    53: "District Of Columbia", 54: "Virginia", 55: "West Virginia", 56: "North Carolina",
    57: "South Carolina", 58: "Georgia", 59: "Florida", 61: "Kentucky", 62: "Tennessee", 63: "Alabama",
    64: "Mississippi", 71: "Arkansas", 72: "Louisiana", 73: "Oklahoma", 74: "Texas", 81: "Montana",
    82: "Idaho", 83: "Wyoming", 84: "Colorado", 85: "New Mexico", 86: "Arizona", 87: "Utah", 88: "Nevada",
    91: "Washington", 92: "Oregon", 93: "California", 94: "Alaska", 95: "Hawaii",
}

SPALTEN_LOKAL = [
    "AGE", "CLASS_OF_WORKER", "INDUSTRY_CODE", "OCCUPATION_CODE", "EDUCATION",
    "WAGE_PER_HOUR", "ENROLLED_IN_EDU", "MARITAL_STATUS", "MAJOR_INDUSTRY",
    "MAJOR_OCCUPATION", "RACE", "HISPANIC_ORIGIN", "SEX", "LABOR_UNION_MEMBER",
    "UNEMPLOYMENT_REASON", "EMPLOYMENT_STATUS", "CAPITAL_GAINS", "CAPITAL_LOSSES",
    "DIVIDENDS", "TAX_FILER_STATUS", "PREV_REGION", "PREV_STATE",
    "HOUSEHOLD_STAT_DETAILED", "HOUSEHOLD_SUMMARY", "WEIGHT", "MIGRATION_MSA",
    "MIGRATION_REG", "MIGRATION_WITHIN_REG", "SAME_HOUSE_1YR", "MIGRATION_SUNBELT",
    "NUM_EMPLOYEES", "PARENTS_PRESENT", "BIRTH_COUNTRY_FATHER", "BIRTH_COUNTRY_MOTHER",
    "BIRTH_COUNTRY_SELF", "CITIZENSHIP", "SELF_EMPLOYED", "VET_QUESTIONNAIRE",
    "VETERANS_BENEFITS", "WEEKS_WORKED", "YEAR", "INCOME",
]

SPALTEN_UMBENENNUNG = {
    "AAGE": "AGE",
    "ACLSWKR": "CLASS_OF_WORKER",
    "ADTINK": "INDUSTRY_CODE",
    "ADTOCC": "OCCUPATION_CODE",
    "AHGA": "EDUCATION",
    "AHSCOL": "ENROLLED_IN_EDU",
    "AMARITL": "MARITAL_STATUS",
    "AMJIND": "MAJOR_INDUSTRY",
    "AMJOCC": "MAJOR_OCCUPATION",
    "ARACE": "RACE",
    "AREORGN": "HISPANIC_ORIGIN",
    "ASEX": "SEX",
    "AUNMEM": "LABOR_UNION_MEMBER",
    "AUNTYPE": "UNEMPLOYMENT_REASON",
    "AWKSTAT": "EMPLOYMENT_STATUS",
    "CAPGAIN": "CAPITAL_GAINS",
    "GAPLOSS": "CAPITAL_LOSSES",
    "DIVVAL": "DIVIDENDS",
    "FILESTAT": "TAX_FILER_STATUS",
    "GRINREG": "PREV_REGION",
    "GRINST": "PREV_STATE",
    "HHDFMX": "HOUSEHOLD_STAT_DETAILED",
    "HHDREL": "HOUSEHOLD_SUMMARY",
    "MARSUPWRT": "WEIGHT",
    "MIGMTR1": "MIGRATION_MSA",
    "MIGMTR3": "MIGRATION_REG",
    "MIGMTR4": "MIGRATION_WITHIN_REG",
    "MIGSAME": "SAME_HOUSE_1YR",
    "MIGSUN": "MIGRATION_SUNBELT",
    "NOEMP": "NUM_EMPLOYEES",
    "PARENT": "PARENTS_PRESENT",
    "PEFNTVTY": "BIRTH_COUNTRY_FATHER",
    "PEMNTVTY": "BIRTH_COUNTRY_MOTHER",
    "PENATVTY": "BIRTH_COUNTRY_SELF",
    "PRCITSHP": "CITIZENSHIP",
    "SEOTR": "SELF_EMPLOYED",
    "VETQVA": "VET_QUESTIONNAIRE",
    "VETYN": "VETERANS_BENEFITS",
    "WKSWORK": "WEEKS_WORKED",
    "AHRSPAY": "WAGE_PER_HOUR",
    "year": "YEAR",
    "income": "INCOME",
}

BILDUNG = [
    "Children",
    "Less than 1st grade",
    "1st 2nd 3rd or 4th grade",
    "5th or 6th grade",
    "7th and 8th grade",
    "9th grade",
    "10th grade",
    "11th grade",
    "12th grade no diploma",
    "High school graduate",
    "Some college but no degree",
    "Associates degree-occup /vocational",
    "Associates degree-academic program",
    "Bachelors degree(BA AB BS)",
    "Masters degree(MA MS MEng MEd MSW MBA)",
    "Prof school degree (MD DDS DVM LLB JD)",
    "Doctorate degree(PhD EdD)",
]

ARMUT = [
    "Below poverty line",
    "100-124% of poverty line",
    "125-149% of poverty line",
    "150%+ of poverty line",
]


# ---------------------------------------------------------------------------
# Plot-Setup
# ---------------------------------------------------------------------------

def setup_plots() -> None:
    """Setzt die einheitlichen Plot-Defaults für alle Notebooks."""
    sns.set_theme(style="whitegrid")
    plt.rcParams["figure.figsize"] = (7.5, 4.2)
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11


def quelle(n=None, zusatz: str = "", fig=None) -> None:
    """Schreibt Fallzahl und Datenquelle als graue Fusszeile unter die Grafik (Checkliste VL08b).

    n: Zahl (wird als "n = 12'345" formatiert) oder fertiger Text, zusatz: weitere Angaben zur Datenbasis.
    """
    fig = fig if fig is not None else plt.gcf()
    teile = []
    if n is not None:
        teile.append(n if isinstance(n, str) else f"n = {zahl(n)}")
    if zusatz:
        teile.append(zusatz)
    text = ", ".join(teile)
    text = f"{text}. Quelle: {QUELLE}" if text else f"Quelle: {QUELLE}"
    fig.text(0.01, -0.02, text, fontsize=8, color="#555555", va="top", ha="left")


# ---------------------------------------------------------------------------
# Daten laden und bereinigen
# ---------------------------------------------------------------------------

def lade_census_roh(verbose: bool = True) -> pd.DataFrame:
    """Lädt den rohen Census-Income-KDD-Datensatz (199'523 Zeilen, 42 Spalten).

    Reihenfolge:
    1. Lokale komprimierte Kopie im Repository (``census-income.data.gz``) bzw.
       unkomprimierte Kopie (``census-income.data``) — komplett offline.
    2. Automatischer Online-Fallback über ``ucimlrepo.fetch_ucirepo(id=117)``,
       falls keine lokale Datei vorhanden ist.
    """
    lokale_datei = next((p for p in LOKALE_DATEIEN if p.exists()), None)

    if lokale_datei is not None:
        census = pd.read_csv(
            lokale_datei,
            header=None,
            names=SPALTEN_LOKAL,
            skipinitialspace=True,
            keep_default_na=False,
            na_values=["?"],
        )
        quelle = f"Lokale Kopie ({lokale_datei.name})"
    else:
        from ucimlrepo import fetch_ucirepo

        census_income_kdd = fetch_ucirepo(id=117)
        census = census_income_kdd.data.features.join(census_income_kdd.data.targets)
        census = census.rename(columns=SPALTEN_UMBENENNUNG)
        quelle = "UCI Repository (Online-Fallback via ucimlrepo, ID 117)"

    # Leerzeichen bei allen Textspalten entfernen und INCOME-Schreibweise vereinheitlichen
    text_spalten = census.select_dtypes(exclude="number").columns
    census[text_spalten] = census[text_spalten].apply(lambda s: s.str.strip())
    census["INCOME"] = census["INCOME"].replace({"- 50000.": "-50000"})

    if verbose:
        print(f"Quelle: {quelle}")
        print(f"Rows: {census.shape[0]}, Columns: {census.shape[1]}")

    return census


def _cps_felder(zeile: str, spalten: list[tuple[str, int, int]]) -> list[str]:
    return [zeile[start - 1 : start - 1 + laenge].strip() for _, start, laenge in spalten]


def _cps_lesen(jahr: str, cps_ordner: Path) -> pd.DataFrame:
    """Liest alle Personen einer NBER-CPS-Originaldatei samt Haushaltswerten."""
    # cpsmar94.zip hat ein fehlerhaftes Zusatzfeld im Zip-Verzeichnis, das Python sonst ablehnt.
    # Die Daten selbst prüft zipfile trotzdem über die CRC-Prüfsumme.
    zipfile.ZipInfo._decodeExtra = lambda self, *args, **kwargs: None
    zeilen = []
    haushalt: list[str] = []
    with zipfile.ZipFile(cps_ordner / f"cpsmar{jahr}.zip") as z, z.open(f"cpsmar{jahr}.dat") as datei:
        for roh in datei:
            zeile = roh.decode("ascii")
            if zeile[0] == "1":  # Haushalt, gilt für alle Personen danach
                haushalt = _cps_felder(zeile, _CPS_HAUSHALT_NEU)
            elif zeile[0] == "3":  # Person
                zeilen.append(_cps_felder(zeile, _CPS_PERSON_GLEICH + _CPS_PERSON_NEU) + haushalt)
    namen = [s[0] for s in _CPS_PERSON_GLEICH + _CPS_PERSON_NEU + _CPS_HAUSHALT_NEU]
    df = pd.DataFrame(zeilen, columns=namen).apply(pd.to_numeric)
    df["year"] = int(jahr)
    return df


def erzeuge_zusatzdaten(
    census_raw: pd.DataFrame | None = None,
    zusatz_datei: Path | None = None,
    cps_ordner: Path | None = None,
    timeout: int = 30,
    verbose: bool = True,
) -> pd.DataFrame:
    """Online-Fallback: lädt die NBER-CPS-Dateien (1994/1995) herunter, ordnet jede UCI-Zeile
    zu und speichert die 8 Zusatzspalten als ``census_zusatz.csv.gz``.
    """
    ziel = ZUSATZ_DATEI if zusatz_datei is None else Path(zusatz_datei)
    roh_ordner = CPS_ORDNER if cps_ordner is None else Path(cps_ordner)
    roh_ordner.mkdir(parents=True, exist_ok=True)
    ziel.parent.mkdir(parents=True, exist_ok=True)

    # 1) Original-Dateien von NBER herunterladen, falls sie noch fehlen
    for jahr in ("94", "95"):
        datei = roh_ordner / f"cpsmar{jahr}.zip"
        if not datei.exists():
            if verbose:
                print(f"Online-Fallback: Lade {datei.name} von NBER herunter ...")
            anfrage = urllib.request.Request(
                f"https://data.nber.org/cps/cpsmar{jahr}.zip",
                headers={"User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(anfrage, timeout=timeout) as antwort:
                inhalt = antwort.read()
            datei.write_bytes(inhalt)

    cps = pd.concat([_cps_lesen("94", roh_ordner), _cps_lesen("95", roh_ordner)], ignore_index=True)
    cps["GEWICHT"] = cps["MARSUPWT"]  # Gewicht in Cents, ohne Dezimalstellen
    cps["PID"] = np.arange(len(cps))

    # UCI mit Original-Spaltennamen (aus census_raw oder frisch geladen)
    roh = lade_census_roh(verbose=False) if census_raw is None else census_raw
    rueck_umbenennung = {v: k for k, v in SPALTEN_UMBENENNUNG.items()}
    uci = roh.rename(columns=rueck_umbenennung).copy()
    uci["ROW"] = np.arange(len(uci))
    uci["GEWICHT"] = (uci["MARSUPWRT"] * 100).round().astype(int)
    if verbose:
        print(f"UCI: {len(uci)} Zeilen, CPS-Original: {len(cps)} Personen")

    # 2) Kandidaten: alle CPS-Personen mit denselben Zahlenwerten
    kandidaten = uci[["ROW"] + _CPS_SCHLUESSEL + _CPS_TEXTSPALTEN].merge(
        cps[["PID"] + _CPS_SCHLUESSEL + _CPS_TEXTSPALTEN],
        on=_CPS_SCHLUESSEL,
        suffixes=("", "_CPS"),
    )
    anzahl = kandidaten.groupby("ROW").size()
    if verbose:
        print(f"UCI-Zeilen mit mindestens einem Kandidaten: {len(anzahl)}, davon genau einem: {(anzahl == 1).sum()}")

    # 3) Text -> Code aus den eindeutigen Treffern lernen, dann passende Textspalten zählen
    eindeutig = kandidaten[kandidaten.groupby("ROW")["ROW"].transform("size") == 1]
    punkte = 0
    for spalte in _CPS_TEXTSPALTEN:
        text_zu_code = eindeutig.groupby(["year", spalte])[spalte + "_CPS"].agg(lambda s: s.mode().iloc[0])
        code = pd.MultiIndex.from_arrays([kandidaten["year"], kandidaten[spalte]]).map(text_zu_code)
        punkte = punkte + (code == kandidaten[spalte + "_CPS"]).astype(int)
    kandidaten["PUNKTE"] = punkte

    beste = kandidaten[kandidaten["PUNKTE"] == kandidaten.groupby("ROW")["PUNKTE"].transform("max")]
    beste = beste[["ROW", "PID"]].merge(cps, on="PID")

    gruppen = beste.groupby("ROW")[list(_CPS_NEUE_NAMEN)]
    zusatz = gruppen.first().where(gruppen.nunique() <= 1).rename(columns=_CPS_NEUE_NAMEN).reindex(uci["ROW"])

    zusatz["REGION"] = zusatz["REGION"].map({1: "Northeast", 2: "Midwest", 3: "South", 4: "West"})
    zusatz["METRO"] = zusatz["METRO"].map({
        1: "Metropolitan area", 2: "Outside metropolitan area", 3: "Not identifiable",
    })
    zusatz["POVERTY_LEVEL"] = zusatz["POVERTY_LEVEL"].map({
        1: "Below poverty line", 2: "100-124% of poverty line",
        3: "125-149% of poverty line", 4: "150%+ of poverty line",
    })
    zusatz["STATE"] = zusatz["STATE"].map(_CPS_STAATEN)

    # 4) Speichern, mit Alter und Gewicht als Kontrollspalten
    zusatz.insert(0, "CHECK_AGE", uci["AAGE"].to_numpy())
    zusatz.insert(1, "CHECK_WEIGHT", uci["MARSUPWRT"].to_numpy())
    zusatz.to_csv(ziel, index_label="ROW")
    if verbose:
        print(f"UCI-Zeilen mit exaktem Einkommen: {zusatz['TOTAL_INCOME'].notna().sum()}")
        print(f"Gespeichert: {ziel}")
    return zusatz


def lade_zusatzdaten(
    census_raw: pd.DataFrame | None = None,
    zusatz_datei: Path | None = None,
    neu_erzeugen: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Lädt ``census_zusatz.csv.gz`` lokal; erzeugt sie per NBER-Online-Fallback, falls sie fehlt."""
    pfad = ZUSATZ_DATEI if zusatz_datei is None else Path(zusatz_datei)
    if neu_erzeugen or not pfad.exists():
        return erzeuge_zusatzdaten(census_raw=census_raw, zusatz_datei=pfad, verbose=verbose)
    zusatz = pd.read_csv(pfad, index_col="ROW")
    if verbose:
        print(f"Zusatzdaten geladen: Lokale Kopie ({pfad.name}), {zusatz['TOTAL_INCOME'].notna().sum()} Zeilen mit exaktem Einkommen")
    return zusatz


def bereinige_census(
    census_raw: pd.DataFrame,
    zusatz_datei: Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Wendet alle Bereinigungsschritte aus NB01 (Abschnitt 5) an und ergänzt die 8 CPS-Spalten."""
    census = census_raw.copy()

    # 1) Migrationsblock 1995 wurde nicht erhoben, auch wo "Not in universe" steht (NB01, 3.2)
    jahr_95 = census["YEAR"] == 95
    census.loc[jahr_95, ["SAME_HOUSE_1YR", "PREV_REGION"]] = np.nan

    # 2) Die Bundesstaaten passen nicht zur Region, die Spalte verwenden wir nicht (NB01, 3.3)
    census = census.drop(columns="PREV_STATE")

    # 3) Stundenlohn: 0 bei Erwerbstätigen heisst "nicht erfasst" (NB01, 3.2), Einheit ist Cents (4.2)
    nicht_erfasst = (census["WEEKS_WORKED"] > 0) & (census["WAGE_PER_HOUR"] == 0)
    census["WAGE_PER_HOUR"] = census["WAGE_PER_HOUR"].astype(float).where(~nicht_erfasst) / 100

    # 4) Antwortausfall bei der hispanischen Herkunft (NB01, 3.2)
    census["HISPANIC_ORIGIN"] = census["HISPANIC_ORIGIN"].replace({"Do not know": np.nan, "NA": np.nan})

    # 5) Geburtsländer nicht imputieren, sondern als eigene Kategorie führen (NB01, 3.4 und 3.7)
    census["BIRTH_COUNTRY_SELF"] = census["BIRTH_COUNTRY_SELF"].fillna("Foreign, Unknown")
    for spalte in ("BIRTH_COUNTRY_FATHER", "BIRTH_COUNTRY_MOTHER"):
        census[spalte] = census[spalte].fillna("Unknown")

    # 6) Messniveau im Datentyp festhalten, damit pandas keine unzulässigen Mittelwerte rechnet
    census["EDUCATION"] = census["EDUCATION"].astype(pd.CategoricalDtype(BILDUNG, ordered=True))
    census["NUM_EMPLOYEES"] = census["NUM_EMPLOYEES"].astype(pd.CategoricalDtype(list(range(7)), ordered=True))
    for spalte in ("INDUSTRY_CODE", "OCCUPATION_CODE", "SELF_EMPLOYED", "VETERANS_BENEFITS"):
        census[spalte] = census[spalte].astype("category")

    # 7) Neue Spalten aus den originalen CPS-Dateien (lokal aus census_zusatz.csv.gz,
    #    mit automatischem NBER-Online-Fallback falls die Datei fehlt)
    zusatz = lade_zusatzdaten(census_raw=census_raw, zusatz_datei=zusatz_datei, verbose=False)
    assert (zusatz["CHECK_AGE"].to_numpy() == census["AGE"].to_numpy()).all(), "Zusatzdaten passen nicht zu census"
    assert np.allclose(zusatz["CHECK_WEIGHT"].to_numpy(), census["WEIGHT"].to_numpy()), "Zusatzdaten passen nicht zu census"
    census = census.join(zusatz.drop(columns=["CHECK_AGE", "CHECK_WEIGHT"]))
    census["POVERTY_LEVEL"] = census["POVERTY_LEVEL"].astype(pd.CategoricalDtype(ARMUT, ordered=True))

    # Kontrolle: Eine Bildungskategorie, die nicht in BILDUNG steht, würde still zu NaN werden
    assert census["EDUCATION"].notna().all(), "Unbekannte Kategorie in EDUCATION"

    if verbose:
        print(f"census (bereinigt): {census.shape[0]} Zeilen, {census.shape[1]} Spalten")
        print(f"census_raw:         {census_raw.shape[0]} Zeilen, {census_raw.shape[1]} Spalten\n")
        fehlend = census.isna().sum()
        print("Fehlende Werte nach der Bereinigung:")
        print(fehlend[fehlend > 0].sort_values(ascending=False))

    return census


def lade_census(verbose: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lädt und bereinigt den Datensatz in einem Schritt. Gibt ``(census, census_raw)`` zurück."""
    census_raw = lade_census_roh(verbose=verbose)
    census = bereinige_census(census_raw, verbose=verbose)
    return census, census_raw


# ---------------------------------------------------------------------------
# Gemeinsame Formatierungs- und Statistik-Hilfsfunktionen
# ---------------------------------------------------------------------------

def zahl(x: float, stellen: int = 0) -> str:
    """Formatiert Zahlen mit Schweizer Apostroph als Tausendertrennzeichen."""
    return f"{x:,.{stellen}f}".replace(",", "'")


def prozent(x: float, stellen: int = 1) -> str:
    """Formatiert einen Anteil in [0, 1] als Prozentangabe (z. B. 0.728 -> '72.8 %')."""
    return f"{100 * x:.{stellen}f} %"


def p_text(p: float) -> str:
    """Formatiert einen p-Wert kompakt für Tabellen und Plots."""
    return "< 1e-300" if p == 0 else f"{p:.2g}"


def p_satz(p: float) -> str:
    """Formatiert einen p-Wert für den Fliesstext (mit 'p =' bzw. 'p <')."""
    return "p < 1e-300" if p == 0 else f"p = {p:.2g}"


def gewichtetes_quantil(werte, gewichte, p: float) -> float:
    """Berechnet ein gewichtetes Quantil p in [0, 1]."""
    werte_arr = np.asarray(werte, dtype=float)
    gew_arr = np.asarray(gewichte, dtype=float)
    reihenfolge = np.argsort(werte_arr)
    kumuliert = np.cumsum(gew_arr[reihenfolge])
    return float(werte_arr[reihenfolge][np.searchsorted(kumuliert, kumuliert[-1] * p)])


def gew_median(werte, gewichte) -> float:
    """Berechnet den gewichteten Median."""
    return gewichtetes_quantil(werte, gewichte, 0.5)


def gew_anteil(maske, gewichte) -> float:
    """Berechnet einen gewichteten Anteil (zwischen 0 und 1)."""
    return float(np.average(maske, weights=gewichte))


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Berechnet das Wilson-Konfidenzintervall für einen Anteil k / n."""
    ki = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=1 - alpha, method="wilson")
    return float(ki.low), float(ki.high)


def p_a_groesser(a, b) -> float:
    """Wahrscheinlichkeit P(A > B) aus dem Mann-Whitney-U-Test (inkl. halber Ties)."""
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").statistic / (len(a) * len(b)))


def haushalts_bootstrap(
    haushalt,
    kennzahl: Callable[[np.ndarray], float],
    wiederholungen: int = 1000,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Cluster-Bootstrap über ganze Haushalte (zieht ganze Schlüssel mit Zurücklegen)."""
    generator = np.random.default_rng(SEED) if rng is None else rng
    haushalt_arr = np.asarray(haushalt)
    reihenfolge = np.argsort(haushalt_arr, kind="stable")
    _, start, anzahl = np.unique(haushalt_arr[reihenfolge], return_index=True, return_counts=True)
    ergebnisse = np.empty(wiederholungen, dtype=float)
    for i in range(wiederholungen):
        gezogen = generator.integers(0, len(start), len(start))
        n_je = anzahl[gezogen]
        versatz = np.repeat(np.cumsum(n_je) - n_je, n_je)
        zeilen = reihenfolge[np.repeat(start[gezogen], n_je) + np.arange(n_je.sum()) - versatz]
        ergebnisse[i] = kennzahl(zeilen)
    return ergebnisse

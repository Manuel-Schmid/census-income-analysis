# Census-Income (KDD) Analyse

Der Datensatz [Census-Income (KDD)](https://archive.ics.uci.edu/dataset/117/census+income+kdd) enthält demografische und arbeitsbezogene US-Volkszählungsdaten aus den Jahren 1994 und 1995, die von dem U.S. Census Bureau erhoben wurden. Er wird in der Informatik und im Bereich Machine Learning oft als Benchmark-Datenbank genutzt, um vorherzusagen, ob das Einkommen einer Person über oder unter 50'000 USD liegt.

## 1. Notebooks ausführen & Datenbasis (Offline-first mit Online-Fallback)
1. Umgebung installieren: `uv sync`
2. Die Notebooks in `src/statistics_project/dataset_analysis_notebooks/` in beliebiger Reihenfolge ausführen, jedes Notebook von oben nach unten.
3. **Komplett offline ausführbar:** Alle benötigten Daten liegen komprimiert direkt im Repository:
   * **Basisdatensatz:** `src/statistics_project/dataset_census_income_kdd/census-income.data.gz` (~6.0 MB, identisch zum UCI-KDD-Datensatz ID 117)
   * **Zusatzspalten aus den CPS-Originaldateien:** `src/statistics_project/zusatzdaten/census_zusatz.csv.gz` (~3.5 MB, 8 Spalten aus Abschnitt 6)
4. **Automatischer Online-Fallback (beide Datensätze in `helpers.py`):**
   * Fehlt `census-income.data.gz`, lädt `lade_census_roh()` den Basisdatensatz automatisch über `ucimlrepo` (ID 117) aus dem Internet nach.
   * Fehlt `census_zusatz.csv.gz`, lädt `bereinige_census()` / `lade_zusatzdaten()` automatisch die originalen NBER-CPS-Dateien (`cpsmar94.zip` / `cpsmar95.zip`, ~38 MB in `data/`) herunter und erzeugt die Zusatzdatei neu (`erzeuge_zusatzdaten()`). In `NB01.ipynb` (Abschnitt 5.1) lässt sich die Neuzuordnung auch manuell mit `neu_erzeugen=True` auslösen.

### Gemeinsames Hilfsmodul (`src/statistics_project/helpers.py`)
Wiederkehrender Code ist zentral in `src/statistics_project/helpers.py` ausgelagert und wird von allen Notebooks eingebunden:
* **Daten laden & bereinigen:** `lade_census_roh()` (lokal zuerst, sonst Online-Fallback über `ucimlrepo`), `lade_zusatzdaten()` / `erzeuge_zusatzdaten()` (lokal zuerst, sonst Online-Fallback über NBER), `bereinige_census()` (alle 7 Bereinigungsschritte inkl. Join und Kontroll-Asserts) sowie `lade_census()`
* **Konventionen & Stil:** einheitlicher Zufalls-Seed (`SEED = 2001`), Plot-Defaults (`setup_plots()`) und gemeinsame Farbpalette (`FARBE_*`)
* **Statistik- & Formatierungshilfen:** `zahl()`, `prozent()`, `p_text()`, `p_satz()`, `gewichtetes_quantil()`, `gew_median()`, `gew_anteil()`, `wilson()`, `p_a_groesser()`, `haushalts_bootstrap()`

### Übersicht der Notebooks
| Notebook | Schwerpunkt / Vorlesungsbezug |
|---|---|
| `NB01.ipynb` | Einführung, Messniveaus, Bias, Gewichtung, Missing Values, Bereinigung & CPS-Zusatzdaten (VL01) |
| `NB02.ipynb` | Deskriptive Statistik und Verteilungsdiagnostik (VL02) |
| `NB03.ipynb` | Robuste Verteilungsdiagnostik und Ausreisserregeln (VL03) |
| `NB04.ipynb` | Korrelation, Zusammenhang und Drittvariablen (VL04) |
| `Diverse_Plots_Einkommen.ipynb` | Explorative Grafiken zu Einkommen, Armut, Arbeitszeit und Lohnlücke |
| `NB05.ipynb` | Konfidenzintervalle, Haushalts-Cluster-Bootstrap und Hypothesentests (VL06/VL07) |
| `NB06.ipynb` | A/B-Test-Logik, Permutationstests, Effektgrössen und Experiment-Design (VL09) |
| `NB07.ipynb` | Mehr als zwei Gruppen: Rangtests, ANOVA, Kruskal-Wallis und multiples Testen (VL10) |
| `NB08.ipynb` | Einfache lineare Regression, Residuendiagnostik und abschnittsweise Geraden (VL10a) |
| `Extra_Beruf_und_Familie.ipynb` | Vertiefung zu Beruf, Branche und Zivilstand: Chi-Quadrat (grosse Tabelle), Cramérs V und Untergruppen (VL11) |

## 2. Bedeutung KDD
KDD steht für Knowledge Discovery in Databases. Es bezeichnet den gesamthaften, wissenschaftlichen Prozess des Findens von nützlichen Mustern und Erkenntnissen in grossen Datenmengen.


<!-- ## 1. Kontext & Zielstellung
Der Datensatz basiert auf den Erhebungen der jährlichen demografischen Befragung des **US Census Bureau** (Current Population Survey, Jahre 1994 und 1995). Ziel der Datenanalyse bzw. des Machine-Learning-Modells ist eine **binäre Klassifikation**: Es soll vorhergesagt werden, ob das jährliche Einkommen einer Person unter oder über $50.000 liegt (`INCOME`). -->

## 3. Umfang & Struktur
* **Stichprobengrösse:** $N = 199.523$ Beobachtungen (Zeilen)
* **Anzahl Merkmale:** 42 Spalten (41 Prädiktoren + 1 Zielvariable)
* **Zielvariable (`INCOME`):** Binär (Klassen: höchstens bzw. mehr als $50.000/Jahr)
* **Nach der Bereinigung (NB01, Abschnitt 5):** 49 Spalten, darunter 8 neue Spalten aus den originalen CPS-Daten (siehe Abschnitt 6)

## 4. Verwendete Spaltennamen
Im Notebook werden die technischen UCI-Spaltennamen in verständlichere englische Namen umbenannt. Die folgenden Namen werden deshalb in der weiteren Analyse verwendet:

| Ursprünglicher Name | Verwendeter Name | Bedeutung |
|---|---|---|
| `AAGE` | `AGE` | Alter |
| `ACLSWKR` | `CLASS_OF_WORKER` | Klasse der beschäftigten Person |
| `ADTINK` | `INDUSTRY_CODE` | Industriecode |
| `ADTOCC` | `OCCUPATION_CODE` | Berufscode |
| `AHGA` | `EDUCATION` | Bildungsabschluss |
| `AHSCOL` | `ENROLLED_IN_EDU` | Aktueller Schul- oder Ausbildungsbesuch |
| `AMARITL` | `MARITAL_STATUS` | Familienstand |
| `AMJIND` | `MAJOR_INDUSTRY` | Hauptbranche |
| `AMJOCC` | `MAJOR_OCCUPATION` | Hauptberufsgruppe |
| `ARACE` | `RACE` | Ethnie bzw. Rasse |
| `AREORGN` | `HISPANIC_ORIGIN` | Hispanische Herkunft |
| `ASEX` | `SEX` | Geschlecht |
| `AUNMEM` | `LABOR_UNION_MEMBER` | Gewerkschaftsmitgliedschaft |
| `AUNTYPE` | `UNEMPLOYMENT_REASON` | Grund der Arbeitslosigkeit |
| `AWKSTAT` | `EMPLOYMENT_STATUS` | Vollzeit-/Teilzeit- und Erwerbsstatus |
| `CAPGAIN` | `CAPITAL_GAINS` | Kapitalgewinne |
| `GAPLOSS` | `CAPITAL_LOSSES` | Kapitalverluste |
| `DIVVAL` | `DIVIDENDS` | Dividendenerträge |
| `FILESTAT` | `TAX_FILER_STATUS` | Steuerstatus |
| `GRINREG` | `PREV_REGION` | Region des vorherigen Wohnsitzes |
| `GRINST` | `PREV_STATE` | Bundesstaat des vorherigen Wohnsitzes |
| `HHDFMX` | `HOUSEHOLD_STAT_DETAILED` | Detaillierter Haushalts- und Familienstatus |
| `HHDREL` | `HOUSEHOLD_SUMMARY` | Zusammengefasste Haushaltsbeziehung |
| `MARSUPWRT` | `WEIGHT` | Stichprobengewicht |
| `MIGMTR1` | `MIGRATION_MSA` | Veränderung der MSA-Zugehörigkeit |
| `MIGMTR3` | `MIGRATION_REG` | Veränderung der Region |
| `MIGMTR4` | `MIGRATION_WITHIN_REG` | Umzug innerhalb der Region |
| `MIGSAME` | `SAME_HOUSE_1YR` | Gleicher Haushalt wie vor einem Jahr |
| `MIGSUN` | `MIGRATION_SUNBELT` | Frühere Wohnsitzregion Sunbelt |
| `NOEMP` | `NUM_EMPLOYEES` | Anzahl Beschäftigte beim Arbeitgeber |
| `PARENT` | `PARENTS_PRESENT` | Familienmitglieder unter 18 bzw. Elternpräsenz |
| `PEFNTVTY` | `BIRTH_COUNTRY_FATHER` | Geburtsland des Vaters |
| `PEMNTVTY` | `BIRTH_COUNTRY_MOTHER` | Geburtsland der Mutter |
| `PENATVTY` | `BIRTH_COUNTRY_SELF` | Eigenes Geburtsland |
| `PRCITSHP` | `CITIZENSHIP` | Staatsbürgerschaft |
| `SEOTR` | `SELF_EMPLOYED` | Selbstständigkeit |
| `VETQVA` | `VET_QUESTIONNAIRE` | Fragebogen für die Veteranenverwaltung |
| `VETYN` | `VETERANS_BENEFITS` | Veteranenleistungen |
| `WKSWORK` | `WEEKS_WORKED` | Gearbeitete Wochen im Jahr |
| `AHRSPAY` | `WAGE_PER_HOUR` | Stundenlohn |
| `year` | `YEAR` | Erhebungsjahr |
| `income` | `INCOME` | Einkommensklasse |

## 5. Inhaltliche Kategorisierung der Features
Die 41 Prädiktoren lassen sich inhaltlich in folgende Themenblöcke unterteilen:

* **Demografie & Herkunft:** Alter (`AGE`), Geschlecht (`SEX`), Ethnie/Rasse (`RACE`), hispanische Herkunft (`HISPANIC_ORIGIN`), Staatsbürgerschaft (`CITIZENSHIP`) und Geburtsländer (`BIRTH_COUNTRY_SELF`, `BIRTH_COUNTRY_FATHER`, `BIRTH_COUNTRY_MOTHER`).
* **Erwerbstätigkeit & Beruf:** Erwerbsstatus (`EMPLOYMENT_STATUS`), Arbeitsklasse (`CLASS_OF_WORKER`), Branchen- und Berufscodes (`INDUSTRY_CODE`, `OCCUPATION_CODE`, `MAJOR_INDUSTRY`, `MAJOR_OCCUPATION`), gearbeitete Wochen pro Jahr (`WEEKS_WORKED`), Stundenlohn (`WAGE_PER_HOUR`), Betriebsgrösse (`NUM_EMPLOYEES`), Selbstständigkeit (`SELF_EMPLOYED`) und Gewerkschaftsmitgliedschaft (`LABOR_UNION_MEMBER`).
* **Finanzen:** Kapitalgewinne (`CAPITAL_GAINS`), Kapitalverluste (`CAPITAL_LOSSES`), Dividendenerträge (`DIVIDENDS`) und Steuerstatus (`TAX_FILER_STATUS`).
* **Haushalt, Familie & Bildung:** Familienstand (`MARITAL_STATUS`), Haushaltsrolle und -beziehung (`HOUSEHOLD_SUMMARY`, `HOUSEHOLD_STAT_DETAILED`), Elternpräsenz (`PARENTS_PRESENT`), Schulbesuch (`ENROLLED_IN_EDU`) und Bildungsabschluss (`EDUCATION`).
* **Migration:** Wohnsitz im Vorjahr (`SAME_HOUSE_1YR`), Migrationscodes (`MIGRATION_MSA`, `MIGRATION_REG`, `MIGRATION_WITHIN_REG`, `MIGRATION_SUNBELT`) sowie vorherige Region und Bundesstaat (`PREV_REGION`, `PREV_STATE`).
* **Veteranenstatus:** Fragebogen und Leistungen für Veteranen (`VET_QUESTIONNAIRE`, `VETERANS_BENEFITS`).

## 6. Zusätzliche Spalten aus den originalen CPS-Daten
Der UCI-Datensatz ist ein Auszug aus dem March Current Population Survey (CPS) 1994 und 1995. In NB01 (Abschnitt 5.1) ordnen wir jede UCI-Zeile der passenden Person in den originalen CPS-Dateien von [NBER](https://www.nber.org/research/data/current-population-survey-cps-supplements-annual-demographic-file) zu und übernehmen von dort folgende Spalten. Für 99.88 % der Zeilen lässt sich das exakte Einkommen eindeutig bestimmen, und es passt bei allen zur Einkommensklasse aus `INCOME`.

| Neue Spalte | Bedeutung | Original |
|---|---|---|
| `TOTAL_INCOME` | Gesamteinkommen der Person in USD | `PTOTVAL` |
| `EARNINGS` | Einkommen aus Arbeit (Lohn und Selbständigkeit) in USD | `PEARNVAL` |
| `HOURS_PER_WEEK` | Übliche Arbeitsstunden pro Woche | `HRSWK` |
| `REGION` | Region des aktuellen Wohnorts | `HG-REG` |
| `STATE` | Bundesstaat des aktuellen Wohnorts | `HG-ST60` |
| `POVERTY_LEVEL` | Familieneinkommen im Verhältnis zur Armutsgrenze (4 Stufen) | `PERLIS` |
| `HOUSEHOLD_INCOME` | Gesamteinkommen des Haushalts in USD | `HTOTVAL` |
| `METRO` | Wohnort in einer Metropolregion oder nicht | `HMSA-R` |

Einkommen und Arbeitszeit beziehen sich auf das Vorjahr der Befragung (`YEAR` = 94 heisst Einkommen aus 1993).

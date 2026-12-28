# CrocMonster E1 – eigene Inferenz-Engine für Qwen3.6-35B-A3B: Bericht und Aufstellung (Stand 28.12.2026)

Quelle aller Zahlen: `ledger/q14_corpus_model_map.md` (Präregistrierungen und Ergebnisse) und `ledger/WORKLOG.md` (Tagesprotokoll).
Jede Hypothese wurde **vor** der Messung mit Schwelle und Ergebnistabelle festgelegt; verfehlte Schwellen stehen unten als FALSIFIZIERT.

## 1. Ziel

Owner-Ziel: nicht Qwen möglichst originalgetreu auf 17,73 GB abbilden, sondern **mit eigener Mathematik wesentlich weniger neuronale Rechnung**
benötigen – bei gemeinsamer Optimierung von **Modelltreue, Problemlösungsfähigkeit, Speicherbedarf und Ausführungskosten**.
Nur Rust, nur CPU (8 Kerne, Slice 4 Kerne / 8 GB), Produktion (llama.cpp, Port 8095, IQ3_XXS) bleibt unverändert.

## 2. Ergebnis auf einen Blick – bester Punkt: **GQ3T + Kanalauswahl 50 % (`ENG_CH=0.5`)**

| Größe | Original UD-IQ4_XS (BASE) | GQ3R (Ausgangspunkt) | **GQ3T + CH 0.5** |
|---|---|---|---|
| Dateigröße | 17,73 GB | 17,73 GB (in GQ3H 20,58 GB) | **17,73 GB** |
| Treue: KL-Abweichung zum Q8_0-Lehrer (1024 Tok) | 0,0255 | 0,0214 | **0,0246** (≈ BASE, t −0,51) |
| Problemlösung qa_hard ohne Denken | 25/30 | 27/30 | **27/30** |
| Problemlösung qa_hard mit Denken (+DEER) | 30/30 (E1-31) | – | (nicht gemessen) |
| Decode Sekunden pro Token (eigene Engine, n=2, Host belastet) | – | 0,68 | **0,49 (−28 %)** |
| Down-Projektion: gelesene Gewichtszeilen je Token | 100 % | 100 % | **≈ 50 %** |

Treue über 4096 Tokens (E1-44): BASE 0,02527, GQ3R **0,02031** (−20 %, t −4,0), top-1-Übereinstimmung 0,9067 → 0,9165.

## 3. Was eingespart wurde (Zeit, Rechnung, Speicher)

| Hebel | Einsparung | Treue-Kosten | Status |
|---|---|---|---|
| Kanalauswahl an der Down-Projektion (E1-46…E1-48) | **−28 % Zeit/Token**, Down-Lesen −50 %, Experten-Wandzeit −26 % | KLD +13 % ggü. GQ3T voll, ≈ BASE | übernommen (experimentell) |
| Down-Gewichte kanalweise gespeichert (GQ3T, `wq tdown`) | ermöglicht das Überspringen; −12 % Zeit/Token schon ohne Auswahl | keine messbare (t 0,15) | übernommen |
| AVX2-Kern für Down (axpy) | Experten-Zeit 0,28 → 0,17 s (Rückschritt des skalaren Pfads behoben) | keine (bitgleich, `cmp`) | übernommen |
| Gate/Up nur einmal rechnen (Single-Pass) | doppelte Gate/Up-Rechnung entfällt | keine (gleiche Werte) | übernommen |
| hi-Experten aus der Datei entfernt (GQ3H → GQ3T) | −2,85 GB Datei | keine (E1-40b, E1-44) | übernommen; GQ3H bleibt gesichert |
| Dichte Gewichte 8,5 → 4,25 bit, stumpf (E1-50) | −35 % Mixer-Zeit, −8 % Zeit/Token | KLD 0,056 (2,2× BASE) | verworfen |
| Dichte Gewichte 8,5 → 4,25 bit, Hessian-GPTQ (E1-51) | −36 % Mixer-Zeit, −4 % Zeit/Token | KLD 0,034 (1,3× BASE), qa 26/30 | noch nicht übernommen |

## 4. Wie die Modellintelligenz gesteigert wurde

1. **Sauberer gezogene Gewichte (E1-32…E1-41):** Experten aus den BF16-Originalen per GPTQ mit echtem Hessian H = XᵀX (Kalibriertext,
   getrennt vom Testtext) in IQ3_S neu quantisiert, gleiche Größe → KLD −20 %, qa_hard 25 → **27/30**.
2. **Denken mit Budget und frühem Ausstieg (E1-17, E1-20, E1-26, E1-31):** Denkmodus 29/30, mit Absatz-Ausstiegsregel (DEER) **30/30** bei
   146 Tokens mittlerer Antwortlänge. Die 5 Kopfrechenfehler ohne Denken sind kein Gewichtsfehler, sondern fehlende Rechenschritte.
3. **Rechnung dort weglassen, wo sie nicht zählt (E1-46…E1-49):** Pro Token nur die Hälfte der Experten-Kanäle mit dem größten
   Beitrag w·|silu(g)·u| – Problemlösung bleibt 27/30, Zeit −28 %. Jedes Token wird billiger, damit auch jedes Denk-Token.

## 5. Was heute gemacht wurde (28.12.2026), mit Urteil

| Exp. | Frage | Urteil |
|---|---|---|
| E1-44 | Treue gegen Q8_0-Lehrer (Kaggle-CPU) | GQ3R besser als BASE bestätigt |
| E1-42 | weniger Experten (k=6/4), je Schicht k | FALSIFIZIERT: Kosten zu hoch (KLD ×2,4 / ×8,5) |
| E1-45 | k1/k2-Entkopplung (2609.04575) | Schwellen verfehlt; k2=8 am besten |
| E1-46 | Kanalauswahl (Orakel, 2610.37386) | BESTÄTIGT: 50 % Kanäle ≈ volle Treue |
| E1-46b/47 | billigere Bewertungsregeln (nur Gate, ‖d‖, 32er-Gruppen) | alle FALSIFIZIERT |
| E1-47 A | GQ3T (Down kanalweise) | BESTÄTIGT verlustfrei (H-T1), H-T2 knapp verfehlt |
| E1-48 | echte Zeit/Token | BESTÄTIGT −28 % (nach AVX2-Kern) |
| E1-49 | Problemlösung | BESTÄTIGT 27/30 |
| E1-50/50b | dichte Gewichte stumpf runden | FALSIFIZIERT |
| E1-51 | dichte Gewichte mit GPTQ | Matrix-Fehler 4–13× kleiner (BESTÄTIGT), Modell-Treue verfehlt |
| Q9-42-Prüfung | spekulatives Dekodieren in eigener Engine | bleibt zu (Prüfen von 4 Tokens ≈ 3 Schritte) |

Code (alles opt-in, Standardpfad unverändert): Commits 1a186a3, 5b3907e, 9199a9a, e03c19d, 40d95d9, 7d3ec91, 3bc34d6, 15c801d.
Modelle: `/root/q4/model/Qwen3.6-35B-A3B-GQ3T.gguf` (sha256 cd199812…), GQ3H gesichert (sha256 0608cbbb…, Negativ-Eintrag in q14).

## 6. Was exakt noch passieren muss

1. **Dichte Gewichte sequentiell kalibrieren:** H jeder Schicht aus den Eingängen nach Quantisierung der Vorgängerschichten, 16k statt 4k
   Kalibriertokens, Act-Order; Ziel KLD ≤ 0,0255 bei −36 % Mixer-Zeit. Alternativ 6-bit-Gitter (−23 % Bytes).
2. **Gate/Up-Vorauswahl (Stufe B):** Kanäle vor der Gate/Up-Rechnung billig vorhersagen (1-bit-Skizze nach Rotation), damit auch dort
   nur die gebrauchten Zeilen gelesen werden; erwartet −11 % Experten-Bytes.
3. **Denkmodus mit GQ3T + CH 0.5 auf allen 30 Fragen messen** (Ziel 30/30 bei −28 % Zeit/Token gegenüber bisher).
4. **Saubere Tempo-Messung ohne Fremdlast** gegen llama.cpp unter gleichen Bedingungen (bisher n=2 unter Last).
5. **Übernahme in den Server (crocsrv)** erst nach 3 und 4; Produktion bleibt bis dahin unverändert.

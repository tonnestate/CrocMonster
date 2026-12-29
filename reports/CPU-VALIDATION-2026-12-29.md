# CrocMonster — einmalige CPU-only-Validierung

Messung am 29.12.2026 · eine Messsitzung mit drei Varianten, je ein Lauf. Es gab keine Neuentwicklung und keine Änderung an Produktivsystemen.

Die Rohdaten liegen in [`cpu_validation_2026-12-29/`](cpu_validation_2026-12-29/). Hintergrund: [E1-ENGINE-REPORT-2026-12-28.md](E1-ENGINE-REPORT-2026-12-28.md), [E1-AUDIT-2026-12-28.md](E1-AUDIT-2026-12-28.md).

**Kennzeichnung:**
- **[M]** gemessen;
- **[S]** Schätzung, keine Messung;
- **[D]** dokumentierter früherer Messwert.

---

## Ergebnis in fünf Sätzen

1. **Das CPU-only-Ziel ist erreicht.** CrocMonster betreibt ein Sprachmodell mit 35 Mrd. Parametern auf 4 vCPU und höchstens 5,9 GB Speicher, ohne GPU und ohne Cloud [M].
2. **Die Antwortqualität ist besser als beim Standardbetrieb.** CrocMonster beantwortet 29/30 schwere Prüffragen richtig, Standard-llama.cpp mit dem Originalmodell 25/30 [M]. Die eine als falsch gewertete Antwort ist „Vatikanstadt“ statt „Vatikan“, also sachlich richtig.
3. **Die Qualität kostet Rechenzeit.** Je richtiger Antwort braucht CrocMonster 101,8 CPU-Sekunden, Standard-llama.cpp 47,3, also 2,15× so viel [M]. Fünf Fragen mit Denken verbrauchen 65 % der gesamten CPU-Zeit.
4. **Das Geschwindigkeitsziel ist klar verfehlt.**
   - Ziel waren 10 Token/s.
   - Die eigene Engine erzeugt im Median 1,77 Token/s, Standard-llama.cpp 3,30 und llama.cpp mit unseren Laufzeitpatches 3,62 [M].
   - Die eigene Engine dekodiert damit etwa halb so schnell wie llama.cpp.
5. **Die Laufzeitpatches wirken, aber schwächer als vorhergesagt.**
   - Ladezeit 56,8 s → 7,4 s (−87 %), Wandzeit −11,5 %, CPU-Zeit −4,0 % [M]. Das vorab gesetzte Ziel von mindestens −5 % CPU-Zeit wurde verfehlt.
   - Elektrische Energie ist auf dieser Hardware nicht messbar.

---

## 1. Ursprüngliche Designziele und Ergebnis

| Designziel (Quelle) | Ergebnis | Status |
|---|---|---|
| Nur CPU, keine GPU-, Cloud- oder CUDA-Abhängigkeit (README „Engineering constraints“; Architektur §14) | alle drei Varianten nur auf CPU; keine externe Ressource | **erreicht** [M] |
| Qwen3.6-35B-A3B auf 4 Kernen und 8 GB RAM (E1) | Speicherspitze 5 943 MiB in einer 8-GB-cgroup ohne Swap; kein Abbruch | **erreicht** [M] |
| 10 Token/s, Ausbaustufe 20 Token/s (E1-Audit §3; 10 Token/s gelten dort als Untergrenze der Speicherbandbreite) | 1,77 Token/s im Median | **nicht erreicht** [M] |
| Schwere Fragen 30/30 mit Denkbudget (E1-Bericht) | 29/30 nach strenger Regel, 30/30 sachlich | **im Wesentlichen erreicht** [M] |
| Keine falsch-sichere Antwort (E1-57) | sachlich 0; nach strenger Regel 1 (Bewertungsartefakt) | **erreicht** [M] |
| Einmal geprüfte Aufgabenklasse in etwa 1 ms statt etwa 190 s (E1-53) | in diesem Lauf nicht genutzt: der Speicher enthält 44 geprüfte Vorlagen, aber keine passt zu diesen Fragen, und normale Anfragen erreichten den Rechenweg nicht (Korrektur 29.12.: die Angabe „leer“ war ein Messfehler, siehe Reparaturbericht); früher < 0,01 CPU-s je Wiederholung | **nicht erneut geprüft** [D] |
| Dauerhafter Platzbedarf höchstens 100 GB | Modell 17,7 GB, Server 20 MB | **erreicht** [M] |
| 50 % weniger Ressourcen (Q4-Ziel) | Laufzeitpatches −4 % CPU-Zeit; eigene Engine +149 % CPU-Zeit gegenüber dem Standard | **nicht erreicht** [M] |
| SSE2-Grundlinie, Windows und Linux | nur Linux mit AVX2 gemessen | **nicht geprüft** |

## 2. Messaufbau

**Hardware:** virtueller Server mit Intel Broadwell (AVX2, kein AVX-512) und 8 vCPU, unter KVM, geteilt mit Web-, Datenbank- und Maildiensten. Die Host-Auslastung lag während der Anfragen bei 41–89 %.

**Rahmen für alle Varianten:** cgroup mit 4 vCPU (CPUQuota 400 %), 8 GB Speichergrenze, kein Swap. Die Varianten liefen nacheinander, nie gleichzeitig.

**Aufgaben:** 30 feste schwere Kurzfragen aus Rechnen, Logik, Wissen und Zeit, auf Deutsch und Englisch, mit Goldantwort (`items_qa_hard.tsv`).
- Je Frage eine Anfrage über die OpenAI-kompatible HTTP-Schnittstelle, wie im Betrieb.
- Einstellungen: Temperatur 0, höchstens 1 024 Token, nacheinander.

**Bewertung:** Ganzwort-Treffer der Goldantwort. Die Regel wurde vor der Messung festgelegt und nicht nachträglich geändert.

| Variante | Software | Modelldatei | Denken |
|---|---|---|---|
| **A** CrocMonster | eigene Rust-Engine, laufender Versuchsdienst | GQ3T: Experten aus BF16 neu quantisiert, 17,7 GB; Kanalauswahl 50 % | adaptiv: Denken nur bei Sicherheit unter 0,92 |
| **B0** Standard | llama.cpp b9918, ohne unsere Bibliotheken und Patches | UD-IQ3_XXS (Original, 13,2 GB) | aus |
| **B1** Standard + CrocMonster-Laufzeit | dieselbe llama.cpp-Version plus Kaltstart-Plan, Vorab-Laden der Experten, exakte Dot-Kerne, batch-invariante Attention | wie B0 | aus |

**Messgrößen je Anfrage:**
- Wandzeit;
- CPU-Sekunden der cgroup (`cpu.stat`, alle Threads des Dienstes);
- erzeugte Token;
- Decode-Rate laut Server;
- Richtigkeit.

**Je Variante zusätzlich:**
- höchster Speicherstand der cgroup, gesamt und nur anonymer Speicher, im Sekundentakt;
- Ladezeit vom Start bis zur Bereitschaft (`/health`).

**Messgrenze:** Gemessen wird der Inferenzdienst in seiner cgroup. Nicht enthalten sind der Client, der Webserver davor, das Netz und der Leerlauf des Hosts.

**Energie:** Diese VM bietet keine RAPL-Zähler, keine Hardware-Sensoren und kein IPMI. Elektrische Leistung ist hier nicht messbar.

## 3. Ergebnisse

| | A CrocMonster | B0 Standard | B1 Standard + Laufzeit |
|---|---:|---:|---:|
| Richtig (strenge Regel) | **29/30** | 25/30 | 25/30 |
| Summe Wandzeit (s) | 1 104,0 | 456,2 | 403,6 |
| Summe CPU-Sekunden | 2 951,4 | 1 183,7 | 1 136,9 |
| CPU-s je Frage | 98,4 | 39,5 | 37,9 |
| **CPU-s je richtiger Antwort** | 101,8 | 47,3 | **45,5** |
| Antwortzeit Median / 90 % / Maximum (s) | 9,3 / 136,1 / 308,0 | 11,8 / 19,4 / 107,1 | 9,9 / 17,5 / 105,3 |
| Decode-Rate Median (Token/s) | 1,77 | 3,30 | **3,62** |
| Durchsatz (Fragen je Minute, eine Anfrage gleichzeitig) | 1,6 | 3,9 | **4,5** |
| Erzeugte Token gesamt | 1 399 | 356 | 350 |
| Speicherspitze cgroup / davon anonym (MiB) | 5 943 / 5 907 | 7 168 / 973 | 7 163 / 1 043 |
| Ladezeit bis bereit (s) | 8,4 | 56,8 | **7,4** |

**Detailbefunde:**
- **Denken bei A:** in 5 von 30 Fragen, zusammen 708 s und 1 915 CPU-s. Ohne Denken braucht A 41,5 CPU-s je Frage, etwa so viel wie B0 (39,5).
- **Fehler:**
  - B0 und B1 scheitern an denselben 5 Fragen: q02, q12, q22, q24, q26.
  - A löst q02, q12 und q22 mit Denken und q24 ohne Denken, also durch die neu quantisierten Gewichte.
  - Bei q26 antwortet A „Vatikanstadt“; die strenge Ganzwortregel wertet das als falsch.
- **Speicher:** B0 und B1 füllen den 8-GB-Rahmen fast ganz, überwiegend mit dem Seitencache der abgebildeten Modelldatei. A hält 3,5 GB Experten-Cache als anonymen Speicher.

## 4. Zuordnung zu den Optimierungen

| Vergleich | Was sich unterscheidet | gemessener Effekt | Bewertung |
|---|---|---|---|
| B0 → B1 | nur Laufzeitpatches; gleiches Modell, gleiche Engine | Laden −87 %, Wandzeit −11,5 %, CPU −4,0 %; gleiche Treffer | echte, aber kleine Ausführungsersparnis. Der Kaltstart-Plan wirkt deutlich, die Kerne wenig (früher −12 % je Anfrage [D]) |
| B1 → A | eigene Engine, neu quantisierte Gewichte, Kanalauswahl, adaptives Denken | +4 richtige Antworten; CPU je richtiger Antwort 2,2×; Decode 0,49× | Qualitätsgewinn gegen Rechenzeit. Die Einzelanteile sind in dieser Messung nicht trennbar |
| A ohne Denken gegen B0 | Engine und Gewichte, ohne Denkkosten | CPU je Frage 41,5 gegen 39,5; +1 richtige Antwort (q24) | die eigene Engine ist ohne Denken etwa gleich teuer, dekodiert aber langsamer |
| Wiederverwendung geprüfter Aufgaben | in diesem Lauf nicht beteiligt | früher < 0,01 statt 25,6 CPU-s je Wiederholung [D] | Nutzen nur für wiederkehrende, formalisierbare Aufgaben |

Die Prozentwerte verschiedener Zeilen dürfen nicht addiert oder multipliziert werden.

## 5. Energie

- **Gemessen:** keine elektrische Energie. Der messbare Ersatzindikator ist CPU-Sekunden je richtiger Antwort:
  - A: 101,8;
  - B0: 47,3;
  - B1: 45,5.
- **[S] Nur zur Einordnung, keine Messung:** Mit einer angenommenen Spanne von 3–9 W je ausgelasteter vCPU (Mittelwert 4,3 W) ergeben sich je richtiger Antwort:
  - A: etwa 300–920 J;
  - B0: etwa 140–430 J;
  - B1: etwa 140–410 J.

  Dabei fehlen Leerlauf, Speicher, Netzteil und der Anteil der Fremddienste.
- **Für eine belastbare Energieaussage** braucht es einen Rechner mit RAPL-Zählern oder eine Leistungsmessung an der Steckdose bzw. per Redfish.

## 6. Praktischer Nutzen im Infrastrukturbetrieb

**Materialisiert:**
- Ein großes Sprachmodell läuft auf einem Standardserver ohne GPU in 4 vCPU und 8 GB.
- Mit der CrocMonster-Laufzeit startet es in 7–8 s.
- Es gibt keine GPU-Abhängigkeit und keine externe Datenübertragung, was für Betrieb und Datenschutz an Edge-Standorten relevant ist.

**Qualität:**
- Weniger falsche Antworten bei schweren Fragen: 4 von 30 mehr richtig.
- Das ist dort wertvoll, wo ein Fehler teurer ist als Rechenzeit, etwa bei Betriebsassistenz oder Prüfaufgaben.
- Preis: etwa 440 zusätzliche CPU-Sekunden je zusätzlich richtiger Antwort, also (2 951 − 1 184) / 4.

**Nicht materialisiert:**
- Geschwindigkeit: Mit im Median 10 s je Kurzantwort und bis zu 5 Minuten mit Denken ist der Dienst für interaktive Echtzeitanwendungen zu langsam. Für asynchrone Hintergrundaufgaben ist er geeignet.
- Durchsatz: etwa 1,6 Fragen je Minute (A) bis 4,5 (B1) bei einer Anfrage gleichzeitig.
- Effizienz je richtiger Antwort: CrocMonster ist hier schlechter als der Standardbetrieb.

**Was ohne Nachteil sofort übertragbar ist:** die Laufzeitpatches (B1). Sie bringen gleiche Antworten, schnelleren Start und weniger Wandzeit, ohne Codeänderung am Modellserver.

## 7. Grenzen

- **Stichprobe:** je Variante ein Lauf mit 30 Fragen auf einem geteilten Host. Rangfolge und Größenordnung sind belastbar, einzelne Prozentwerte nur auf etwa ±10 %.
- **Fragetyp:** kurze Rechen-, Logik- und Wissensfragen. Lange Kontexte, Dokumentanalyse und echte echte Betriebsdaten sind nicht geprüft.
- **Gleichzeitigkeit:** nur eine Anfrage zur Zeit. Mehrnutzerbetrieb ist nicht gemessen.
- **Modelldateien:** A nutzt eine andere Quantisierung (GQ3T, 17,7 GB) als B0/B1 (IQ3_XXS, 13,2 GB), beide vom selben Grundmodell Qwen3.6-35B-A3B. Der Vergleich B1 → A mischt deshalb Engine-, Gewichts- und Denkeffekte.
- **Bewertung:** Die strenge Ganzwortregel wertet eine sachlich richtige Antwort als falsch („Vatikanstadt“). Sie ist vorab festgelegt und für alle Varianten gleich; B0 und B1 scheitern an dieser Frage ebenfalls.
- **Lokale Änderungen in B0:** Der llama.cpp-Quellbaum von B0 enthält lokale Änderungen für Training, Diagnose und Adapter. Sie sind nur per Umgebungsvariable aktiv und waren in B0 aus.
- **Energie:** nicht messbar (§5).

## 8. Reproduktion

| Datei | Inhalt |
|---|---|
| `items_qa_hard.tsv` | 30 Fragen mit Goldantwort |
| `tc_cv.sh` | Messung je Variante: Anfragen, cgroup-CPU-Zeit, Speicherabtastung, Bewertung |
| `tc_cv_b.sh` | Start der llama.cpp-Varianten in der 8-GB-cgroup, Ladezeit, Stopp |
| `A.tsv`, `B0.tsv`, `B1.tsv` | Rohdaten je Frage |
| `*.load` | Ladezeiten und aktive Optionen |
| `SHA256SUMS` | Prüfsummen |

**Ablauf:**
1. Variante A gegen den laufenden Dienst messen.
2. Den Dienst anhalten.
3. B0 messen.
4. B1 messen.
5. Den Dienst neu starten und die Ladezeit messen.

**Versionen:**
- CrocMonster-Engine: Commit aa6be25;
- llama.cpp: Build 9918 (390c307);
- Compiler: Clang 18.1.8;
- Betriebssystem: Linux 5.15.

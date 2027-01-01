# CrocMonster und RustedDuck — abschließende Systemvalidierung

Messung am 1. Januar 2027. Eine kontrollierte Messsitzung auf dem eingefrorenen Stand **e6efd6f** (CrocMonster, inkl. E1-A2) und
RustedDuck **4c355cd1**. Es wurde nichts neu entwickelt; gemessen wurden nur Größen, die es bisher nicht gab (frühere Messwerte sind als [D] gekennzeichnet).

Rohdaten: [`final_validation_2027-01-01/`](final_validation_2027-01-01/). Vorregistrierung (Arbeitslast, Bewertungsregel, Vorhersagen) vor jedem Lauf im
Projektledger, einschließlich einer datierten Korrektur vor Messbeginn (nur noch nicht gemessene Größen, siehe §7).

**Kennzeichnung:** **[M]** in dieser Sitzung gemessen · **[D]** dokumentierter früherer Messwert · **[A]** aus Code oder Format abgeleitet, nicht gemessen.

---

## Ergebnis in Kürze

Drei getrennte Ergebnisse, alle unter 4 Kernen, 8 GB und ohne Swap [M]:

1. **RustedDuck als eigenständige Datenbank:** TPC-H SF 0,1 mit 22/22 richtigen Ergebnissen, aber 7,4× so viel CPU-Zeit wie DuckDB 2.0.1
   (25,2 gegen 3,4 s), 5,5× so viel Spitzenspeicher und 3,4× so viel Plattenplatz. Auf dem Betriebsbewertungs-Workload besteht RustedDuck die
   Stufen M1 und M2, ist dort 2,3–11× langsamer als DuckDB und scheitert an M0. Die eigenen mathematischen Mechanismen vermeiden alle
   Regelauswertungen der inkrementellen Neubewertung, kosten auf dieser kleinen Eingabe aber mehr Zeit, als sie sparen. **Als konventionelle
   Datenbank ist RustedDuck heute DuckDB unterlegen.**
2. **CrocMonster als eigenständiges CPU-KI-System** (reines Modell mit Denken, Referenz R): 39/42 richtig, 0 falsch, 3 unbeantwortet
   (Denkgrenze erreicht); 27 582 CPU-s, 707 CPU-s je richtiger Antwort, Antwortzeit im Median 167 s; Dekodierung 2,06 Token/s, Prefill 5,3 Token/s.
   **Das Ziel von 10 bzw. 20 Token/s ist klar verfehlt.**
3. **Integriertes System** (CrocMonster mit RustedDuck als Rechen-, Wissens- und Gedächtnisschicht, Variante S):
   - Erstanfragen: 37/42 richtig, 1 falsch, 4 Enthaltungen („keine geprüfte Lösung“); 5 522 CPU-s (**−80 %** gegenüber R), 149 CPU-s je
     richtiger Antwort (−79 %), Median 40 s, erzeugte Token −93 %.
   - Wiederholte Anfragen: 39/42 richtig, 1 falsch, 2 Enthaltungen; 1 657 CPU-s (**−94 %**), 42,5 CPU-s je richtiger Antwort, Median 0,08 s;
     36 von 42 Modellaufrufen vermieden.
   - **Das Ziel „50 % weniger Ressourcen“ ist bei der CPU-Zeit gegenüber dieser Referenz erreicht**, für Erst- und Wiederholungsanfragen.
     Dafür braucht das System mehr Speicher (Spitze 7,2 statt 6,0 GB) und 144 MB dauerhaften Speicherplatz, und es beantwortet bei
     Erstanfragen zwei Aufgaben weniger richtig als die Referenz.


---

## 1. Rahmenbedingungen (für alle Messungen gleich)

- **Hardware:** virtueller Server, Intel Broadwell (AVX2, kein AVX-512), 8 vCPU unter KVM, geteilt mit Web-, Datenbank- und Maildiensten.
- **Grenzen je Lauf:** eigene systemd-Einheit mit CPUQuota 400 % (4 Kerne), MemoryMax 8 GB, MemorySwapMax 0 (kein Swap). Für die Datenbankmessung
  zusätzlich feste Kerne 0–3 (`AllowedCPUs`) und DuckDB mit `SET threads=4`, `memory_limit='6GB'`.
- **KI-Teil:** dasselbe Produkt-Binary (`crocmonster serve`, e6efd6f), dieselbe Modelldatei (Qwen3.6-35B-A3B, Quantisierung GQ3T, 17,7 GB),
  dieselben Einstellungen (ENG_CH=0.5, 4 Threads, Experten-Cache 3500 MB, greedy/Temperatur 0, höchstens 1024 erzeugte Token je Anfrage).
- **Messgrenze:** CPU-Zeit ist der Zähler der gesamten Dienst-Einheit (`cpu.stat`): Modell, RustedDuck-Datenbank, Abruf, Vorverarbeitung und alle
  Threads. Nicht enthalten: Client, Netz außerhalb des Dienstes, Leerlauf des Hosts.
- **Energie:** nicht messbar (keine RAPL-Zähler, keine Sensoren, kein IPMI). Es wird **keine** Energieersparnis aus CPU-Zeit abgeleitet; CPU-Zeit
  ist hier ein Indikator für Ressourceneffizienz.

## 2. Abschluss E1-A2 (native FP16-KV-Speicherung)

Der KV-Cache speichert die bereits auf FP16 gerundeten Werte jetzt als 16-Bit-Werte und weitet sie je Zeile exakt auf f32 auf (F16C auf AVX2,
Software auf SSE2). Das Zustandsformat trägt eine Versionskennung; alte Dateien werden abgewiesen und neu berechnet.

| Kriterium (Audit §9) | Ergebnis | Status |
|---|---|---|
| Attention-Ergebnisse aller Positionen eines 2048-Token-Prompts bitweise gleich | Ausgabe aller 40 Schichten × 2048 Positionen identisch (sha 435f01ae…) [M] | erfüllt |
| 256-Token-Greedy-Ausgabe byteidentisch | AVX2 4/4 Läufe, SSE2 (ENG_SSE2=1) 1/1 = A1-Ausgabe [M] | erfüllt |
| Zustand speichern/laden bitweise, alte Dateien sauber abgewiesen, Rücksetzen (Snapshot) | 9/9 Tests auf AVX2 und SSE2, Negativkontrolle schlägt an [M] | erfüllt |
| RSS bei n ≈ 4096 mindestens 80 MB niedriger | anonymer Speicher bei 4300 Token 531 → 393 MB (−138 MB) [M] | erfüllt |
| SSE2-Pfad byteidentisch | ja; 0,33 Token/s auf SSE2 [M] | erfüllt |

- Gespeicherter Zustand: 86 statt 107 MB bei 1000 Token, 150 statt 234 MB bei 4096 Token [A, Format durch Test geprüft].
- Geschwindigkeit bei kurzem Kontext gegenüber A1 (2,371 Token/s [D]): im Median 2,23 Token/s, Paare −5,7 / −0,7 / −14,6 % unter Fremdlast
  (Host-Last bis 12) [M]. Rechnerisch kostet die Umwandlung unter 0,1 % je Token [A]. Ein Geschwindigkeitsgewinn wird **nicht** beansprucht;
  das Ergebnis ist unentschieden.

## 3. Ergebnis 1 — RustedDuck als eigenständige Datenbank

**Was wessen Technik ist.** RustedDuck ist eine eigene, native Datenbank in Rust (Speicher, WAL, MVCC, SQL-Ausführung). Übernommen sind die
DuckDB-kompatible SQL- und C-Schnittstelle als Kompatibilitätsziel sowie optionale Bibliotheken (Arrow/Parquet für den Datenaustausch).
DuckDB 2.0.1 ist hier die Referenz (Upstream-Technik). Die eigenen **mathematischen Mechanismen** (Zertifikate, exakte rationale Kerne,
beobachtungsäquivalente Schlüsselräume, inkrementeller Abhängigkeitsgraph) werden unten getrennt von der konventionellen Datenbankleistung berichtet.

### 3.1 Konventionelle Datenbankleistung: TPC-H SF 0,1, alle 22 Abfragen

Ein frischer Prozess je Abfrage und Engine, auf Kopien der vorhandenen Datenbanken.

| | RustedDuck | DuckDB 2.0.1 |
|---|---:|---:|
| Korrekte Ergebnisse (Vergleich mit Toleranz 10⁻⁶) | **22/22** gleich [M] | Referenz |
| Abgeschlossen | 22/22 | 22/22 |
| Summe Wandzeit | 25,6 s | 3,2 s |
| Summe CPU-Zeit (user + sys) | 25,2 s | 3,4 s |
| CPU-Verhältnis je Abfrage (Minimum / Median / Maximum) | 2,4× / 4,9× / 25,5× (Q19) | 1× |
| Höchster Speicher eines Prozesses | 349 MB (Q21) | 64 MB |
| Datenbankdateien | 99,8 MB | 29,4 MB |

RustedDuck rechnet alle 22 Abfragen richtig, braucht aber **7,4× so viel CPU-Zeit**, 5,5× so viel Spitzenspeicher und 3,4× so viel Plattenplatz [M].
Die frühere Messung (6,2× bei unterschiedlichen Thread-Grenzen) [D] ist damit unter gleichen Grenzen bestätigt und leicht ungünstiger.

### 3.2 Betriebsbewertungs-Workload (Entscheidungsäquivalenz): Regressions- und Skalierungs-Batch

Gleicher SQL-Text auf beiden Engines; drei Formulierungsstufen von `check.sql` (M0 direkt, M1 beobachtungsäquivalenter Quotient, M2 Schwellenzellen).

| Stufe | RustedDuck | DuckDB 2.0.1 |
|---|---|---|
| M0 | **nicht ausführbar**: „multiway algebraic join requires scalar SUM, COUNT or AVG outputs“ [M] | PASS, 1,9 CPU-s |
| M1 | PASS (34 + 66 Ergebniszeilen), 17,7 CPU-s | PASS, 1,6 CPU-s |
| M2 | PASS, 4,6 CPU-s, 70 MB | PASS, 2,0 CPU-s, 70 MB |

- Die mathematische Umformulierung M1 → M2 senkt die CPU-Zeit von RustedDuck um 74 %; DuckDB profitiert von derselben SQL-Umformulierung nicht
  messbar (1,6 → 2,0 s). Auch in der besten Stufe bleibt RustedDuck 2,3× langsamer als DuckDB [M].
- M0 lief in der Prüfung vom 31.12. mit einer älteren RustedDuck-Version durch [D]; mit 4c355cd1 scheitert die Regressions-Batch an einer
  Einschränkung des algebraischen Mehrfach-Joins. Das ist ein Kompatibilitätsrückschritt, kein Rechenfehler.

### 3.3 Zusätzliche Mechanismen: inkrementelle Neubewertung und Zertifikate

Nicht neu gemessen; vorhandene Belege der Produktfunktion `crocmonster assess` (Stand 30.12.) [D]. Beide Modi liefern exakt das Referenzergebnis.

| Szenario | zertifiziert: Zertifikat + Aufbau + Aktualisierung | exakt ohne Zertifikat | vermiedene Regelauswertungen |
|---|---|---|---|
| 1 (375 geänderte Slots, alle in derselben Zelle) | 0,50 + 0,67 + 0,32 ms = 1,48 ms, 2 888 B | 0,30 + 0,95 ms = 1,25 ms | 1 539 (0 statt 324 + 1 215) |
| 2 (1 geänderter Slot, neue Zelle) | 0,34 + 0,32 + 0,15 ms = 0,81 ms | 0,03 + 0,03 ms = 0,06 ms | 162 (0 statt 81 + 81) |

- Das Zertifikat vermeidet jede Regelauswertung, **kostet aber auf dieser kleinen Eingabe mehr, als es spart** (Szenario 1: +18 %, Szenario 2: 13×).
  Der Nutzen setzt erst bei größeren oder häufig wiederholten Neubewertungen ein; ein Break-even wurde nicht gemessen.
- Vollständige Neuberechnung gegen inkrementelle Neubewertung: die komplette Batch-Prüfung kostet 4,6 CPU-s (M2) [M], eine inkrementelle
  Aktualisierung unter 1 ms [D]. Die beiden Werte messen nicht exakt dieselbe Aufgabe und dürfen nicht als Faktor gelesen werden.
- Für DuckDB gibt es keine inkrementelle SQL-Formulierung; sie wurde nicht neu geschrieben. Der Vergleich ist hier **nicht übertragbar**, weder Gewinn noch Verlust.


## 4. Ergebnis 2 — CrocMonster als eigenständiges CPU-KI-System (Referenz R)

R ist der vorhandene reine Modellpfad desselben Binaries (`CROC_ROUTER=0`): jede Anfrage geht mit Denken an das Modell; Gedächtnis, Fähigkeiten,
Zustands-Cache, Wissensspeicher und exakte Rechenwege sind aus. Die eigene Inferenz-Engine (E1, inkl. A1 und A2) ist dieselbe wie in S.

| Größe | R (42 Anfragen) |
|---|---:|
| Richtig / falsch / unbeantwortet | **39 / 0 / 3** |
| Summe CPU-Zeit (ganze Dienst-Einheit) | 27 582 s |
| CPU-Zeit je richtiger Antwort | 707 s |
| Summe Wandzeit / Median Antwortzeit | 9 364 s / 167 s |
| Modellaufrufe | 42 |
| Prompt-Token / erzeugte Token | 2 776 / 18 165 |
| Prefill / Dekodierung | 5,3 / 2,06 Token/s |
| Speicherspitze der Einheit / davon anonym | 5 987 / 5 785 MiB |
| Dauerhafter Speicherplatz (ohne Modelldatei 17,7 GB) | 16 KB |
| Startzeit bis bereit | 1,1 s (Modell wird bei der ersten Anfrage geladen) |

- Die drei unbeantworteten Anfragen (Bruchterm, Primzahlzählung 10–50, Zahlenfolge) erreichen die Grenze von 1 024 erzeugten Token, ohne das
  Denken abzuschließen (je rund 535 s und 1 490–1 570 CPU-s).
- Kategorien: Rechnen 16/18, Logik 4/5, Zeit 4/4, Wissen 6/6, Sprache 4/4, Fähigkeit 4/4, Dokument 1/1.
- Früher gemessen [D]: A1 erhöhte die Dekodierung auf 2,37 Token/s; Standard-llama.cpp dekodierte am 29.12. 3,30 Token/s mit einer anderen
  Quantisierung. Die eigene Engine bleibt langsamer als llama.cpp.


## 5. Ergebnis 3 — Integriertes System (S) gegen die Referenz (R)

S ist dasselbe Binary mit eingeschalteter Steuerung: exakte Rechenwege und Textaufgaben in RustedDuck, native Absichten, Wörterbuch,
Formalisierung mit zwei übereinstimmenden Lesarten, Wissens- und Webabruf, adaptives Denken (nur bei Konfidenz < 0,92), Antwort-Memo und
Zustands-Cache. Die Datenhaltung startet leer bis auf den Fähigkeitsspeicher der TC-008-Abnahme. Erstdurchlauf S1 und Wiederholung S2 laufen in
derselben Reihenfolge; zwischen ihnen wird der Dienst neu gestartet (Persistenz eingeschlossen).

| Größe | R | S1 Erstanfragen | S2 Wiederholung |
|---|---:|---:|---:|
| Richtig / falsch / unbeantwortet | 39 / 0 / 3 | 37 / 5 / 0 | 39 / 3 / 0 |
| davon Enthaltungen („keine geprüfte Lösung“, nach Vorabregel falsch) | — | 4 | 2 |
| Summe CPU-Zeit | 27 582 s | **5 522 s (−80,0 %)** | **1 657 s (−94,0 %)** |
| CPU-Zeit je richtiger Antwort | 707 s | 149 s (−78,9 %) | 42,5 s (−94,0 %) |
| Summe Wandzeit | 9 364 s | 1 952 s (−79,2 %) | 604 s (−93,6 %) |
| Median Antwortzeit (alle / nur mit Modell) | 167 / 167 s | 40 / 64 s | 0,08 / 96 s |
| Modellaufrufe ausgeführt / wiederverwendet | 42 / 0 | 39 / 0 | 6 / 30 |
| Anfragen ganz ohne Modell | 0 | 16 | 36 |
| Prompt-Token ausgewertet / erzeugte Token | 2 776 / 18 165 | 7 971 / 1 266 | 3 854 / 10 |
| Prefill / Dekodierung (Anfragen mit Modell) | 5,3 / 2,06 Token/s | 6,3 / 2,25 Token/s | 6,6 / — |
| Speicherspitze / anonym | 5 987 / 5 785 MiB | 7 167 / 5 983 MiB | 6 226 / 5 791 MiB |
| Dauerhafter Speicherplatz (ohne Modell) | 16 KB | 144 MB | 144 MB |
| Start bis bereit | 1,1 s | 49 s (einmaliger Prüfsummenlauf über die Modelldatei) | 1,1 s |

**Vermiedene Modellaufrufe:** R braucht einen Aufruf je Anfrage (42). S1 führt 39 aus: 16 Anfragen kommen ganz ohne Modell aus, aber die
Formalisierung braucht je Aufgabe zwei Aufrufe. Vermieden sind bei Erstanfragen also nur 3 Aufrufe; die Ersparnis kommt vor allem daher, dass S
kurz antwortet statt zu denken (erzeugte Token −93 %). In S2 sind 36 von 42 Aufrufen vermieden.

**Wo die Ersparnis entsteht (S1):** 16 Aufgaben (Rechnen, Logik, Folgen, Textaufgaben, Wörterbuch) laufen ohne Modell in 0,02–0,35 s, die Rechenwege exakt in RustedDuck; R braucht für dieselben Aufgaben 88–541 s je Aufgabe. Wissens-
und Webfragen brauchen einen Modellaufruf mit rund 620 Token Kontext (~95 s). Die Formalisierung kostet 35–115 s.

**Qualität:**
- S1 hat eine echte Fehlantwort: q06 (Rechteckumfang) liefert über den Textaufgaben-Weg „19 cm“ statt 38. Der Fehler wiederholt sich in S2.
- Vier Enthaltungen in S1 (q05, q08, q16, q30): Die Formalisierung fand keine zwei übereinstimmenden Lesarten, und das System gibt ausdrücklich
  keine Antwort. Nach der vorab festgelegten Regel zählen sie als falsch; sachlich sind es keine falschen Behauptungen. In S2 beantwortet S q05
  und q08 über den inzwischen gefüllten Wissensspeicher richtig.
- R löst alle 30 schweren Prüffragen, scheitert aber dreimal an der Denkgrenze, die S exakt und sofort beantwortet.
- Die übernommenen geprüften Fähigkeiten aus der TC-008-Abnahme griffen in S1 nicht: Die vier Wand-Aufgaben wurden neu formalisiert
  (je 2 Aufrufe, ~50 s). Erst S2 nutzt die in S1 gelernten Formalisierungen wieder (0,06–0,46 s).
- Nicht jede Wiederholung ist kostenlos: Antworten aus dem Wissensspeicher werden nicht im Antwort-Memo gehalten, deshalb riefen 6 Anfragen
  in S2 das Modell erneut auf (je ~95 s). Sie machen 99,5 % der CPU-Zeit von S2 aus.

**Gesamtkosten enthalten:** Datenbank, Abruf, Vorverarbeitung und fehlgeschlagene Anfragen sind in allen Summen enthalten. Die Netzzeit der
Webabrufe zählt zur Wandzeit, nicht zur CPU-Zeit.


## 6. Ziele

| Ziel | Ergebnis | Status |
|---|---|---|
| 10 Token/s Dekodierung (Untergrenze), Ausbaustufe 20 Token/s | 2,06 (R) bzw. 2,25 Token/s (S1) [M] | **nicht erreicht** (Faktor 4,4–4,9 zu 10 Token/s) |
| 50 % weniger Ressourcen | CPU-Zeit S1 −80 %, S2 −94 % gegenüber R [M] | **erreicht bei der CPU-Zeit** gegenüber der Referenz „Modell mit Denken“; Speicherspitze +20 %, Speicherplatz +144 MB |
| Nur CPU, 4 Kerne, 8 GB, kein Swap | alle Läufe ohne Abbruch [M] | erreicht |
| Keine Verschlechterung der Richtigkeit | S1 37 gegen R 39 richtig; S2 39 | **nicht erreicht** bei Erstanfragen (1 Fehlantwort, 4 Enthaltungen) |
| RustedDuck mindestens so effizient wie DuckDB | 7,4× CPU bei TPC-H | **nicht erreicht** |
| Elektrische Energie | nicht messbar | **nicht geprüft** |

Vorregistrierte Vorhersagen: S1 richtig ≥ R1 **widerlegt** (37 < 39); S1 CPU ≤ 0,7 × R1 **bestätigt** (0,20); S2 CPU ≤ 0,1 × R1 **bestätigt**
(0,06); 10/20 Token/s nicht erreicht **bestätigt**; TPC-H 22/22 **bestätigt**; RustedDuck mehr CPU und Speicher **bestätigt**; M1/M2 auf beiden
Engines bestanden **bestätigt**; RustedDuck-Skalierung M0 nicht ausführbar: die Regressions-Batch scheiterte schon vorher (Abweichung).


## 7. Grenzen

- **Ein Lauf je Variante** auf einem geteilten Host (Host-Last bis 12 während der A2-Messung). Rangfolge und Größenordnung sind belastbar,
  einzelne Prozentwerte auf etwa ±10 %.
- **Die Referenz denkt bei jeder Anfrage.** Der Ressourcenvorteil von S hängt an dieser Wahl. Gegen einen Modellbetrieb ohne Denken wäre er
  kleiner; am 29.12. lag Standard-llama.cpp ohne Denken bei 47 CPU-s je richtiger Antwort [D], mit anderer Quantisierung und anderer Fragemenge.
- **Nur gemessen, was bisher fehlte** (Owner-Anweisung vor Messbeginn): TPC-H ein Prozess je Abfrage statt drei; inkrementelle Neubewertung aus
  vorhandenen Belegen [D]; keine Wiederholung von R (R hat keine Wiederverwendung zwischen Anfragen, aus dem Code abgeleitet [A]).
- **Arbeitslast:** 42 kurze Aufgaben. Lange Dokumente, Mehrnutzerbetrieb und echte Betriebsdaten sind nicht geprüft. 18 von 42 Aufgaben sind
  Rechenaufgaben und begünstigen die exakten Wege.
- **Bewertung:** Ganzwort-Treffer der Goldantwort; Enthaltungen zählen als falsch (vorab festgelegt). Die Goldantwort von q26 nimmt jetzt auch
  „Vatikanstadt“ an (vor dem Lauf geändert).
- **Webabruf** nutzt ein öffentliches Nachschlagewerk; seine Netzzeit ist nicht in der CPU-Zeit.
- **RustedDuck M0** scheiterte mit dieser Version; die Prüfung vom 31.12. mit einer älteren Version bestand [D]. Die Ursache wurde nicht untersucht.
- **Energie** wurde nicht gemessen und nicht aus CPU-Zeit abgeleitet.


## 8. Reproduktion

| Datei | Inhalt |
|---|---|
| `final_validation_2027-01-01/workload.tsv` | 42 Aufgaben mit Kategorie und Goldantwort |
| `final_validation_2027-01-01/fv.sh` | KI-Messung je Variante und Durchlauf (Dienststart, Anfragen, cgroup-CPU, Speicherabtastung, Bewertung, Speicherplatz) |
| `final_validation_2027-01-01/summarize.sh` | Summen je Durchlauf |
| `final_validation_2027-01-01/{R1,S1,S2}.tsv`, `*.load` | Rohdaten je Anfrage, Start, Summen, Speicherplatz |
| `final_validation_2027-01-01/rustedduck/` | Datenbankmessung: Skript, TPC-H-Zeiten, Ergebnisvergleich, Batch-Zeiten, Speicherplatz |

Versionen: CrocMonster e6efd6f (Binary sha256 a6b109f5…), RustedDuck 4c355cd1, DuckDB 2.0.1, Linux 5.15.

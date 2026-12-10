# Weckwort-Trainer

Bring deinem Sprachassistenten in Home Assistant bei, **wie du sprichst**.

Fertige Weckwörter wie „Hey Jarvis" sind auf Durchschnittsstimmen trainiert, meist mit künstlich erzeugter Sprache.
Wer anders spricht, zum Beispiel wegen einer Sprachstörung, eines Akzents oder einer leisen Stimme, muss oft rufen
oder wird gar nicht gehört. Der Weckwort-Trainer lernt deine eigene Aussprache aus ein paar Dutzend Aufnahmen, auf
deinem eigenen Server, ohne Cloud und ohne Grafikkarte.

Ein Docker-Container mit zwei Teilen:

- **Weboberfläche**: Personen anlegen, Aufnehmen im Browser, Training auf Knopfdruck, Aufnahmen vom Lautsprecher
  anhören und einsortieren
- **Weckwort-Dienst** für Home Assistant (Wyoming-Protokoll): erkennt das Weckwort mit eurem Training, zeigt an, wer
  gerufen hat, und übernimmt jedes neue Training sofort, ohne Neustart

## Wie es funktioniert

Das Training baut kein neues Weckwort-Modell von Grund auf, dafür wären Tausende Aufnahmen und viel Rechenzeit nötig.
Es setzt auf einem fertigen [openWakeWord](https://github.com/dscripka/openWakeWord)-Modell auf und trainiert einen
kleinen **Verifier** dazu, der deine Stimme kennt:

1. Das Grundmodell hört dauernd zu und gibt für jedes Stück Ton einen Wert zwischen 0 und 1 aus.
2. Sobald der Wert auch nur ein wenig steigt (ab 0,15), fragt es den Verifier: „Klingt das wie *dein* ‚Hey Jarvis'?“
3. Der Verifier entscheidet, gelernt aus deinen Aufnahmen und aus Aufnahmen von anderem Gerede.

Dadurch wirst du auch erkannt, wenn das Grundmodell bei deiner Aussprache nur schwach anschlägt, und andere Wörter
lösen trotzdem nicht aus.

Anders als die eingebaute Trainingsfunktion von openWakeWord lernt der Trainer auch aus Aufnahmen, die das Grundmodell
**kaum** erkennt. Sonst würde er nur lernen, was ohnehin schon klappt.

Wählbar sind die Weckwörter, für die openWakeWord ein fertiges Modell hat: **Hey Jarvis**, **Alexa**, **Hey Mycroft**
und **Hey Rhasspy**.

## Voraussetzungen

- Ein Rechner, der immer läuft, mit Docker (ein kleiner Server oder ein LXC reicht: im Betrieb etwa 150 MB Arbeitsspeicher)
- Home Assistant mit einem Sprachassistenten
- Ein Lautsprecher bzw. Satellit, der seinen Ton zum Erkennen an Home Assistant schickt („Streaming-Aktivierungswort").
  Erprobt mit einem Echo Dot 3 unter [echo-dot-assist](https://github.com/Gamer92000/echo-dot-assist), siehe unten.
  Geräte, die das Weckwort selbst erkennen (z. B. mit microWakeWord), nutzen den Dienst nicht.

## Installation

```sh
git clone https://github.com/LucyWolf/weckwort-trainer.git
cd weckwort-trainer
docker compose up -d --build
```

Aufnahmen und Training landen im Ordner `data/` neben der `docker-compose.yml`.

Steht der Server in einem Netz, in dem auch andere sind, setze in der `docker-compose.yml` ein `UI_PASSWORD`. Sonst
kann jeder im Netz Aufnahmen anhören und hinzufügen.

## 1. Aufnehmen und trainieren

1. Im Browser `https://<server-ip>:8750` öffnen. Der Browser warnt beim ersten Mal vor dem Zertifikat: Es ist selbst
   ausgestellt, weil Browser das Mikrofon nur über HTTPS freigeben. Einmal bestätigen.
2. **+ Neue Person** anklicken und deinen Namen eingeben. Deine Person klappt auf.
3. **Aufnehmen**: Beim ersten Mal fragt der Browser nach dem Mikrofon. Mindestens 10, besser 30–50 Mal. Sprich so, wie du wirklich sprichst, nicht deutlicher als
   sonst. Mal lauter, mal leiser, näher und weiter weg, ruhig in verschiedenen Räumen.
4. **Etwas anderes aufnehmen**: mindestens 5, besser 20–25 Mal. Normale Sätze, Zahlen, Namen und Wörter, die
   ähnlich klingen.
5. **Jetzt trainieren.** Das dauert meist unter einer Minute. Danach zeigt die Seite, wie viele deiner Aufnahmen
   vorher und nachher erkannt wurden.

Am Handy funktioniert das genauso, solange es im selben Netz ist.

## 2. In Home Assistant einrichten

1. **Einstellungen → Geräte & Dienste → Integration hinzufügen → Wyoming Protocol**
   Host: IP des Servers, Port: `10400`
2. **Einstellungen → Sprachassistenten →** den Namen deines Assistenten anklicken → oben rechts **⋮** →
   **Streaming-Aktivierungswort hinzufügen**
3. Unten im Fenster als Modul **weckwort-trainer** und als Wort **hey_jarvis_eigene_stimme** wählen → **Aktualisieren**
4. Auf der Geräteseite des Lautsprechers diesen Assistenten auswählen.

## 3. Mit dem echten Lautsprecher nachtrainieren

Die ersten Aufnahmen kommen meist vom Handy- oder PC-Mikrofon. Der Lautsprecher hört aber anders: aus der Entfernung,
mit Raumhall, mit eigenem Mikrofon. Deshalb speichert der Dienst mit:

- **erkannt**: jedes Mal, wenn er ausgelöst hat
- **knapp verpasst**: wenn der Wert hochging, aber nicht reichte

Unter **„Vom Lautsprecher gehört"** kannst du jede Aufnahme anhören und mit einem Klick einsortieren
(**„Hey Jarvis" von …** mit dem Namen der Person, oder **„War was anderes"**). Danach neu trainieren. Das ist der wichtigste Schritt: Nach ein
paar Runden kennt er deine Aussprache so, wie sie am Lautsprecher ankommt.

Auch Fehlalarme gehören dorthin. Hat er ausgelöst, obwohl niemand ihn gerufen hat, sortiere die Aufnahme als
„War was anderes" ein.

Es werden höchstens 300 Lautsprecher-Aufnahmen aufgehoben, die ältesten fallen weg.

## Mehrere Personen

Jede Person wird unter **„Personen"** angelegt, klappt auf und nimmt dort ihr eigenes Weckwort auf. Unter
**„Aufnahmen ansehen"** kann man sie anhören und einzelne löschen. Beim Training bekommt jede
Person einen eigenen Verifier. Die Aufnahmen „Etwas anderes" gelten für alle.

Ruft jemand, prüft der Dienst alle Verifier. Er löst aus, wenn einer passt, und merkt sich, wer es war. Das steht
unter **„Zuletzt gerufen"** und bei den Lautsprecher-Aufnahmen. In Home Assistant bleibt es ein einziges Weckwort.

Die Tabelle nach dem Training zeigt je Person auch, wie oft der Dienst die richtige Person erkannt hat. Klingen zwei
Personen sehr ähnlich, verwechselt er sie öfter. Gerufen wird er trotzdem.

Aufnahmen aus der Fassung ohne Personen werden beim ersten Start einer Person namens `FIRST_PERSON` zugeordnet
(Standard „Ich"). Umbenennen geht in der Oberfläche.

## Echo Dot mit echo-dot-assist

Erprobt mit einem gerooteten Echo Dot 3 unter [echo-dot-assist](https://github.com/Gamer92000/echo-dot-assist).
Auf der Einstellungsseite des Echos:

| Einstellung | Wert | Warum |
|---|---|---|
| Wake word engine | **Home Assistant** | Der Echo schickt seinen Ton an Home Assistant, und der Dienst hört zu |
| End of request heard on the Echo (Voice) | **Off** | Sonst beendet der Echo den Ton-Strom, sobald im Raum jemand redet und kurz Pause macht. Home Assistant meldet dann „kein Weckwort", der Ring blinkt **rot**, und für 1–4 Sekunden hört er gar nicht zu |
| Noise reduction | **Off** | Die Rauschunterdrückung filtert alles weg, was nicht nach Durchschnittssprache klingt, bei ungewohnter Aussprache auch Teile davon. Das Training kennt den Ton ungefiltert |

Ändere die Rauschunterdrückung nach dem Nachtrainieren nicht mehr, sonst passt das Training nicht mehr zum Ton.

## Einstellungen

In der `docker-compose.yml` unter `environment`:

| Variable | Standard | Bedeutung |
|---|---|---|
| `BASE_WAKE_WORD` | `hey_jarvis` | Grundmodell: `hey_jarvis`, `alexa`, `hey_mycroft`, `hey_rhasspy`. Nach einem Wechsel neu aufnehmen und trainieren |
| `WAKE_NAME` | `<grundmodell>_eigene_stimme` | Name, unter dem das Weckwort in Home Assistant erscheint |
| `THRESHOLD` | `0.5` | Ab diesem Wert löst er aus. Niedriger: hört dich leichter, springt aber auch öfter grundlos an |
| `VERIFIER_THRESHOLD` | `0.15` | Ab welchem Wert des Grundmodells der Verifier gefragt wird |
| `TRAIN_POSITIVE_THRESHOLD` | `0.1` | Ab welchem Wert ein Stück einer Weckwort-Aufnahme ins Training geht |
| `NEAR_MISS` | `0.15` | Ab welchem Wert ein Fehlversuch als „knapp verpasst" gespeichert wird |
| `SAVE_CLIPS` | `1` | `0` speichert keine Lautsprecher-Aufnahmen |
| `MAX_ECHO_CLIPS` | `300` | So viele Lautsprecher-Aufnahmen werden höchstens aufgehoben |
| `FIRST_PERSON` | `Ich` | Name der Person, der Aufnahmen aus der Fassung ohne Personen zugeordnet werden |
| `UI_PASSWORD` | leer | Passwort für die Weboberfläche (Benutzername beliebig) |
| `HTTPS` | `1` | `0` nur hinter einem eigenen Reverse-Proxy mit HTTPS |
| `WEB_PORT` / `WYOMING_PORT` | `8750` / `10400` | Ports im Container |

Ein eigenes Zertifikat kannst du als `data/tls/cert.pem` und `data/tls/key.pem` ablegen.

## Datenschutz

- Alles bleibt auf deinem Server. Es gibt keine Cloud, keine Telemetrie und keine Verbindung nach außen. Nur beim
  Bauen lädt Docker die Pakete und die openWakeWord-Grundmodelle herunter.
- Deine Aufnahmen sind Stimmaufnahmen von dir. Der Ordner `data/` ist in der `.gitignore`, damit er nicht aus Versehen
  in einem Repo landet.
- Die Lautsprecher-Aufnahmen sind kurze Schnipsel (3 Sekunden) rund um mögliche Weckwörter. Wer das nicht möchte,
  setzt `SAVE_CLIPS: "0"`, dann fehlt aber das Nachtrainieren.

## Grenzen

- Es gibt nur die vier Weckwörter, für die openWakeWord ein fertiges Modell hat. Ein ganz neues Wort lässt sich so
  nicht trainieren.
- Der Selbsttest nach dem Training prüft an denselben Aufnahmen, mit denen trainiert wurde. Er zeigt, dass das
  Training geklappt hat, nicht, wie gut es im Alltag hört. Das zeigt erst der Lautsprecher, und genau dafür gibt es
  das Nachtrainieren.
- Wer keine eigenen Aufnahmen hat, wird schlechter erkannt. Sollen mehrere Personen ihn rufen, legt jede an.

## Lizenz

Der Code steht unter der MIT-Lizenz, siehe [LICENSE](LICENSE).

Die openWakeWord-Grundmodelle, die beim Bauen heruntergeladen werden, stehen unter
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): **nur für nicht-kommerzielle Nutzung**.
openWakeWord selbst steht unter der Apache-2.0-Lizenz.

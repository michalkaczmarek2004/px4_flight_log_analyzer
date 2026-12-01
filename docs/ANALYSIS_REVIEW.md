# Audyt analizatora PX4 — 4 listopada 2026

## Zakres i wniosek

Przegląd objął przepływ CLI, parser ULog, walidację, preprocessing, metryki,
detektory, wizualizację, HTML/JSON, konfigurację, zależności oraz testy.
Analizator miał sensowną architekturę etapową i 101 przechodzących testów, ale część
założeń mogła pomijać istotne zdarzenia albo przedstawiać brak danych jako brak problemów.
Zmiany zachowują lokalne przetwarzanie i dotychczasowe wywołania CLI.

## Znalezione i poprawione problemy

| Obszar | Problem przed zmianą | Wprowadzone zachowanie |
| --- | --- | --- |
| Baterie | Metryki/wykresy czytały instancję 0; detektor tylko pierwszy pakiet z napięciem | Wspólny wybór pakietu podsumowania; detektor i wykresy obejmują wszystkie zmierzone pakiety |
| EKF | Wybór instancji przez najczęstszy `primary_instance` ukrywał krótsze przełączenia | Wybór zgodny z selektorem w każdym momencie; brak podstawiania nieaktywnej instancji |
| UTC | `time_ref_utc` interpretowano jako mikrosekundy daty Unix | To przesunięcie strefy w sekundach; UTC wyznaczane z ważnego czasu GNSS lub pozostaje nieznane |
| Niepełne tematy | Brak `vz`, `remaining`, osi pozycji lub kwaternionu mógł przerwać raport | Metryki i wykresy sprawdzają pola i tworzą tylko dostępne części |
| Stan lotu | Nieznane `landed` było traktowane jak „nie wylądował” | Jeśli stan istnieje, lot wymaga jawnego `landed=0`; brak tematu ma opisaną ścieżkę zastępczą |
| NaN w statusie | `int(NaN)` mógł wyłączyć detektor trybów; NaN w licznikach dawało pozorne resety | Zmiany porównują wyłącznie skończone wartości |
| Komunikaty PX4 | Brak znanego stanu uzbrojenia mógł obniżyć rangę ostrzeżenia | Obniżenie do informacji wymaga potwierdzonego rozbrojenia we wszystkich wystąpieniach |
| Znaczniki czasu | Kolejność i duplikaty wpływały na czasy trwania i mediany; same zera mogły pozostać | Odrzucenie zer, stabilne sortowanie, ostatnia próbka duplikatu; liczby usuniętych próbek w JSON |
| Synchronizacja | Dokładna próbka przy interpolacji liniowej mogła odziedziczyć NaN z następnej | Dokładna próbka zachowuje własną wartość; brak okresu przy duplikatach nie powoduje awarii |
| Kwaterniony | Zerowy kwaternion dawał pozornie poprawne kąty | Normalizacja poprawnych kwaternionów; zerowe/nieprawidłowe dają NaN |
| Prędkość pionowa | Maksymalne wznoszenie/opadanie mogło być ujemne | Kierunek nieobecny w pomiarach ma maksimum 0 |
| Bateria 1S | Kontrola napięcia wymagała co najmniej dwóch ogniw | Obsługa również jednego ogniwa |
| Stałe napięcie | Stały odczyt automatycznie wyłączał kontrolę niskiego napięcia | Stałość jest ograniczeniem wiarygodności, ale nie ukrywa niskiego napięcia |
| Brak czujnika prądu | Całkowany placeholder mógł dawać pozornie błędne/zużyte mAh | `current_a=-1` przez cały log oznacza brak pomiaru ładunku w walidacji, maskowaniu i metrykach |
| Jakość estymatora | Wymagano lokalnej pozycji nawet dla samych innowacji; brak pól mógł przejść | Dostępne innowacje oceniane niezależnie; brak wartości daje `unavailable` |
| Konfiguracja | Błędne nazwy, NaN, zera lub odwrócone progi mogły trafić do detektorów | Jawna walidacja YAML i relacji progów przed otwarciem logu |
| CLI | Domyślny YAML zależał od katalogu roboczego; JSON mógł nadpisać HTML | Ścieżka konfiguracji względem programu; ochrona kolizji plików i wejściowego logu |
| Raport | Awaria detektora/brak ocenionych kontroli mogły dawać zielone „No anomalies” | `incomplete` / `insufficient data`; flaga niekompletności także przy wykrytych anomaliach |
| Logowanie | Flaga korupcji pyulog nie była widoczna | Ostrzeżenie o uszkodzonych rekordach w kontroli loggera |
| Wykresy | Dodatkowe sensory mogły wyczerpać konteksty WebGL; wiele serii zwiększało budżet próbek | SVG dla paneli diagnostycznych; budżet redukcji dzielony między serie |
| Organizacja | Konfiguracja, modele i algorytmy współdzieliły duży moduł | Wydzielone `configuration`, `detection`, `telemetry`, `health`; jednolite formatowanie Ruff |
| Zależności | Narzędzia testowe i wszystkie zależności pośrednie w pliku runtime | Bezpośrednie zależności runtime i osobny `requirements-dev.txt` |

Nazwy istniejących eksportów `anomalies.DEFAULT_THRESHOLDS`, `load_thresholds`,
`Anomaly` i `DetectorResult` pozostały dostępne. JSON ma wersję schematu 2 z powodu
nowych wartości werdyktu i pól jakości danych.

## Zgłoszenia użytkowników i zastosowane reguły

Zgłoszenia służyły do wyboru problemów. Semantykę pól sprawdzono w źródłach PX4;
pojedyncza relacja użytkownika nie służy jako dowód przyczyny awarii.

### GNSS

Użytkownik opisał krótkie zakłócenie GPS i przejście z trybu pozycji do wysokości.
Dodano kontrolę fix, liczby satelitów, eph oraz jawnych stanów zakłóceń odbiornika.
Źródło: [PX4 issue #24355](https://github.com/PX4/PX4-Autopilot/issues/24355).

Wątek o jammingu/spoofingu pokazuje zależność dostępności tych wskazań od odbiornika,
sterownika i wersji oprogramowania. W analizatorze stan 0 oznacza „nieznany”, a stany 2/3
są raportowane jako wskazanie odbiornika. Nie ma uniwersalnego progu surowego
`jamming_indicator` ani twierdzenia o celowym ataku.
Źródła: [dyskusja użytkowników](https://discuss.px4.io/t/gps-jamming-and-spoofing/48265),
[SensorGps.msg, PX4 1.16](https://github.com/PX4/PX4-Autopilot/blob/v1.16.0/msg/SensorGps.msg).

### Clipping i wibracje

W zgłoszeniu użytkownik nie dostrzegał drgań wizualnie, mimo ostrzeżeń o clippingu;
przegląd logu wskazał wysokie wibracje. Nowa kontrola bada przyrost liczników każdej osi,
nie sumę historyczną z początku nagrania. Restart licznika, zmiana urządzenia i przerwa
próbkowania nie są traktowane jako świeży clipping w locie.
Źródło: [Accel clipping](https://discuss.px4.io/t/accel-clipping/27659).

Próg metryki wibracji akcelerometru działa tylko dla rozpoznanego PX4 >=1.13.
Jednostka zmieniła się z m/s w 1.12 na m/s² w 1.13. Wartość 4,9 jest konfigurowalną
heurystyką analizatora, a nie gwarantowaną granicą bezpieczeństwa konkretnej konstrukcji.
Źródła: [definicja 1.12.3](https://github.com/PX4/PX4-Autopilot/blob/v1.12.3/msg/vehicle_imu_status.msg),
[definicja 1.13.0](https://github.com/PX4/PX4-Autopilot/blob/v1.13.0/msg/vehicle_imu_status.msg),
[opis analizy wibracji](https://docs.px4.io/main/en/log/flight_review).

### Urwane nagranie

Forum zawiera przypadek nagrania kończącego się w locie mimo poprawnego lotu;
rozwiązanie dotyczyło obsługi logu. Dlatego nowe ostrzeżenie wymaga świeżych stanów
uzbrojenia i braku lądowania, ale nie stwierdza automatycznie utraty zasilania.
Źródła: [log ends mid-air](https://discuss.px4.io/t/log-file-very-long-ends-mid-air/7880),
[procedura analizy PX4](https://docs.px4.io/main/en/log/flight_log_analysis).

### Sterowanie, estymacja i łączność

- Alokator: utrzymująca się fałszywa flaga `thrust_setpoint_achieved` lub
  `torque_setpoint_achieved`, ewentualnie maska silników wykluczonych przez alokator.
  Samo nasycenie pojedynczego aktuatora nie oznacza niewykonania całego żądania.
  [ControlAllocatorStatus](https://docs.px4.io/main/en/msg_docs/ControlAllocatorStatus).
- EKF: zdarzenia zmian aktywnej instancji oraz porównywanie innowacji wyłącznie aktywnego
  estymatora. Dodano `hdg_test_ratio` do istniejących kontroli.
  [EstimatorSelectorStatus](https://docs.px4.io/main/en/msg_docs/EstimatorSelectorStatus),
  [EstimatorStatus.msg](https://github.com/PX4/PX4-Autopilot/blob/v1.16.0/msg/EstimatorStatus.msg).
- RC/GCS/Offboard: nowe i starsze flagi utraty łącza, po zaobserwowaniu jego wcześniejszej
  dostępności. Łącze nieobecne w całym nagraniu nie jest nową utratą.
- Prędkości kątowe: synchronizacja wartości zadanej i zmierzonej na osiach roll/pitch/yaw;
  progi w deg/s, z filtrem czasu trwania. Dokumentacja zaleca porównywanie regulatora
  prędkości kątowej z wartościami zadanymi podczas diagnostyki.
  [Flight Review — PID tracking](https://docs.px4.io/main/en/log/flight_review).

Poprawkę UTC oparto na kodzie loggera: `time_ref_utc` pochodzi z `SDLOG_UTC_OFFSET`
przeliczonego na sekundy. [Logger PX4 1.16](https://github.com/PX4/PX4-Autopilot/blob/v1.16.0/src/modules/logger/logger.cpp).

## Wydajność i weryfikacja

- Stan początkowy: 101 testów i Ruff bez błędów.
- Stan końcowy: **150 testów przeszło**; `ruff check`, `ruff format --check` i
  `git diff --check` bez błędów.
- Dodano scenariusze syntetyczne i kontrprzykłady: braki danych, faza naziemna, krótkie
  skoki, przerwy, zmiana EKF, restart IMU, wartości NaN, wielopakietowe zasilanie,
  stare jednostki, niepełne logi, walidacja konfiguracji i bezpieczne kodowanie HTML.
- Korpus: wszystkie 12 lokalnych logów, od około 0,30 MB do 179,24 MB.
  Weryfikator obejmuje też budowę i serializację każdego wykresu oraz zapis JSON.
  Wyniki konkretnego uruchomienia: `output/verification/manifest.json`.
  Końcowe uruchomienie: **12/12 plików, 0 błędów wykonania detektorów,
  0 awarii całego przepływu**. Łączny rozmiar korpusu wynosi około 321 MB.
- Mikrobenchmark: milion próbek, pięć powtórzeń, mediana: pętla Python około 206 ms,
  operacje NumPy około 7,3 ms, około 28× szybciej. Wyniki przedziałów były identyczne.
  To przyspieszenie samej operacji wydzielania zdarzeń, nie całego parsera/raportu.
  Dane pomiaru: `output/verification/benchmark.json`.
- Przykładowy raport offline: `output/verification/sample1.html`.

Przykłady dodatkowych obserwacji na lokalnych danych: `sample1` — przekroczenie
metryki wibracji akcelerometru; `sample8` — clipping, pogorszenie GNSS, zmiana EKF,
utraty RC/GCS i błędy śledzenia prędkości kątowych; `sample12` — utrata GCS,
niewykonane żądania alokatora i koniec nagrania w powietrzu. To wskazania reguł,
nie niezależnie potwierdzone diagnozy przyczynowe.

Globalne środowisko Pythona ma istniejące konflikty zależności innych aplikacji
(m.in. scipy/NumPy i streamlit/pandas). Zależności tych aplikacji nie były zmieniane.
Testy analizatora działają w bieżącym środowisku; instalację użytkową należy wykonywać
w osobnym venv. Nie wykonano świeżej instalacji zależności w nowym środowisku.

## Pozostałe ograniczenia i kierunki rozwoju

1. To reguły diagnostyczne, nie model ustalający przyczynę wypadku. Nie zastępują
   oględzin platformy, nagrania lotu ani znajomości konfiguracji sprzętu.
2. Pozostały kontrolowane ograniczenia zakresu: metryki całego nagrania kontra
   detektory ograniczone do fazy lotu; podsumowanie jednego pakietu kontra kontrola wszystkich.
3. Parser selektywny pyulog aktualizuje koniec czasu na podstawie wczytanych tematów.
   Dla badania końca nagrania należy porównać wariant `--topics`. Także znaczniki dropoutów
   zależą od ostatniego wczytanego rekordu i nie są idealnym zegarem zdarzeń sprzętowych.
4. Przy braku tematu uzbrojenia/lądowania części detektorów pozostaje szerszy zakres oceny;
   wyjaśnienie jest w `notes`. Nie rekonstruujemy faz lotu z samej wysokości.
5. Kontrola surowych IMU/GNSS obejmuje również sensory zapasowe; alarm zapasowego sensora
   nie dowodzi, że korzystał z niego regulator. Wskazany jest dalszy rozwój mapowania device_id.
6. Nazwy dawnych stanów nawigacji 6–9 są niejednoznaczne między wydaniami PX4 i pozostają
   tak opisane. Pełne dekodowanie binarnych eventów PX4 wymaga metadanych właściwego firmware.
7. Nie dodano arbitralnego rozpoznawania desynchronizacji ESC, nierównych silników,
   awarii barometru ani „złego PID” z pojedynczego sygnału. Warto rozwinąć korelacje
   ESC RPM/prąd/temperatura z komendami, magnetometr–prąd i FFT, po przygotowaniu
   reprezentatywnych logów z potwierdzonymi przyczynami.
8. Progi GPS/rate/vibration wymagają kalibracji dla konstrukcji i misji. Korpus lokalny
   sprawdza zgodność i brak awarii programu, nie mierzy czułości/swoistości wobec oznaczonych awarii.
9. Testy integracyjne wymagają logów niewersjonowanych w repozytorium. README opisuje
   potrzebne pliki; do niezależnego CI przydałby się mały, legalnie udostępniony korpus.
10. HTML i JSON zostały wygenerowane oraz sprawdzone testami i serializacją. Próba
    automatycznego podglądu w lokalnym Chrome headless zakończyła się błędem startu przeglądarki;
    nie jest to wykonany przegląd wizualny wyrenderowanej strony.

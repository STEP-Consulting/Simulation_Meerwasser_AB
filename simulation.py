"""AIX-DEZI, Fall 3: Rechenmodell UO und NF + UO.

Basis (50 % Ausbeute): Stützpunkte aus E190(TP05)15-1, Daten A/B und Modell A/B.
Höhere UO-Ausbeute: Druck und SEC aus WAVE, je nach Szenario als Änderung gegenüber
50 % (Rohwasser) oder zwischen Modellwert bei 50 % und WAVE-Punkten (nach NF, Modul B).
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# --- Grenzen und Konstanten -------------------------------------------------
STOFFE = ("TDS", "Bor", "Mg²⁺", "Ca²⁺")
GRENZEN = ((35000, 42000), (3.06, 3.78), (764, 1290), (306, 453))
ZULAUF = 1000.0  # m³/h
AUSBEUTE = 0.50  # NF fest, UO Standard
NF_DRUCK_GRENZEN = (4.0, 14.0)
NF_DRUCK_GEMESSEN = (5.0, 12.0)
WIRKUNGSGRAD = 0.70
UO_IONEN = 0.995  # Modellannahme für Mg und Ca

NF_MESSBEREICHE = {
    "A": ((34700, 34800), (3.06, 3.40), (764, 1290), (306, 401)),
    "B": ((27800, 34700), (3.40, 3.78), (764, 1220), (306, 453)),
}

# --- Messdaten --------------------------------------------------------------
# Druck [bar], dann je Stoff Feed und Permeat [mg/L] in der Reihenfolge STOFFE.
NF_DATEN = {
    "A": [
        (5, 34800, 30400, 3.06, 3, 1290, 741, 401, 287),
        (12, 34800, 27800, 3.06, 2.89, 1290, 542, 401, 239),
        (5, 34700, 29700, 3.4, 3.01, 764, 557, 306, 251),
        (12, 34700, 29700, 3.4, 3.08, 764, 462, 306, 234),
    ],
    "B": [
        (5, 34700, 27200, 3.4, 2.92, 764, 202, 306, 144),
        (12, 34700, 24900, 3.4, 3.08, 764, 123, 306, 107),
        (12, 27800, 20500, 3.78, 3.54, 1220, 10.9, 453, 17.4),
    ],
}

# UO: Druck, TDS Feed/Permeat, Bor Feed/Permeat, SEC [kWh/m³ Stufenpermeat].
REFERENZ = [
    (57.2, 35000, 166.9659894488673, 4.5, 0.71, 3.98),
    (66.7, 42000, 170.09593119417897, 4.5, 0.95, 4.64),
]
NACH_NF = {
    "A": [
        (61.9, 38333.3333333333, 188.87878787879, 3.93103448275862, 0.620689655172414, 4.31),
        (57.2, 35500, 169.351217869565, 3.5948275862069, 0.567183908045978, 3.98),
    ],
    "B": [
        (47.2, 30291.164658634538, 196.9734578384769, 3.527377521613832, 0.5569543455179736, 3.28),
        (46.2, 28393.574297188756, 129.3980599442219, 3.2291066282420746, 0.5098589413013803, 3.21),
    ],
}

# WAVE-Stützpunkte: Ausbeute [0..1], Feed-Druck [bar], SEC [kWh/m³ Stufenpermeat].
# Rohwasser, 18 °C: dient als Änderung gegenüber dem 50-%-Lauf.
WAVE_ROHWASSER = np.array([
    (0.50, 65.5, 4.56),
    (0.52, 67.6, 4.53),
    (0.54, 70.1, 4.52),
    (0.55, 71.5, 4.53),
    (0.56, 73.0, 4.53),
    (0.58, 76.2, 4.57),
    (0.59, 79.7, 4.70),
])
# Nach NF: absolute Werte. Der 73-%-Punkt wurde bei 25 °C und pH 4,0 gerechnet.
WAVE_NACH_NF = {
    "B": np.array([
        (0.60, 56.0, 3.25),
        (0.63, 59.8, 3.30),
        (0.67, 66.2, 3.44),
        (0.70, 72.8, 3.62),
        (0.73, 80.7, 3.85),
    ]),
}

# Permeatqualität aus WAVE (Rohwasser, 18 °C): Ausbeute, Permeat-TDS und Permeat-Bor [mg/L].
# Der 59-%-Punkt ist aus dem Trend bis 58 % fortgeschrieben, weil der WAVE-Lauf dort mit
# anderer Elementanzahl gerechnet wurde (266,7 mg/L TDS und 0,89 mg/L Bor).
WAVE_PERMEAT = np.array([
    (0.50, 251.5, 0.89),
    (0.52, 260.7, 0.90),
    (0.54, 270.8, 0.91),
    (0.55, 276.4, 0.92),
    (0.56, 282.0, 0.93),
    (0.58, 294.2, 0.94),
    (0.59, 300.3, 0.945),
])


def ausbeute_grenzen(modul, mit_nf):
    """Zulässige UO-Ausbeute: so weit, wie WAVE-Stützpunkte vorliegen."""
    if mit_nf and modul in WAVE_NACH_NF:
        return AUSBEUTE, float(WAVE_NACH_NF[modul][-1, 0])
    return AUSBEUTE, float(WAVE_ROHWASSER[-1, 0])


# --- Regressionen -----------------------------------------------------------
def regression(daten, anzahl):
    """Je Stoff R = a + b * Feedkonzentration + d * Druck."""
    koeffizienten = []
    for i in range(anzahl):
        feed, permeat = daten[:, 1 + 2 * i : 3 + 2 * i].T
        matrix = np.column_stack((np.ones(len(feed)), feed, daten[:, 0]))
        koeffizienten.append(np.linalg.lstsq(matrix, 1 - permeat / feed, rcond=None)[0])
    return np.array(koeffizienten).T


@lru_cache(maxsize=1)
def uo_modell():
    uo = np.array(REFERENZ + NACH_NF["B"] + NACH_NF["A"])
    return regression(uo, 2), np.polyfit(uo[:, 0], uo[:, -1], 1)


@lru_cache(maxsize=2)
def nf_modell(modul):
    return regression(np.array(NF_DATEN[modul]), 4)


# --- Datenstrukturen --------------------------------------------------------
@dataclass
class Stufe:
    name: str
    menge: float
    feed: np.ndarray
    druck: float
    sec: float
    rueckhalt: np.ndarray
    ausbeute: float = AUSBEUTE

    @property
    def permeat(self):
        return self.feed * (1 - self.rueckhalt)

    @property
    def produktmenge(self):
        return self.menge * self.ausbeute

    @property
    def konzentratmenge(self):
        return self.menge - self.produktmenge

    @property
    def konzentrat(self):
        return (self.feed - self.ausbeute * self.permeat) / (1 - self.ausbeute)


@dataclass
class Konzept:
    stufen: list[Stufe]
    hinweise: list[str]

    @property
    def produkt(self):
        return self.stufen[-1].permeat

    @property
    def menge(self):
        return self.stufen[-1].produktmenge

    @property
    def rueckhalt(self):
        return 1 - self.produkt / self.stufen[0].feed

    @property
    def beitraege(self):
        return {s.name: s.sec * s.produktmenge / self.menge for s in self.stufen}

    @property
    def sec(self):
        return sum(self.beitraege.values())

    def stroeme(self):
        zulauf = self.stufen[0].menge
        yield "Rohwasser", zulauf, self.stufen[0].feed
        for s in self.stufen:
            name = "NF-Permeat / UO-Feed" if s.name == "NF" else "UO-Permeat / Produkt"
            yield name, s.produktmenge, s.permeat
            yield s.name + "-Konzentrat", s.konzentratmenge, s.konzentrat
        if len(self.stufen) == 2:
            menge = sum(s.konzentratmenge for s in self.stufen)
            fracht = sum(s.konzentratmenge * s.konzentrat for s in self.stufen)
            yield "Gesamtkonzentrat", menge, fracht / menge


# --- Stufen -----------------------------------------------------------------
def _zahl(wert):
    return f"{wert:g}".replace(".", ",")


def _prozent(anteil):
    return _zahl(round(100 * anteil, 1))


def _begrenze(r, stufe, hinweise):
    betroffen = [s for s, wert in zip(STOFFE, r) if not 0 <= wert <= 1]
    if betroffen:
        hinweise.append(f"{stufe}-Rückhalt auf 0 bis 100 % begrenzt: {', '.join(betroffen)}.")
    return np.clip(r, 0, 1)


def _nf_stufe(modul, feed, druck, menge, hinweise):
    werte = feed.copy()
    for stoff, wert, (lo, hi) in zip(STOFFE, feed, NF_MESSBEREICHE[modul]):
        if not lo <= wert <= hi:
            hinweise.append(f"NF-Modul {modul}: {stoff} außerhalb der Messwerte "
                            f"({_zahl(lo)}–{_zahl(hi)} mg/L).")
    if modul == "A":
        # TDS-Regression nur innerhalb der Messwerte auswerten
        werte[0] = np.clip(feed[0], *NF_MESSBEREICHE["A"][0])
    lo, hi = NF_DRUCK_GEMESSEN
    if not lo <= druck <= hi:
        hinweise.append(f"NF-Druck außerhalb der Messspanne ({_zahl(lo)}–{_zahl(hi)} bar).")

    a, b, d = nf_modell(modul)
    r = _begrenze(a + b * werte + d * druck, "NF", hinweise)
    sec = druck / (36 * WIRKUNGSGRAD * AUSBEUTE)
    return Stufe("NF", menge, feed, druck, sec, r)


def _permeatfaktor(ausbeute):
    """Anstieg von Permeat-TDS und -Bor gegenüber 50 % Ausbeute (Trend über 59 % linear)."""
    y = WAVE_PERMEAT[:, 0]
    faktoren = []
    for spalte in WAVE_PERMEAT[:, 1:].T:
        if ausbeute <= y[-1]:
            wert = np.interp(ausbeute, y, spalte)
        else:
            wert = spalte[-1] + (spalte[-1] - spalte[-2]) / (y[-1] - y[-2]) * (ausbeute - y[-1])
        faktoren.append(wert / spalte[0])
    return np.array(faktoren)


def _wave_kurve(modul, mit_nf, p_basis, sec_basis):
    """Druck und SEC über der Ausbeute, ausgehend vom Modellwert bei 50 %."""
    if mit_nf and modul in WAVE_NACH_NF:
        # Bei 50 % gilt das Modell (abhängig vom NF-Permeat), ab 60 % WAVE nach NF.
        return np.vstack([(AUSBEUTE, p_basis, sec_basis), WAVE_NACH_NF[modul]])
    w = WAVE_ROHWASSER
    return np.column_stack([w[:, 0], p_basis + w[:, 1] - w[0, 1], sec_basis + w[:, 2] - w[0, 2]])


def _uo_stufe(modul, mit_nf, feed, ausbeute, menge, hinweise):
    punkt1, punkt2 = NACH_NF[modul] if mit_nf else REFERENZ
    faktor = (feed[0] - punkt1[1]) / (punkt2[1] - punkt1[1])
    if not 0 <= faktor <= 1:
        hinweise.append("UO-Druck außerhalb der beiden TDS-Stützpunkte extrapoliert.")
    p_basis = punkt1[0] + faktor * (punkt2[0] - punkt1[0])

    koeffizienten, energie = uo_modell()
    kurve = _wave_kurve(modul, mit_nf, p_basis, float(np.polyval(energie, p_basis)))
    p_uo = float(np.interp(ausbeute, kurve[:, 0], kurve[:, 1]))
    sec = float(np.interp(ausbeute, kurve[:, 0], kurve[:, 2]))

    if ausbeute > AUSBEUTE + 1e-9:
        text = f"UO-Ausbeute {_prozent(ausbeute)} %: "
        if mit_nf and modul in WAVE_NACH_NF:
            if ausbeute < WAVE_NACH_NF[modul][0, 0]:
                text += "Druck und SEC zwischen Modell (50 %) und WAVE nach NF (60 %) interpoliert."
            else:
                text += (f"Druck und SEC aus WAVE nach NF, Modul {modul}. "
                         "Sie hängen dort nicht vom NF-Permeat-TDS ab.")
            if ausbeute > 0.70:
                hinweise.append("Der WAVE-Punkt bei 73 % wurde bei 25 °C und pH 4,0 gerechnet.")
        else:
            text += "Druck- und SEC-Änderung aus WAVE (18 °C, Rohwasser) auf das Basismodell übertragen."
        hinweise.insert(0, text)

    # Rückhalt am 50-%-Betriebspunkt (hängt vom UO-Feed ab, also auch von der NF davor).
    # Mit steigender Ausbeute wird das Permeat nach WAVE schlechter, nicht besser.
    a, b, d = koeffizienten
    r_basis = a + b * feed[:2] + d * p_basis
    r = np.r_[1 - (1 - r_basis) * _permeatfaktor(ausbeute), UO_IONEN, UO_IONEN]
    if ausbeute > WAVE_PERMEAT[-1, 0] + 1e-9:
        hinweise.append("Permeat-TDS und Bor über 59 % sind aus dem WAVE-Trend fortgeschrieben.")
    r = _begrenze(r, "UO", hinweise)
    return Stufe("UO", menge, feed, p_uo, sec, r, ausbeute)


# --- Einstiegspunkt ---------------------------------------------------------
def simuliere(modul, roh, druck, mit_nf, zulauf=ZULAUF, uo_ausbeute=AUSBEUTE):
    if not np.isfinite(zulauf) or zulauf <= 0:
        raise ValueError("Der Zulaufvolumenstrom muss positiv und endlich sein.")
    if len(roh) != len(STOFFE) or any(
            not lo <= wert <= hi for wert, (lo, hi) in zip(roh, GRENZEN)):
        raise ValueError("Rohwasser außerhalb des Eingabebereichs.")
    if modul not in NF_DATEN or (
            mit_nf and not NF_DRUCK_GRENZEN[0] <= druck <= NF_DRUCK_GRENZEN[1]):
        raise ValueError("Modul oder NF-Druck ungültig.")
    lo, hi = ausbeute_grenzen(modul, mit_nf)
    if not np.isfinite(uo_ausbeute) or not lo - 1e-9 <= uo_ausbeute <= hi + 1e-9:
        raise ValueError(f"Die UO-Ausbeute muss zwischen {_prozent(lo)} und {_prozent(hi)} % liegen.")

    feed = np.asarray(roh, dtype=float)
    menge = zulauf
    stufen, hinweise = [], []
    if mit_nf:
        nf = _nf_stufe(modul, feed, druck, menge, hinweise)
        stufen.append(nf)
        feed, menge = nf.permeat, nf.produktmenge
    stufen.append(_uo_stufe(modul, mit_nf, feed, uo_ausbeute, menge, hinweise))
    return Konzept(stufen, hinweise)

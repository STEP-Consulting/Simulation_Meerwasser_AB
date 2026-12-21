"""AIX-DEZI, Fall 3. Stützpunkte und Gleichungen aus E190(TP05)15-1, Daten A/B und Modell A/B."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

STOFFE = ("TDS", "Bor", "Mg²⁺", "Ca²⁺")
GRENZEN = ((35000, 42000), (3.06, 3.78), (764, 1290), (306, 453))
NF_MESSBEREICHE = {
    "A": ((35000, 42000), (3.06, 3.40), (764, 1290), (306, 401)),
    "B": ((35000, 42000), (3.40, 3.78), (764, 1220), (306, 453)),
}
NF_DRUCK_GRENZEN = (4.0, 14.0)
ZULAUF = 1000.0  # Standardwert in m³/h
AUSBEUTE = 0.50  # Standardausbeute je Stufe
UO_AUSBEUTE_GRENZEN = (0.50, 0.73)
WIRKUNGSGRAD = 0.70
UO_IONEN = 0.995  # Modellannahme für Mg und Ca

# WAVE-Stützpunkte Rohwasser bei 18,0 °C (Rotes Meer): (Ausbeute [0..1], Feed-Druck [bar], SEC [kWh/m³])
WAVE_UO_ROHWASSER = (
    (0.50, 65.5, 4.56),
    (0.52, 67.6, 4.53),
    (0.54, 70.1, 4.52),
    (0.55, 71.5, 4.53),
    (0.56, 73.0, 4.53),
    (0.58, 76.2, 4.57),
    (0.59, 79.7, 4.70),
)

# WAVE-Stützpunkte nach NF (Modul B): (Ausbeute [0..1], Feed-Druck [bar], SEC [kWh/m³])
WAVE_UO_NACH_NF = {
    "B": (
        (0.60, 56.0, 3.25),
        (0.63, 59.8, 3.30),
        (0.67, 66.2, 3.44),
        (0.70, 72.8, 3.62),
        (0.73, 80.7, 3.85),
    ),
}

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
# UO: Druck, TDS-Paar, Bor-Paar und SEC [kWh/m³ Stufenpermeat].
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
    """MWUO1 bis MWUO6 jeweils einmal, analog zu Modell B, Zeilen 36–41."""
    uo = np.array(REFERENZ + NACH_NF["B"] + NACH_NF["A"])
    energie = np.polyfit(uo[:, 0], uo[:, -1], 1)
    return regression(uo, 2), energie


@lru_cache(maxsize=2)
def nf_modell(modul):
    return regression(np.array(NF_DATEN[modul]), 4)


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
        for stufe in self.stufen:
            name = "NF-Permeat / UO-Feed" if stufe.name == "NF" else "UO-Permeat / Produkt"
            yield name, stufe.produktmenge, stufe.permeat
            yield stufe.name + "-Konzentrat", stufe.menge - stufe.produktmenge, stufe.konzentrat
        if len(self.stufen) == 2:
            fracht = sum((s.menge - s.produktmenge) * s.konzentrat for s in self.stufen)
            yield "Gesamtkonzentrat", zulauf - self.menge, fracht / (zulauf - self.menge)


def _nf_stufe(modul, feed, druck, menge, hinweise):
    nf = nf_modell(modul)
    for stoff, wert, (lo, hi) in zip(STOFFE[1:], feed[1:], NF_MESSBEREICHE[modul][1:]):
        if not lo <= wert <= hi:
            bereich = f"{lo}–{hi}".replace(".", ",")
            hinweise.append(f"NF-Modul {modul} extrapoliert für {stoff} außerhalb von {bereich} mg/L.")
    werte = feed.copy()
    if modul == "A":
        werte[0] = np.clip(feed[0], 34700, 34800)
        hinweise.append(
            "Modul A berechnet den TDS-Rückhalt am oberen Messwert von 34.800 mg/L. Für die Bilanz gilt der eingegebene TDS."
        )
    else:
        hinweise.append("Der TDS-Rückhalt für Modul B ist über die gemessenen 27.800–34.700 mg/L hinaus extrapoliert.")
    if not 5 <= druck <= 12:
        hinweise.append("Der NF-Druck liegt außerhalb der Messspanne von 5 bis 12 bar.")
    a, b, d = nf
    r = a + b * werte + d * druck
    if np.any((r < 0) | (r > 1)):
        hinweise.append("Das Modell begrenzt den NF-Rückhalt auf 0 bis 100 %.")
    sec = druck / (36 * WIRKUNGSGRAD * AUSBEUTE)
    return Stufe("NF", menge, feed, druck, sec, np.clip(r, 0, 1), ausbeute=AUSBEUTE)


def _uo_stufe(feed, punkte, uo_ausbeute, menge, hinweise, *, mit_nf=False, modul="B"):
    uo, energie = uo_modell()
    punkt1, punkt2 = punkte
    faktor = (feed[0] - punkt1[1]) / (punkt2[1] - punkt1[1])
    if not 0 <= faktor <= 1:
        hinweise.append("Der UO-Druck ist aus dem TDS außerhalb der beiden UO-Stützpunkte extrapoliert.")
    p_uo_basis = punkt1[0] + faktor * (punkt2[0] - punkt1[0])

    if np.isclose(uo_ausbeute, AUSBEUTE):
        p_uo = p_uo_basis
        sec_uo = float(np.polyval(energie, p_uo))
    elif mit_nf and modul == "B" and uo_ausbeute >= 0.60:
        wave_b = WAVE_UO_NACH_NF["B"]
        ausb_b = [w[0] for w in wave_b]
        druck_b = [w[1] for w in wave_b]
        sec_b = [w[2] for w in wave_b]
        p_uo = float(np.interp(uo_ausbeute, ausb_b, druck_b))
        sec_uo = float(np.interp(uo_ausbeute, ausb_b, sec_b))
        hinweise.append(
            f"UO-Ausbeute auf {uo_ausbeute * 100:.1f} % gesetzt (Nach-NF-WAVE Modul B, 60–73 %)."
        )
        if uo_ausbeute > 0.70:
            hinweise.append("Hinweis: Der 73-%-WAVE-Punkt basiert auf 25,0 °C und pH 4,0.")
    else:
        if mit_nf and modul != "B" and uo_ausbeute > 0.59:
            raise ValueError("Für Modul A liegen im Nach-NF-Betrieb keine WAVE-Stützpunkte über 59 % vor.")
        ausbeuten_wave = [w[0] for w in WAVE_UO_ROHWASSER]
        druecke_wave = [w[1] for w in WAVE_UO_ROHWASSER]
        secs_wave = [w[2] for w in WAVE_UO_ROHWASSER]
        if uo_ausbeute > 0.59:
            hinweise.append(
                "UO-Ausbeute > 59 % ohne Nach-NF-Stützpunkte: Rohwasser-WAVE (50–59 %) wird extrapoliert."
            )
        delta_p = float(np.interp(uo_ausbeute, ausbeuten_wave, druecke_wave)) - druecke_wave[0]
        p_uo = p_uo_basis + delta_p
        sec_uo = float(np.interp(uo_ausbeute, ausbeuten_wave, secs_wave))
        hinweise.append(
            f"UO-Ausbeute auf {uo_ausbeute * 100:.1f} % gesetzt (Druck- und SEC-Anpassung aus 18-°C-WAVE-Stützpunkten)."
        )

    a, b, d = uo
    r = np.r_[a + b * feed[:2] + d * p_uo, UO_IONEN, UO_IONEN]
    if np.any((r < 0) | (r > 1)):
        hinweise.append("Das Modell begrenzt den UO-Rückhalt auf 0 bis 100 %.")
    return Stufe("UO", menge, feed, p_uo, sec_uo, np.clip(r, 0, 1), ausbeute=uo_ausbeute)


def simuliere(modul, roh, druck, mit_nf, zulauf=ZULAUF, uo_ausbeute=AUSBEUTE):
    if not np.isfinite(zulauf) or zulauf <= 0:
        raise ValueError("Der Zulaufvolumenstrom muss positiv und endlich sein.")
    if len(roh) != len(STOFFE) or any(
            not lo <= wert <= hi for wert, (lo, hi) in zip(roh, GRENZEN)):
        raise ValueError("Rohwasser außerhalb des Eingabebereichs.")
    if mit_nf and (modul not in NF_DATEN
                   or not NF_DRUCK_GRENZEN[0] <= druck <= NF_DRUCK_GRENZEN[1]):
        raise ValueError("Modul oder NF-Druck ungültig.")
    lo_ausb, hi_ausb = UO_AUSBEUTE_GRENZEN
    if not np.isfinite(uo_ausbeute) or not lo_ausb <= uo_ausbeute <= hi_ausb:
        raise ValueError(
            f"Die UO-Ausbeute muss zwischen {lo_ausb * 100:.0f} und {hi_ausb * 100:.0f} % liegen."
        )

    feed = np.asarray(roh, dtype=float)
    menge = zulauf
    stufen, hinweise = [], []
    if mit_nf:
        nf = _nf_stufe(modul, feed, druck, menge, hinweise)
        stufen.append(nf)
        feed, menge = nf.permeat, nf.produktmenge
    punkte = NACH_NF[modul] if mit_nf else REFERENZ
    stufen.append(
        _uo_stufe(feed, punkte, uo_ausbeute, menge, hinweise, mit_nf=mit_nf, modul=modul)
    )
    return Konzept(stufen, hinweise)

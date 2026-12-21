"""AIX-DEZI, Fall 3: Rechenmodell UO und NF + UO.

Basis (50 % Ausbeute): Stützpunkte aus E190(TP05)15-1, Daten A/B und Modell A/B.
UO-Ausbeute > 50 %: Änderungen aus WAVE (18 °C) relativ zum 50-%-Lauf.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

# --- Grenzen und Konstanten -------------------------------------------------
STOFFE = ("TDS", "Bor", "Mg²⁺", "Ca²⁺")
GRENZEN = ((35000, 42000), (3.06, 3.78), (764, 1290), (306, 453))
ZULAUF = 1000.0  # m³/h
AUSBEUTE = 0.50  # NF fest, UO Standard
UO_AUSBEUTE_GRENZEN = (0.50, 0.59)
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

# WAVE bei 18 °C: Ausbeute, Feed-Druck [bar], SEC [kWh/m³], Permeat-TDS, Permeat-Bor [mg/L].
# Permeatwerte bei 59 % aus dem Trend bis 58 % fortgeschrieben, weil der WAVE-Lauf
# eine andere Elementanzahl hat (dort 266,7 mg/L TDS und 0,89 mg/L Bor).
WAVE_UO_18C = np.array([
    (0.50, 65.5, 4.56, 251.5, 0.89),
    (0.52, 67.6, 4.53, 260.7, 0.90),
    (0.54, 70.1, 4.52, 270.8, 0.91),
    (0.55, 71.5, 4.53, 276.4, 0.92),
    (0.56, 73.0, 4.53, 282.0, 0.93),
    (0.58, 76.2, 4.57, 294.2, 0.94),
    (0.59, 79.7, 4.70, 300.3, 0.945),
])

WAVE_UO_ROHWASSER = (
    (0.50, 65.5, 4.56),
    (0.52, 67.6, 4.53),
    (0.54, 70.1, 4.52),
    (0.55, 71.5, 4.53),
    (0.56, 73.0, 4.53),
    (0.58, 76.2, 4.57),
    (0.59, 79.7, 4.70),
)

WAVE_UO_NACH_NF = {
    "B": (
        (0.60, 56.0, 3.25),
        (0.63, 59.8, 3.30),
        (0.67, 66.2, 3.44),
        (0.70, 72.8, 3.62),
        (0.73, 80.7, 3.85),
    ),
}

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


def _uo_stufe(feed, punkte, ausbeute, menge, hinweise):
    punkt1, punkt2 = punkte
    faktor = (feed[0] - punkt1[1]) / (punkt2[1] - punkt1[1])
    if not 0 <= faktor <= 1:
        hinweise.append("UO-Druck außerhalb der beiden TDS-Stützpunkte extrapoliert.")
    p_basis = punkt1[0] + faktor * (punkt2[0] - punkt1[0])

    # WAVE-Werte bei der gewählten Ausbeute und bei 50 %
    x = WAVE_UO_18C[:, 0]
    neu = np.array([np.interp(ausbeute, x, spalte) for spalte in WAVE_UO_18C[:, 1:].T])
    start = WAVE_UO_18C[0, 1:]
    delta_p, delta_sec = neu[:2] - start[:2]

    koeffizienten, energie = uo_modell()
    a, b, d = koeffizienten
    r_basis = a + b * feed[:2] + d * p_basis
    r_tds_bor = 1 - (1 - r_basis) * neu[2:] / start[2:]
    r = _begrenze(np.r_[r_tds_bor, UO_IONEN, UO_IONEN], "UO", hinweise)

    if not np.isclose(ausbeute, AUSBEUTE):
        hinweise.append(f"UO-Ausbeute {_zahl(round(100 * ausbeute, 1))} %: Änderungen aus "
                        "WAVE (18 °C) auf das Basismodell übertragen.")
    sec = float(np.polyval(energie, p_basis) + delta_sec)
    return Stufe("UO", menge, feed, float(p_basis + delta_p), sec, r, ausbeute)


# --- Einstiegspunkt ---------------------------------------------------------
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


def _uo_stufe(feed, punkte, uo_ausbeute, menge, hinweise, *, mit_nf, modul):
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

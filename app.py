"""Streamlit-Prototyp für den Meerwassercase von AIX-DEZI."""
import hmac

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from simulation import STOFFE, GRENZEN, ZULAUF, ausbeute_grenzen, simuliere

st.set_page_config(page_title="AIX-DEZI · Meerwasser", page_icon="🌊", layout="wide",
                   initial_sidebar_state="expanded")

# Zugang ausschliesslich ueber Streamlit Secrets wie im Brackwasser-Case.
try:
    password = st.secrets.get("password", st.secrets.get("APP_PASSWORD"))
except FileNotFoundError:
    password = None

if not isinstance(password, str) or not password.strip():
    st.error("Zugang gesperrt. Bitte in Streamlit Secrets ein Passwort hinterlegen.")
    st.stop()

if not st.session_state.get("meerwasser_angemeldet"):
    st.title("AIX-DEZI · Meerwasserentsalzung")
    with st.form("login"):
        eingabe = st.text_input("Passwort", type="password")
        if st.form_submit_button("Anmelden"):
            if hmac.compare_digest(eingabe.encode(), password.encode()):
                st.session_state.meerwasser_angemeldet = True
                st.rerun()
            st.error("Bitte prüfe das Passwort.")
    st.stop()

BLAU = "#176B87"
GRUEN = "#07867E"
OCKER = "#AD5C21"
st.markdown("""
<style>
.block-container {max-width:1480px;padding-top:3rem;padding-bottom:3rem}
[data-testid="stMetric"] {border:1px solid #7595a54d;border-radius:12px;padding:12px 16px}
[data-testid="stMetricValue"] {font-size:clamp(1.2rem,2vw,1.85rem)}
.mw-header {padding:16px 22px;background:linear-gradient(110deg,#eaf6f6,#f3f8fc);
            color:#345365;border-radius:12px;margin-bottom:6px}
.mw-header h1 {color:#153b50;font-size:1.9rem;letter-spacing:-.03em;padding:4px 0}
.mw-header small {color:#146e71;letter-spacing:.11em;font-weight:700}
</style>
""", unsafe_allow_html=True)


def de(wert, stellen=2):
    return f"{wert:,.{stellen}f}".translate(str.maketrans(",.", ".,"))


def volumen(q):
    if 0 < q < 0.005:
        return "&lt; 0,01 m³/h"
    return de(q, 2).rstrip("0").rstrip(",") + " m³/h"


MODULE = ("A", "B")
STANDARD_MODUL = "B"
STANDARD_DRUCK = 5.0
STANDARD_ROHWASSER = (35000, 3.40, 764, 306)
STANDARD_UO_AUSBEUTE = 50.0  # in %
STANDARD_UO_AUSBEUTE_NF = 60.0  # in %


def reset():
    # Nur Eingaben zuruecksetzen, das Anlagenkonzept bleibt ausgewaehlt.
    st.session_state["mw_modul"] = STANDARD_MODUL
    st.session_state["mw_druck"] = STANDARD_DRUCK
    st.session_state["mw_zulauf"] = ZULAUF
    st.session_state["mw_uo_ausbeute"] = STANDARD_UO_AUSBEUTE
    st.session_state["mw_uo_ausbeute_nf"] = STANDARD_UO_AUSBEUTE_NF
    for stoff, wert in zip(STOFFE, STANDARD_ROHWASSER):
        st.session_state["mw_" + stoff] = wert


def klassisches_svg(konzept, modul):
    """Gemeinsamer Maßstab und Stromdaten aus der Wasser- und Stoffbilanz."""
    hybrid = len(konzept.stufen) == 2
    daten = {name: (q, c) for name, q, c in konzept.stroeme()}
    # Höhe vergrößert, damit 5 Datenzeilen pro Block bequem Platz haben
    hoehe = 450 if hybrid else 310
    teile = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 {hoehe}" '
        'font-family="Segoe UI, Arial, sans-serif" fill="#142939">',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, wert, groesse=16, gewicht=400, anker="start", farbe="#142939"):
        teile.append(f'<text x="{x}" y="{y + groesse * 0.34}" font-size="{groesse}" '
                     f'font-weight="{gewicht}" text-anchor="{anker}" fill="{farbe}">{wert}</text>')

    def strom(x, y, name, titel=None):
        q, c = daten[name]
        text(x, y, titel or name, 18, 700)
        menge = volumen(q).removesuffix(" m³/h")
        # Hinweis: Falls in STOFFE Mg vor Ca steht, c[2] und c[3] ggf. tauschen
        zeilen = [
            ("Volumenstrom", menge, "m³/h"),
            ("TDS", de(c[0], 1), "mg/L"),
            ("Bor", de(c[1], 2), "mg/L"),
            ("Ca", de(c[2], 1), "mg/L"),
            ("Mg", de(c[3], 1), "mg/L"),
        ]
        for i, (label, wert, einheit) in enumerate(zeilen):
            pos = y + 28 + 23 * i
            text(x, pos, label, 15, farbe="#536877")
            text(x + 170, pos, wert, 16 if len(wert) <= 8 else 13, 600, "end")
            text(x + 178, pos, einheit, 15, farbe="#536877")

    def stufe(x, s):
        teile.append(f'<rect x="{x-74}" y="96" width="148" height="88" rx="8" '
                     'fill="white" stroke="#151d22" stroke-width="1.8"/>')
        text(x, 120, s.name, 21, 700, "middle")
        text(x, 144, "Nanofiltration" if s.name == "NF" else "Umkehrosmose", 15, 400, "middle")
        zusatz = f"Modul {modul} · " if s.name == "NF" else ""
        text(x, 166, zusatz + de(s.druck, 1) + " bar", 14, 400, "middle")

    def leitung(pfad, x=None, y=None):
        teile.append(f'<path d="{pfad}" fill="none" stroke="#142939" stroke-width="2"/>')
        if x is not None:
            teile.append(f'<path d="M{x} {y} l-10 -4 v8 Z"/>')

    uo = 792 if hybrid else 605
    # Rohwasser links (leicht nach oben gerückt, damit es mittig zur Leitung sitzt)
    strom(32, 75, "Rohwasser")
    ziel = 301 if hybrid else uo - 74
    leitung(f"M260 140 H{ziel}", ziel, 140)

    if hybrid:
        stufe(375, konzept.stufen[0])
        leitung("M449 140 H718", 718, 140)
        # NF-Permeat oben etwas höher gesetzt (y=12), damit es nicht die Leitung berührt
        strom(475, 12, "NF-Permeat / UO-Feed", "NF-Permeat")

    stufe(uo, konzept.stufen[-1])
    # Produktleitung & -block
    leitung(f"M{uo+74} 121 h25 q12 0 12 -12 V75 q0 -12 12 -12 H1040", 1040, 63)
    strom(1068, 18, "UO-Permeat / Produkt", "Produkt")

    if hybrid:
        # Konzentrat-Sammelleitung weiter unten (y=345) wegen der höheren Blöcke
        leitung("M375 184 V333 q0 12 12 12 H1040", 1040, 345)
        leitung("M792 184 V345")
        teile.append('<circle cx="792" cy="345" r="5"/>')
        strom(475, 200, "NF-Konzentrat")
        strom(818, 200, "UO-Konzentrat")
        strom(1068, 295, "Gesamtkonzentrat")
    else:
        leitung(f"M{uo+74} 159 h25 q12 0 12 12 V190 q0 12 12 12 H1040", 1040, 202)
        strom(1068, 165, "UO-Konzentrat")

    return "".join(teile) + "</svg>"

def flussbild(konzept, modul):
    titel = f"NF (Modul {modul}) + UO" if len(konzept.stufen) == 2 else "UO"
    st.subheader("Prozessfließbild · " + titel)
    st.image(klassisches_svg(konzept, modul), width="stretch")


def tabelle(df, datei):
    ansicht = df.copy()
    for spalte in df.select_dtypes("number"):
        ansicht[spalte] = df[spalte].map(lambda v: de(v, 2))
    if "Stufe" in ansicht.columns:
        gesamtzeilen = ansicht.index[ansicht["Stufe"] == "Gesamt"]
        ansicht = ansicht.style.set_properties(
            subset=pd.IndexSlice[gesamtzeilen, :],
            **{"background-color": "#E4F4F2", "color": "#124E52", "font-weight": "bold"})
    st.dataframe(ansicht, hide_index=True, width="stretch")
    st.download_button("CSV herunterladen", df.to_csv(index=False, sep=";", decimal=",",
                       float_format="%.2f").encode("utf-8-sig"), datei, "text/csv", key=datei)


def diagramm(fig, einheit, key, modus="group"):
    fig.update_layout(height=350, margin=dict(t=40, b=15, l=12, r=12),
                      barmode=modus, yaxis_title=einheit, separators=",.",
                      legend=dict(orientation="h", y=1.02, yanchor="bottom"),
                      hovermode="x unified")
    fig.update_yaxes(rangemode="tozero", tickformat=",.2~f", hoverformat=",.2f")
    fig.update_traces(hovertemplate="%{y:,.2f}<extra>%{fullData.name}</extra>")
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def vergleich_diagramm(uo, kombi):
    """Je Konzept vier Stoffbalken (links) und ein SEC-Balken (rechts)."""
    fig = go.Figure()
    farben = {"NF": "#058379", "UO": "#174F78"}
    namen = {"NF": "Nanofiltration (NF)", "UO": "Umkehrosmose (UO)"}
    x_stoff = []
    x_sec = []
    daten = {"y": [], "y2": []}
    for start, titel, k in [(0, "UO", uo), (6, "NF + UO", kombi)]:
        nf_pp = 100 * k.stufen[0].rueckhalt if len(k.stufen) == 2 else np.zeros(len(STOFFE))
        for i, stoff in enumerate(STOFFE):
            x_stoff.append(start + i)
            daten["y"].append((titel, stoff, 100 * k.rueckhalt[i], nf_pp[i]))
        x_sec.append(start + len(STOFFE))
        daten["y2"].append((titel, "SEC", k.sec, k.beitraege.get("NF", 0)))
        fig.add_annotation(x=start + 2, y=0, yref="paper", yshift=-51,
                           text=f"<b>{titel}</b>", showarrow=False, font_size=16)
    fig.add_vline(x=5, line_width=1, line_color="#97ABB5", line_dash="dot")

    for achse, xs in [("y", x_stoff), ("y2", x_sec)]:
        energie = achse == "y2"
        einheit = "kWh/m³" if energie else "PP"
        suffix = "" if energie else " %"
        for x, (_, _, gesamt, _) in zip(xs, daten[achse]):
            fig.add_annotation(x=x, y=gesamt, yref=achse, showarrow=False,
                               text=f"<b>{de(gesamt)}{suffix}</b>", yshift=14,
                               font=dict(size=13, color="#B5570D") if energie else dict(size=13))
        for stufe in ("NF", "UO"):
            werte, texte, details = [], [], []
            for titel, parameter, gesamt, nf in daten[achse]:
                # Nur die Beschriftung ausgleichen. Balkenhöhen bleiben ungerundet.
                wert = nf if stufe == "NF" else gesamt - nf
                anzeige = round(nf, 2) if stufe == "NF" else round(gesamt, 2) - round(nf, 2)
                werte.append(wert)
                texte.append(de(anzeige) if wert >= (0.4 if energie else 7) else "")
                details.append([titel, parameter, de(wert, 4), de(gesamt, 4)])
            fig.add_bar(x=xs, y=werte, yaxis=achse, width=0.76,
                        name=namen[stufe], legendgroup=stufe, showlegend=not energie,
                        marker_color=farben[stufe], text=texte, textangle=0,
                        textposition="inside", insidetextanchor="middle",
                        textfont=dict(size=14, color="white"), customdata=details,
                        hovertemplate=("<b>%{customdata[0]} · %{customdata[1]}</b><br>" +
                                       stufe + ": %{customdata[2]} " + einheit +
                                       "<br>Gesamt: %{customdata[3]}" +
                                       (" kWh/m³" if energie else " %") + "<extra></extra>"))

    maximum = max(6, int(np.ceil(max(uo.sec, kombi.sec) * 1.12)))
    fig.update_layout(
        barmode="stack", height=510, separators=",.", hovermode="closest",
        margin=dict(t=65, b=80, l=12, r=12),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.03,
                    yanchor="bottom", traceorder="normal", itemclick=False, itemdoubleclick=False),
        uniformtext=dict(minsize=10, mode="hide"),
        xaxis=dict(tickmode="array", tickvals=list(range(5)) + list(range(6, 11)),
                   ticktext=[*STOFFE, "<b>SEC</b>"] * 2, range=[-0.65, 10.65],
                   showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(title="Gesamtrückhalt [%]", range=[0, 115], dtick=20, fixedrange=True),
        yaxis2=dict(title="SEC [kWh/m³ Endprodukt]", overlaying="y", side="right",
                    range=[0, maximum], dtick=1, showgrid=False, zeroline=False,
                    color="#B5570D", fixedrange=True))
    return fig


# --- Sidebar ----------------------------------------------------------------
with st.sidebar:
    st.header("Simulationseingaben")
    variante = st.radio("Anlagenkonzept", ["UO", "NF + UO"], index=1,
                        horizontal=True, key="mw_konzept")
    with st.expander("NF – Nanofiltration", expanded=True):
        modul = st.radio("Membranmodul", MODULE, index=MODULE.index(STANDARD_MODUL), key="mw_modul",
                         horizontal=True, format_func=lambda m: "Modul " + m)
        druck = st.slider("NF-Druck [bar]", 4.0, 14.0, STANDARD_DRUCK, 0.1, key="mw_druck")

    min_roh_f, max_roh_f = ausbeute_grenzen(modul, False)
    min_nf_f, max_nf_f = ausbeute_grenzen(modul, True)
    min_roh, max_roh = round(100 * min_roh_f, 1), round(100 * max_roh_f, 1)
    max_nf = round(100 * max_nf_f, 1)
    min_nf = 60.0 if max_nf >= 60.0 else round(100 * min_nf_f, 1)

    with st.expander("UO – Umkehrosmose", expanded=True):
        if variante == "UO":
            cur_roh = st.session_state.get("mw_uo_ausbeute", STANDARD_UO_AUSBEUTE)
            st.session_state["mw_uo_ausbeute"] = float(np.clip(cur_roh, min_roh, max_roh))
            uo_roh = (
                st.slider(
                    "UO-Ausbeute [%]",
                    min_roh,
                    max_roh,
                    float(np.clip(STANDARD_UO_AUSBEUTE, min_roh, max_roh)),
                    0.5,
                    key="mw_uo_ausbeute",
                )
                / 100.0
            )
            cur_nf = st.session_state.get("mw_uo_ausbeute_nf", STANDARD_UO_AUSBEUTE_NF)
            uo_nf = float(np.clip(cur_nf, min_nf, max_nf)) / 100.0
        else:
            cur_nf = st.session_state.get("mw_uo_ausbeute_nf", STANDARD_UO_AUSBEUTE_NF)
            st.session_state["mw_uo_ausbeute_nf"] = float(np.clip(cur_nf, min_nf, max_nf))
            uo_nf = (
                st.slider(
                    "UO-Ausbeute nach NF [%]",
                    min_nf,
                    max_nf,
                    float(np.clip(STANDARD_UO_AUSBEUTE_NF, min_nf, max_nf)),
                    0.5,
                    key="mw_uo_ausbeute_nf",
                )
                / 100.0
            )
            cur_roh = st.session_state.get("mw_uo_ausbeute", STANDARD_UO_AUSBEUTE)
            uo_roh = float(np.clip(cur_roh, min_roh, max_roh)) / 100.0

    st.subheader("Rohwasser")
    zulauf = st.number_input("Zulaufvolumenstrom [m³/h]", min_value=0.01,
                             value=ZULAUF, step=10.0, format="%.2f", key="mw_zulauf")
    roh = []
    for stoff, (lo, hi), start, schritt in zip(STOFFE, GRENZEN,
            STANDARD_ROHWASSER, (100, 0.01, 1, 1)):
        key = "mw_" + stoff
        roh.append(st.slider(f"{stoff} [mg/L]", lo, hi, start,
                             schritt, key=key))
    st.caption(f"{volumen(zulauf)} Zulauf · NF 50 % Ausbeute")
    st.button("Standardwerte wiederherstellen", on_click=reset, width="stretch")

# --- Simulation (UO-Ausbeute wird hier an das Rechenmodell übergeben) --------
konzepte = {"UO": simuliere(modul, roh, druck, False, zulauf, uo_ausbeute=uo_roh),
            "NF + UO": simuliere(modul, roh, druck, True, zulauf, uo_ausbeute=uo_nf)}
aktiv = konzepte[variante]
st.markdown("""<div class="mw-header"><small>AIX-DEZI &nbsp; / &nbsp; STEP CONSULTING</small>
<h1>Meerwasserentsalzung</h1>Vergleich der Umkehrosmose mit und ohne vorgeschaltete Nanofiltration</div>""",
            unsafe_allow_html=True)
flussbild(aktiv, modul)

einzel, vergleich = st.tabs(["Bilanz & Stoffströme", "Konzeptvergleich"])

with einzel:
    uo_stufe = aktiv.stufen[-1]
    kennzahlen = [
        ("Wasserausbeute", de(100 * aktiv.menge / zulauf, 1) + " %"),
        ("UO-Druck", de(uo_stufe.druck, 1) + " bar"),
        ("TDS im Produkt", de(aktiv.produkt[0], 1) + " mg/L"),
        ("Bor im Produkt", de(aktiv.produkt[1], 2) + " mg/L"),
        ("UO-Konzentrat TDS", de(uo_stufe.konzentrat[0], 0) + " mg/L"),
        ("Gesamt-SEC", de(aktiv.sec, 2) + " kWh/m³"),
    ]
    for spalte, (titel, wert) in zip(st.columns(len(kennzahlen)), kennzahlen):
        spalte.metric(titel, wert)
    st.subheader("Wasser- und Stoffbilanz")
    daten = [{"Prozessstrom": name, "Q [m³/h]": q,
              **{f"{stoff} [mg/L]": v for stoff, v in zip(STOFFE, c)}}
             for name, q, c in aktiv.stroeme()]
    tabelle(pd.DataFrame(daten), f"Meerwasser_{modul}_{'NF_UO' if len(aktiv.stufen)==2 else 'UO'}.csv")
    st.subheader("Konzentration nach Prozessstrom")
    stoff = st.radio("Stoff", STOFFE, horizontal=True, label_visibility="collapsed")
    konz = go.Figure(go.Bar(x=[d["Prozessstrom"] for d in daten],
                           y=[d[f"{stoff} [mg/L]"] for d in daten],
                           marker_color=[OCKER if "Konzentrat" in d["Prozessstrom"] else
                                         GRUEN if "Produkt" in d["Prozessstrom"] else BLAU for d in daten],
                           text=[de(d[f"{stoff} [mg/L]"], 2) for d in daten], textposition="outside", cliponaxis=False))
    diagramm(konz, f"{stoff} [mg/L]", "stroeme")

with vergleich:
    uo, kombi = konzepte.values()
    st.subheader(f"UO und NF + UO mit Modul {modul}")
    st.caption(f"Identisches Rohwasser für beide Konzepte · NF-Druck {de(druck,1)} bar · "
               f"UO-Ausbeute reine UO {de(100 * uo_roh, 1)} % · nach NF {de(100 * uo_nf, 1)} %")
    ausgabe = []
    for name, konzept in konzepte.items():
        for stufe in konzept.stufen:
            ausgabe.append([name, stufe.name, stufe.sec, *stufe.rueckhalt * 100])
        ausgabe.append([name, "Gesamt", konzept.sec, *konzept.rueckhalt * 100])
    tabelle(pd.DataFrame(ausgabe, columns=["Konzept", "Stufe", "SEC [kWh/m³]",
             *[f"Rückhalt {s} [%]" for s in STOFFE]]), f"Vergleich_Modul_{modul}.csv")
    st.caption("SEC je m³ Stufenpermeat bzw. Endprodukt. Rückhalt bezogen auf den jeweiligen Stufenzulauf bzw. das Rohwasser.")
    st.subheader("Gesamtrückhalt und Energieverbrauch")
    st.caption(f"Modul {modul} · NF-Druck {de(druck, 1)} bar · Rohwasser in mg/L · " +
               " / ".join(f"{s} {de(v, 2 if s == 'Bor' else 0)}" for s, v in zip(STOFFE, roh)))
    st.plotly_chart(vergleich_diagramm(uo, kombi), width="stretch", key="mw_gesamtvergleich",
                    config={"displaylogo": False, "toImageButtonOptions": {
                        "filename": f"Meerwasser_Modul_{modul}_Vergleich", "width": 1300,
                        "height": 550, "scale": 2}})
    st.caption("Über den Säulen steht der Gesamtwert. Links gilt der Rückhalt in %, "
               "mit Stufenbeiträgen in Prozentpunkten (PP) bezogen auf das Rohwasser. "
               "Rechts gilt die SEC je m³ Endprodukt. Rundungsdifferenzen sind im angezeigten "
               "UO-Anteil ausgeglichen. Die Detailwerte erscheinen beim Überfahren der Säulen.")
    l, r = st.columns(2)
    with l:
        st.subheader("Energie je m³ Endprodukt")
        fig = go.Figure()
        for name, farbe in [("UO", BLAU), ("NF", GRUEN)]:
            werte = [k.beitraege.get(name, 0) for k in konzepte.values()]
            anzeige = [round(k.sec, 2) - round(k.beitraege.get("NF", 0), 2)
                       if name == "UO" else v for k, v in zip(konzepte.values(), werte)]
            fig.add_bar(name=name, x=list(konzepte), y=werte, marker_color=farbe,
                        text=[de(v, 2) if v else "" for v in anzeige], textposition="inside")
        diagramm(fig, "kWh/m³ Produktwasser", "energie", "stack")
    with r:
        st.subheader("Wasserausbeute")
        fig = go.Figure()
        for name, farbe, werte in [("Produkt", GRUEN, [uo.menge, kombi.menge]),
                                    ("Konzentrat", OCKER, [zulauf-uo.menge, zulauf-kombi.menge])]:
            fig.add_bar(name=name, x=list(konzepte), y=werte, marker_color=farbe,
                        text=[volumen(v) for v in werte], textposition="inside")
        diagramm(fig, "Volumenstrom [m³/h]", "wasser", "stack")
    st.subheader("Qualität des Produktwassers")
    tabelle(pd.DataFrame([[name, *k.produkt] for name, k in konzepte.items()],
            columns=["Konzept", *[s+" [mg/L]" for s in STOFFE]]), f"Produktwasser_{modul}.csv")

# Hinweise des aktiven Konzepts, ohne Doppelungen
if aktiv.hinweise:
    st.info(f"{variante} · " + " ".join(dict.fromkeys(aktiv.hinweise)), icon="ℹ️")

with st.expander("Modellannahmen und Gültigkeitsbereich"):
    st.write("Die UO-Referenz bleibt bei gleichem Rohwasser für beide Module gleich. "
             "Die Regressionen für Rückhalt und Energie nutzen alle sechs UO-Simulationspunkte "
             "aus 15-1 und setzen vergleichbare UO-Bedingungen voraus. Nach NF wird der UO-Druck "
             "aus dem Permeat-TDS und den beiden Druckstützpunkten des jeweiligen Moduls berechnet.")
    st.write("Die NF arbeitet mit 70 % Pumpenwirkungsgrad und fester Ausbeute von 50 %. "
             "Die UO-Rückhalte für Magnesium und Calcium sind mit je 99,5 % angesetzt. "
             "Der UO-Druck folgt dem jeweiligen Feed-TDS.")
    st.write(f"Bei {de(100 * uo_nf, 1)} % UO-Ausbeute nach NF benötigt die Kombination "
             f"{de(1 / uo_nf)} m³ NF-Permeat je m³ Endprodukt. "
             "Die Energieangaben enthalten keine zusätzliche Energierückgewinnung oder Nebenaggregate.")
    st.write("Die maximale UO-Ausbeute richtet sich nach den WAVE-Stützpunkten: reine UO und "
             "NF Modul A bis 59 %, NF Modul B bis 73 %. Bis 59 % ohne NF-Stützpunkte gelten die "
             "Änderungen aus den 18-°C-WAVE-Läufen (Rotes Meer) gegenüber 50 %. Für Modul B "
             "nach NF wird zwischen dem Modellwert bei 50 % und den WAVE-Punkten ab 60 % "
             "interpoliert. Der Rückhalt wird am 50-%-Betriebspunkt berechnet und mit dem WAVE-"
             "Anstieg von Permeat-TDS und Bor skaliert. Werte über 59 % sind aus dem Trend "
             "fortgeschrieben, der 59-%-Punkt aus dem Trend bis 58 %. Mg und Ca bleiben "
             "ausbeuteunabhängig.")
    st.write("Das Modell beruht auf zwei NF-Feedmatrizen pro Modul. Frei kombinierte Eingaben können "
             "davon abweichen. Die Borprognose der UO ist vorläufig.")

"""Plotly-Figuren: Zellenraster mit Ketten, Gradverteilung, Qubits über M, Heuristik gegen Konstruktion, Kurven der Kettenstärke. Alle Achsen fest (fixedrange)."""
from __future__ import annotations

import plotly.graph_objects as go

import qeb_constants as C
from qeb_chimera import cdecode, cidx

GRAU = "rgba(150,150,150,0.55)"
GRAU_HELL = "rgba(150,150,150,0.35)"


def kettenfarbe(v: int, n: int) -> str:
    """Eine Farbe je Kette (gleichmäßig über den Farbkreis verteilt)."""
    return f"hsl({int(360 * v / max(n, 1))}, 70%, 45%)"


def _achsen(fig, x=None, y=None):
    fig.update_xaxes(fixedrange=True, **(x or {}))
    fig.update_yaxes(fixedrange=True, **(y or {}))
    return fig


def zellenraster(M: int, L: int, ketten, titel: str = "") -> go.Figure:
    """Chimera C_{M,M,L} als Raster: je Zelle L waagerechte und L senkrechte Qubits (Linien); die Qubits einer Kette sind in einer Farbe, unbenutzte grau.
    Zwischen benachbarten Zellen liegt eine kleine Lücke, ein Kettenkoppler (beide Qubits in derselben Kette) ist als kurzer Strich in der Kettenfarbe gezeichnet, ein Punkt markiert den
    Koppler innerhalb einer Zelle, über den die Kette dort von waagerecht auf senkrecht wechselt."""
    LUECKE = 0.07
    besitzer = {}
    for v, ch in enumerate(ketten):
        for q in ch:
            besitzer[q] = v

    def strecke(q):
        x, y, u, k = cdecode(M, L, q)
        off = (k + 0.5) / L
        if u == 0:
            return (x + LUECKE, M - (y + off)), (x + 1 - LUECKE, M - (y + off))
        return (x + off, M - (y + LUECKE)), (x + off, M - (y + 1 - LUECKE))

    n = len(ketten)
    fig = go.Figure()
    gx, gy = [], []
    spuren = {v: ([], [], []) for v in range(n)}
    for q in range(2 * L * M * M):
        (x1, y1), (x2, y2) = strecke(q)
        if q in besitzer:
            sx, sy, st = spuren[besitzer[q]]
            sx += [x1, x2, None]
            sy += [y1, y2, None]
            st += [f"Kette {besitzer[q]} ({len(ketten[besitzer[q]])} Qubits)"] * 2 + [None]
        else:
            gx += [x1, x2, None]
            gy += [y1, y2, None]
    fig.add_trace(go.Scatter(x=gx, y=gy, mode="lines", line=dict(color=GRAU_HELL, width=2), hoverinfo="skip", showlegend=False))
    for v in range(n):
        sx, sy, st = spuren[v]
        ch = set(ketten[v])
        px, py = [], []
        for q in ketten[v]:
            x, y, u, k = cdecode(M, L, q)
            off = (k + 0.5) / L
            if u == 0 and cidx(M, L, x + 1, y, 0, k) in ch and x + 1 < M:  # Kettenkoppler zur Zelle rechts
                sx += [x + 1 - LUECKE, x + 1 + LUECKE, None]
                sy += [M - (y + off)] * 2 + [None]
                st += [None] * 3
            if u == 1 and y + 1 < M and cidx(M, L, x, y + 1, 1, k) in ch:  # Kettenkoppler zur Zelle darunter
                sx += [x + off] * 2 + [None]
                sy += [M - (y + 1 - LUECKE), M - (y + 1 + LUECKE), None]
                st += [None] * 3
            if u == 0:  # Koppler innerhalb der Zelle zu einem senkrechten Qubit derselben Kette: Punkt im Kreuzungspunkt
                for k2 in range(L):
                    if cidx(M, L, x, y, 1, k2) in ch:
                        px.append(x + (k2 + 0.5) / L)
                        py.append(M - (y + off))
        fig.add_trace(go.Scatter(x=sx, y=sy, mode="lines", line=dict(color=kettenfarbe(v, n), width=4), text=st, hoverinfo="text", showlegend=False))
        if px:
            fig.add_trace(go.Scatter(x=px, y=py, mode="markers", marker=dict(color=kettenfarbe(v, n), size=6), hoverinfo="skip", showlegend=False))
    for i in range(M + 1):
        fig.add_shape(type="line", x0=i, x1=i, y0=0, y1=M, line=dict(color="rgba(128,128,128,0.25)", width=1, dash="dot"))
        fig.add_shape(type="line", x0=0, x1=M, y0=i, y1=i, line=dict(color="rgba(128,128,128,0.25)", width=1, dash="dot"))
    fig.update_layout(title=dict(text=titel, font=dict(size=14)) if titel else None, height=min(560, 90 * M + 90), margin=dict(l=10, r=10, t=40 if titel else 10, b=10),
                      plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    _achsen(fig, dict(visible=False, range=[-0.05, M + 0.05]), dict(visible=False, range=[-0.05, M + 0.05], scaleanchor="x", scaleratio=1))
    return fig


def gradverteilung(verteilung: dict[int, int]) -> go.Figure:
    """Zahl der Qubits je Grad."""
    grade = sorted(verteilung)
    fig = go.Figure(go.Bar(x=[str(g) for g in grade], y=[verteilung[g] for g in grade], marker_color=C.COLOR_LINE, text=[verteilung[g] for g in grade], textposition="outside"))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Grad eines Qubits (Zahl der Koppler)", yaxis_title="Zahl der Qubits")
    return _achsen(fig, dict(type="category"), dict(rangemode="tozero"))


def qubits_ueber_m(zeilen: list[dict], m_aktuell: int) -> go.Figure:
    """Qubits der Dreieckskonstruktion K_{4M} in C_M (roh und beschnitten) gegen die Gradschranke, über M; die gewählte Größe ist markiert."""
    ms = [z["M"] for z in zeilen]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ms, y=[z["roh"] for z in zeilen], mode="lines+markers", name="Konstruktion roh (4M(M+1))", line=dict(color=C.COLOR_LINE)))
    fig.add_trace(go.Scatter(x=ms, y=[z["beschnitten"] for z in zeilen], mode="lines+markers", name="Konstruktion beschnitten", line=dict(color=C.COLOR_CHOSEN, dash="dash")))
    fig.add_trace(go.Scatter(x=ms, y=[z["schranke"] for z in zeilen], mode="lines+markers", name="Gradschranke (Untergrenze)", line=dict(color="#c0504d")))
    fig.add_vline(x=m_aktuell, line=dict(color="rgba(128,128,128,0.6)", dash="dot"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="M (Zellen je Seite), n = 4M", yaxis_title="Qubits (Summe der Kettenlängen)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return _achsen(fig, dict(dtick=1))


def heuristik_balken(schranke, konstruktion, heuristik, titel="") -> go.Figure:
    """Drei Balken in Qubits: Gradschranke, beschnittene Konstruktion (falls es eine gibt), beste Heuristik-Einbettung (falls es eine gibt)."""
    namen, werte, farben = ["Gradschranke"], [schranke], ["#c0504d"]
    if konstruktion is not None:
        namen.append("Konstruktion (beschnitten)")
        werte.append(konstruktion)
        farben.append(C.COLOR_CHOSEN)
    if heuristik is not None:
        namen.append("Eigene Heuristik (beste)")
        werte.append(heuristik)
        farben.append(C.COLOR_LINE)
    fig = go.Figure(go.Bar(x=namen, y=werte, marker_color=farben, text=werte, textposition="outside"))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40 if titel else 20, b=10), yaxis_title="Qubits", title=dict(text=titel, font=dict(size=14)) if titel else None)
    return _achsen(fig, None, dict(rangemode="tozero"))


def kettenkurve(raster: list[float], intakt: list[float], dekodiert: list[float], r_stern: float, r: float, ocean: float | None) -> go.Figure:
    """Anteil unversehrter und Anteil optimal dekodierter Grundzustände über r; r* und das gewählte r sind markiert, die Ocean-Voreinstellung (Stufe S), wenn sie im Bereich liegt."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=raster, y=intakt, mode="lines+markers", name="alle Ketten unversehrt (Anteil der Grundzustände)", line=dict(color=C.COLOR_CHOSEN), marker=dict(size=4)))
    fig.add_trace(go.Scatter(x=raster, y=dekodiert, mode="lines+markers", name="zu einem logischen Optimum dekodiert (Anteil der Grundzustände)", line=dict(color=C.COLOR_LINE, dash="dash"), marker=dict(size=4)))
    fig.add_vline(x=r_stern, line=dict(color="#c0504d", width=2), annotation_text=f"r* = {r_stern:.2f}", annotation_position="top left")
    fig.add_vline(x=r, line=dict(color="rgba(128,128,128,0.8)", dash="dot"), annotation_text=f"r = {r:.2f}", annotation_position="top right")
    if ocean is not None and ocean <= raster[-1]:
        fig.add_vline(x=ocean, line=dict(color="rgba(160,100,0,0.8)", dash="dashdot"), annotation_text="Ocean (S)", annotation_position="bottom right")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Kettenstärke r (in Einheiten der größten Kopplung)", yaxis_title="Anteil der Grundzustände",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return _achsen(fig, dict(range=[raster[0], raster[-1]]), dict(range=[-0.03, 1.08]))

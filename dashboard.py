"""
Obiectiv 3 (Bonus) - Raport interactiv pentru analiza datelor de mentenanță predictivă
Biblioteci: Pandas, Plotly, Dash
Set de date: predictive_maintenance.csv
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output

# ==============================================================================
# 1. ÎNCĂRCAREA ȘI PREGĂTIREA DATELOR PENTRU VIZUALIZARE
# ==============================================================================
# Încărcăm setul cu unități fizice reale (Nm, rpm, min, K) pentru interpretabilitate vizuală
df = pd.read_csv('predictive_maintenance.csv')

# Aplicăm regulile de consistență logică din Obiectivul 1 (fără standardizare Z-score):
# - Eliminăm înregistrările contradictorii (Target == 1 și No Failure)
df = df[~((df['Target'] == 1) & (df['Failure Type'] == 'No Failure'))].copy()
# - Corectăm cazurile Random Failures unde Target era 0 -> devine 1
df.loc[df['Failure Type'] == 'Random Failures', 'Target'] = 1

# Adăugăm o etichetă text clară pentru legendă și grupăm uzura sculei în intervale de 20 min
df['Stare Utilaj'] = df['Target'].map({0: 'Funcțional (0)', 1: 'Defect (1)'})
df['Interval Uzură [min]'] = (df['Tool wear [min]'] // 20) * 20

# ==============================================================================
# 2. EXPORT RAPORT STATIC/INTERACTIV HTML (PENTRU ARHIVARE ÎN REPOSITORY)
# ==============================================================================
def genereaza_raport_html(data: pd.DataFrame, filename: str = 'raport_interactiv.html'):
    """Construiește o pagină HTML de tip raport cu 4 tipuri diferite de grafice Plotly."""
    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"type": "domain"}, {"type": "xy"}],
               [{"type": "xy"}, {"type": "xy"}]],
        subplot_titles=(
            "1. Distribuția utilajelor pe calitate (Donut Chart)",
            "2. Tipuri de defecțiuni pe calitate (Bar Chart)",
            "3. Cuplu vs. Turație pe starea utilajului (Scatter Chart)",
            "4. Rata de defecțiune în funcție de uzura sculei (Line Chart)"
        ),
        vertical_spacing=0.14,
        horizontal_spacing=0.10
    )

    # Grafic 1: Donut Chart - Distribuția claselor Type (L, M, H)
    type_counts = data['Type'].value_counts()
    fig.add_trace(
        go.Pie(labels=type_counts.index, values=type_counts.values, hole=0.45, name="Calitate"),
        row=1, col=1
    )

    # Grafic 2: Bar Chart - Tipuri de defecțiuni (excluzând No Failure)
    defects_only = data[data['Failure Type'] != 'No Failure']
    for quality in ['L', 'M', 'H']:
        sub = defects_only[defects_only['Type'] == quality]['Failure Type'].value_counts()
        fig.add_trace(
            go.Bar(x=sub.values, y=sub.index, orientation='h', name=f"Calitate {quality}"),
            row=1, col=2
        )

    # Grafic 3: Scatter Chart - Torque vs Rotational Speed
    for target_val, label, color in [(0, 'Funcțional (0)', '#2b8cbe'), (1, 'Defect (1)', '#e34a33')]:
        sub = data[data['Target'] == target_val]
        fig.add_trace(
            go.Scattergl(
                x=sub['Rotational speed [rpm]'],
                y=sub['Torque [Nm]'],
                mode='markers',
                marker=dict(size=5, opacity=0.65, color=color),
                name=label
            ),
            row=2, col=1
        )

    # Grafic 4: Line Chart - Rata de defecțiune (%) pe intervale de uzură
    wear_trend = data.groupby('Interval Uzură [min]', as_index=False)['Target'].mean()
    wear_trend['Rata Defectare (%)'] = wear_trend['Target'] * 100
    fig.add_trace(
        go.Scatter(
            x=wear_trend['Interval Uzură [min]'],
            y=wear_trend['Rata Defectare (%)'],
            mode='lines+markers',
            line=dict(color='#d95f0e', width=3),
            name='Rată defectare (%)'
        ),
        row=2, col=2
    )

    fig.update_layout(
        title_text="Raport Analiză Mentenanță Predictivă (Machine Predictive Maintenance)",
        barmode='stack',
        height=850,
        template='plotly_white',
        showlegend=True
    )
    fig.update_xaxes(title_text="Număr defecțiuni", row=1, col=2)
    fig.update_xaxes(title_text="Turație [rpm]", row=2, col=1)
    fig.update_yaxes(title_text="Cuplu [Nm]", row=2, col=1)
    fig.update_xaxes(title_text="Uzură sculă [min]", row=2, col=2)
    fig.update_yaxes(title_text="Rată defectare (%)", row=2, col=2)

    fig.write_html(filename)
    print(f"Raportul HTML interactiv a fost salvat în '{filename}'.")

genereaza_raport_html(df)

# ==============================================================================
# 3. APLICAȚIE INTERACTIVĂ DASH (SERVER LOCAL CU FILTRE LIVE)
# ==============================================================================
app = Dash(__name__)

app.layout = html.Div(style={'fontFamily': 'Arial, sans-serif', 'padding': '20px', 'backgroundColor': '#f8f9fa'}, children=[
    html.H2("Dashboard Mentenanță Predictivă — Analiză Vizuală", style={'textAlign': 'center', 'color': '#1f2937'}),

    # Filtru interactiv pe calitatea utilajului (echivalent Slicer din Power BI)
    html.Div([
        html.Label("Filtrează după calitatea utilajului (Type):", style={'fontWeight': 'bold'}),
        dcc.Checklist(
            id='filtru-calitate',
            options=[
                {'label': ' Low (L)', 'value': 'L'},
                {'label': ' Medium (M)', 'value': 'M'},
                {'label': ' High (H)', 'value': 'H'}
            ],
            value=['L', 'M', 'H'],
            inline=True,
            style={'marginTop': '8px'}
        )
    ], style={'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '8px', 'marginBottom': '20px'}),

    # Carduri KPI dinamice
    html.Div(id='kpi-cards', style={'display': 'flex', 'justifyContent': 'space-between', 'gap': '15px', 'marginBottom': '20px'}),

    # Grilă 2x2 cu cele 4 tipuri de grafice
    html.Div([
        dcc.Graph(id='grafic-donut', style={'width': '49%', 'display': 'inline-block'}),
        dcc.Graph(id='grafic-bar', style={'width': '49%', 'display': 'inline-block', 'float': 'right'}),
    ]),
    html.Div([
        dcc.Graph(id='grafic-scatter', style={'width': '49%', 'display': 'inline-block'}),
        dcc.Graph(id='grafic-line', style={'width': '49%', 'display': 'inline-block', 'float': 'right'}),
    ], style={'marginTop': '15px'})
])

@app.callback(
    [Output('kpi-cards', 'children'),
     Output('grafic-donut', 'figure'),
     Output('grafic-bar', 'figure'),
     Output('grafic-scatter', 'figure'),
     Output('grafic-line', 'figure')],
    [Input('filtru-calitate', 'value')]
)
def actualizeaza_dashboard(calitati_selectate):
    dff = df[df['Type'].isin(calitati_selectate)]

    # Calcul KPI-uri
    total_utilaje = len(dff)
    total_defecte = int(dff['Target'].sum())
    rata_defect = (dff['Target'].mean() * 100) if total_utilaje > 0 else 0
    cuplu_mediu = dff['Torque [Nm]'].mean() if total_utilaje > 0 else 0

    card_style = {'backgroundColor': 'white', 'padding': '15px', 'borderRadius': '8px',
                  'flex': '1', 'textAlign': 'center', 'boxShadow': '0 1px 3px rgba(0,0,0,0.1)'}
    kpis = [
        html.Div([html.H4("Total Utilaje"), html.H3(f"{total_utilaje:,}")], style=card_style),
        html.Div([html.H4("Total Defecțiuni"), html.H3(f"{total_defecte}")], style=card_style),
        html.Div([html.H4("Rată Defecțiune"), html.H3(f"{rata_defect:.2f}%")], style=card_style),
        html.Div([html.H4("Cuplu Mediu"), html.H3(f"{cuplu_mediu:.1f} Nm")], style=card_style),
    ]

    # 1. Donut Chart
    fig_donut = px.pie(
        dff, names='Type', hole=0.45,
        title="1. Distribuția utilajelor pe calitate (Donut Chart)",
        template='plotly_white'
    )

    # 2. Bar Chart (doar defecțiunile reale)
    defecte_df = dff[dff['Failure Type'] != 'No Failure']
    fig_bar = px.histogram(
        defecte_df, y='Failure Type', color='Type', barmode='group',
        title="2. Tipuri de defecțiuni după calitate (Bar Chart)",
        template='plotly_white'
    ).update_layout(xaxis_title="Număr defecțiuni", yaxis_title="Tip defecțiune")

    # 3. Scatter Chart
    fig_scatter = px.scatter(
        dff, x='Rotational speed [rpm]', y='Torque [Nm]', color='Stare Utilaj',
        color_discrete_map={'Funcțional (0)': '#2b8cbe', 'Defect (1)': '#e34a33'},
        opacity=0.65,
        title="3. Relația Cuplu vs. Turație (Scatter Chart)",
        template='plotly_white'
    )

    # 4. Line Chart
    trend = dff.groupby('Interval Uzură [min]', as_index=False)['Target'].mean()
    trend['Rata Defectare (%)'] = trend['Target'] * 100
    fig_line = px.line(
        trend, x='Interval Uzură [min]', y='Rata Defectare (%)', markers=True,
        title="4. Evoluția ratei de defecțiune pe uzura sculei (Line Chart)",
        template='plotly_white'
    )

    return kpis, fig_donut, fig_bar, fig_scatter, fig_line

if __name__ == '__main__':
    # La rulare, deschide http://127.0.0.1:8050/ în browser pentru raportul interactiv
    app.run(debug=True)
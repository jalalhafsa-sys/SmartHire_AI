"""Graphiques fondés exclusivement sur les données affichées."""
import plotly.express as px

INDIGO = '#6753D9'


def bar(frame, x, y, title, score=False):
    fig = px.bar(frame, x=x, y=y, orientation='h', text=x,
                 color_discrete_sequence=[INDIGO], title=title)
    fig.update_traces(texttemplate='%{x:.4f}' if score else '%{x}',
                      hovertemplate='%{y}<br>%{x}<extra></extra>',
                      textposition='outside', cliponaxis=False, textfont_size=11)
    fig.update_layout(template='plotly_white', paper_bgcolor='rgba(0,0,0,0)',
                      plot_bgcolor='rgba(0,0,0,0)', font_color='#25304A',
                      font_family='Inter, Segoe UI, sans-serif',
                      yaxis={'autorange':'reversed', 'title':None},
                      margin=dict(l=10,r=35,t=60,b=30), height=max(330,len(frame)*35+100))
    # Les intitulés complets restent accessibles au survol ; les axes restent lisibles sur mobile.
    labels = [str(v) for v in frame[y]]
    fig.update_yaxes(tickvals=labels,
                     ticktext=[v[:25]+'…' if len(v)>26 else v for v in labels],
                     tickfont=dict(color='#66728A',size=11))
    fig.update_xaxes(tickfont=dict(color='#66728A',size=11))
    if score:
        fig.update_xaxes(range=[-1,1], title='Similarité cosinus · −1 à 1')
    return fig

"""Navigation des espaces Recruteur et Candidat et des pages complémentaires."""
import streamlit as st

PAGES = ['Dashboard', 'Analyse de CV', 'Espace Recruteur', 'Analytics']


def go(page):
    st.session_state['navigation'] = page


def reset():
    revision = st.session_state.get('upload_revision', 0) + 1
    for key in list(st.session_state):
        if key != 'navigation':
            del st.session_state[key]
    st.session_state['upload_revision'] = revision


def sidebar():
    with st.sidebar:
        st.markdown('<div class="brand">◈ SmartHire<span>-AI</span></div>', unsafe_allow_html=True)
        st.caption('Le sens au service de votre carrière')
        st.divider()
        if st.session_state.get('navigation') not in PAGES:
            st.session_state['navigation'] = 'Dashboard'
        icons = dict(zip(PAGES, ['▦', '↥', '◎', '▥']))
        page = st.radio('Votre espace', PAGES, key='navigation', label_visibility='collapsed',
                        format_func=lambda name: icons[name]+'  '+{'Dashboard':'Accueil','Analyse de CV':'Espace Candidat','Analytics':'Analyse du catalogue'}.get(name,name))
        st.divider()
        st.caption('MASTER SDIA · NLP & MACHINE LEARNING')
        st.caption('Vos documents restent dans votre session. Aucun envoi à un service OCR externe.')
        st.button('Réinitialiser l’analyse', on_click=reset, width='stretch')
    return page

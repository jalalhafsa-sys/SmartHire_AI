"""Interface recruteur ; les cartes n'affichent que la projection sécurisée des CV."""
import streamlit as st
from app import recruiter
from app.components import heading


def render(cvs,vectors,stamp,load_encoder):
    heading('Espace Recruteur','Décrivez votre offre et découvrez les cinq CV les plus proches sémantiquement.')
    st.caption(f'{len(cvs):,} CV disponibles · Toute offre peut être saisie librement, sans sélection dans le catalogue.'.replace(',',' '))
    previous=st.session_state.get('recruiter_offer_snapshot',{})
    for key in ['recruiter_title','recruiter_description','recruiter_skills']:
        if key not in st.session_state:
            st.session_state[key]=previous.get(key,'')
    with st.form('recruiter_offer'):
        title=st.text_input('Intitulé du poste',key='recruiter_title',max_chars=300,placeholder='Ex. : Comptable, développeur logiciel, enseignant…')
        description=st.text_area('Description de l’offre',key='recruiter_description',height=180,max_chars=140000,placeholder='Missions, expérience attendue, responsabilités…')
        skills=st.text_area('Compétences recherchées',key='recruiter_skills',height=90,max_chars=9000,placeholder='Outils, compétences techniques et professionnelles…')
        submitted=st.form_submit_button('Rechercher les CV pertinents',type='primary',width='stretch')
    if submitted:
        st.session_state.pop('recruiter_result',None)
        st.session_state.recruiter_offer_snapshot=dict(recruiter_title=title,recruiter_description=description,recruiter_skills=skills)
        try:
            clean=recruiter.build_offer(title,description,skills)
            model,lock=load_encoder()
            with st.spinner('Encodage de votre offre et comparaison avec les CV…'),lock:
                result=recruiter.search_cvs(clean,model,vectors)
            st.session_state.recruiter_result=(stamp,result)
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            st.error('Recherche indisponible : vérifiez les fichiers CV et le cache MiniLM local.')
    saved=st.session_state.get('recruiter_result')
    if saved and saved[0]!=stamp:
        st.session_state.pop('recruiter_result',None)
        st.warning('Les exports CV ont changé. Relancez votre recherche.')
        saved=None
    if not saved:
        st.info('Renseignez votre offre puis lancez la recherche pour obtenir un classement réel des CV.')
        return
    cards=recruiter.safe_cards(cvs,saved[1])
    st.subheader('Les cinq CV les plus proches de votre offre')
    st.caption('Résultats de la dernière recherche. Après modification de l’offre, relancez la recherche. Cosinus de −1 à 1 : proximité sémantique, sans probabilité d’embauche.')
    for card in cards:
        with st.container(border=True,key='recruiter_'+card['alias']):
            a,b=st.columns([4,1])
            a.subheader(f"{card['rank']:02d} · {card['alias']}")
            a.write('Catégorie du corpus : '+card['category'])
            b.metric('Cosinus',f"{card['score']:.4f}")
            st.progress(max(0.,min(1.,card['score'])),text='Similarité sémantique · échelle −1 à 1')
            if card['score']<0:st.caption('Similarité négative : barre ramenée à zéro ; valeur signée ci-dessus.')
            st.write('Termes professionnels repérés : '+(', '.join(card['terms']) if card['terms'] else 'aucun terme de la liste d’aperçu identifié.'))
    st.caption('Aperçus limités à une liste contrôlée de termes professionnels présents dans les textes. Ce repérage ne valide pas une compétence. Les noms, coordonnées, identifiants originaux et textes intégraux des CV ne sont jamais affichés.')

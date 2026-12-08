import html
import streamlit as st
from app import nlp


def heading(title, subtitle):
    st.markdown('<div class="eyebrow">SmartHire-AI / Votre espace carrière</div>', unsafe_allow_html=True)
    st.title(title)
    st.write(subtitle)


def empty():
    st.markdown('<div class="empty">◈<br><b>Votre profil, votre point de départ.</b><br>Analysez un CV pour découvrir sa catégorie et les offres les plus proches.</div>', unsafe_allow_html=True)


def category(value):
    st.markdown('<div class="category"><p>CATÉGORIE PROFESSIONNELLE · SVM</p><h2>'+html.escape(str(value))+'</h2></div>',unsafe_allow_html=True)


def job_card(job, rank=None, clean=None, tfidf=None):
    with st.container(border=True, key='job_'+str(job['job_id'])):
        a,b=st.columns([4,1])
        a.subheader((f'{rank:02d} · ' if rank else '')+str(job['title']))
        if 'similarite' in job:
            score=float(job['similarite'])
            b.metric('Cosinus',f'{score:.4f}')
            # La barre représente seulement la partie positive ; le score signé reste affiché.
            st.progress(max(0.,min(1.,score)), text='Similarité sémantique · échelle −1 à 1')
            if score < 0:
                st.caption('Similarité négative : barre ramenée à zéro, valeur signée ci-dessus.')
        st.caption('Référence '+str(job['job_id']))
        description=str(job['description'])
        st.write(description[:420]+('…' if len(description)>420 else ''))
        with st.expander('Description complète et correspondances' if clean else 'Description complète'):
            st.write(description)
            if clean and tfidf is not None:
                terms=nlp.common_terms(clean,str(job['texte_final']),tfidf)
                st.write('Termes TF-IDF partagés : '+(', '.join(terms) if terms else 'aucun terme commun identifié.'))
                st.caption('Indices lexicaux : ils ne constituent pas une explication causale du score MiniLM.')

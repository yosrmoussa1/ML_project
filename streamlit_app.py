
import os
import requests
import streamlit as st

# Adresse de l'API FastAPI
API_URL = os.getenv(
    "API_URL",
    "http://host.docker.internal:8000"
)

st.set_page_config(
    page_title="Adult Income Predictor",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Adult Income Predictor")
st.write(
    "Bienvenue ! Cette application utilise un modèle "
    "Machine Learning pour prédire le niveau de revenu annuel."
)

st.info(
    "Complétez les informations ci-dessous pour obtenir "
    "une prédiction du revenu."
)

with st.form("prediction_form"):

    st.subheader("Informations personnelles")

    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input(
            "Âge",
            min_value=0,
            max_value=120,
            value=39
        )

        sex = st.selectbox(
            "Sexe",
            ["Male", "Female"]
        )

        race = st.selectbox(
            "Race",
            [
                "White",
                "Asian-Pac-Islander",
                "Amer-Indian-Eskimo",
                "Other",
                "Black"
            ]
        )

    with col2:
        education_num = st.number_input(
            "Niveau d'études (1 à 16)",
            min_value=1,
            max_value=16,
            value=13
        )

        marital_status = st.selectbox(
            "Situation matrimoniale",
            [
                "Married-civ-spouse",
                "Divorced",
                "Never-married",
                "Separated",
                "Widowed",
                "Married-spouse-absent",
                "Married-AF-spouse"
            ]
        )

        relationship = st.selectbox(
            "Situation familiale",
            [
                "Wife",
                "Own-child",
                "Husband",
                "Not-in-family",
                "Other-relative",
                "Unmarried"
            ]
        )

    with col3:
        workclass = st.selectbox(
            "Type d'emploi",
            [
                "Private",
                "Self-emp-not-inc",
                "Self-emp-inc",
                "Federal-gov",
                "Local-gov",
                "State-gov",
                "Without-pay",
                "Never-worked"
            ]
        )

        occupation = st.selectbox(
            "Profession",
            [
                "Tech-support",
                "Craft-repair",
                "Other-service",
                "Sales",
                "Exec-managerial",
                "Prof-specialty",
                "Handlers-cleaners",
                "Machine-op-inspct",
                "Adm-clerical",
                "Farming-fishing",
                "Transport-moving",
                "Priv-house-serv",
                "Protective-serv",
                "Armed-Forces"
            ]
        )

        native_country = st.text_input(
            "Pays d'origine",
            value="United-States"
        )

    st.divider()

    st.subheader("Informations financières et professionnelles")

    col4, col5, col6 = st.columns(3)

    with col4:
        capital_gain = st.number_input(
            "Gain en capital",
            min_value=0.0,
            value=2174.0
        )

    with col5:
        capital_loss = st.number_input(
            "Perte en capital",
            min_value=0.0,
            value=0.0
        )

    with col6:
        hours_per_week = st.number_input(
            "Heures travaillées par semaine",
            min_value=1,
            max_value=99,
            value=40
        )

    submitted = st.form_submit_button(
        "🔍 Effectuer la prédiction",
        use_container_width=True
    )

if submitted:

    if not native_country.strip():
        st.error("Veuillez saisir le pays d'origine.")
    else:

        data = {
            "age": int(age),
            "workclass": workclass,
            "education_num": int(education_num),
            "marital_status": marital_status,
            "occupation": occupation,
            "relationship": relationship,
            "race": race,
            "sex": sex,
            "capital_gain": capital_gain,
            "capital_loss": capital_loss,
            "hours_per_week": int(hours_per_week),
            "native_country": native_country.strip()
        }

        try:
            with st.spinner("Prédiction en cours..."):

                response = requests.post(
                    f"{API_URL}/predict",
                    json=data,
                    timeout=30
                )

            if response.status_code == 200:

                result = response.json()

                st.divider()
                st.subheader("Résultat de la prédiction")

                if result["prediction"] == 1:
                    st.success("Revenu prédit : supérieur à 50K $")
                else:
                    st.info("Revenu prédit : inférieur ou égal à 50K $")

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Classe prédite",
                        result["label"]
                    )

                with col2:
                    st.metric(
                        "Probabilité de la classe >50K",
                        f"{result['probability'] * 100:.2f}%"
                    )

                st.progress(
                    max(0.0, min(1.0, result["probability"]))
                )

            else:
                st.error(
                    f"Erreur API ({response.status_code}) : "
                    f"{response.text}"
                )

        except requests.exceptions.ConnectionError:
            st.error(
                "Impossible de contacter l'API FastAPI. "
                "Vérifiez que son conteneur est démarré."
            )

        except requests.exceptions.Timeout:
            st.error("Le serveur met trop de temps à répondre.")

        except requests.exceptions.RequestException as exc:
            st.error(f"Erreur de communication : {exc}")

st.divider()
st.caption("Adult Income Prediction | Interface Streamlit | API FastAPI")

from pathlib import Path
from datetime import datetime
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from train_model import train_and_save

st.set_page_config(page_title="SmartFactory AI 4.0", page_icon="🏭", layout="wide")
st.title("🏭 SmartFactory AI 4.0")
st.caption("Sistema de apoio à manutenção preditiva | Random Forest + Scikit-learn")
MODEL_FILE = Path("modelo_random_forest.joblib")

@st.cache_resource(show_spinner="Treinando a IA Random Forest com o conjunto AI4I 2020...")
def load_model():
    if MODEL_FILE.exists():
        bundle = joblib.load(MODEL_FILE)
        return bundle["model"], bundle["features"], bundle.get("metrics", {})
    model, metrics = train_and_save()
    return model, [
        "Air temperature [K]", "Process temperature [K]",
        "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
    ], metrics

try:
    model, features, metrics = load_model()
except Exception as exc:
    st.error("Não foi possível preparar o modelo. Atualize a página ou tente novamente mais tarde.")
    st.exception(exc)
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Desempenho no teste")
    if metrics:
        st.metric("Acurácia", f'{metrics["accuracy"]*100:.2f}%')
        st.metric("Precisão", f'{metrics["precision"]*100:.2f}%')
        st.metric("Recall", f'{metrics["recall"]*100:.2f}%')
        st.metric("F1-score", f'{metrics["f1"]*100:.2f}%')
        st.caption(f'Treino: {metrics.get("train_rows","—")} | Teste: {metrics.get("test_rows","—")}')
    st.caption("Métricas calculadas em uma divisão de teste separada.")

st.subheader("Analisar uma máquina")
st.write("Informe os cinco parâmetros operacionais.")
c1, c2 = st.columns(2)
with c1:
    air = st.number_input("Temperatura do ar (K)", 250.0, 350.0, 300.0, 0.1)
    process = st.number_input("Temperatura do processo (K)", 250.0, 400.0, 310.0, 0.1)
    rpm = st.number_input("Velocidade de rotação (RPM)", 0, 5000, 1500, 10)
with c2:
    torque = st.number_input("Torque (Nm)", 0.0, 150.0, 40.0, 0.1)
    wear = st.number_input("Desgaste da ferramenta (min)", 0, 500, 100, 1)

if st.button("🔎 Analisar máquina", type="primary", use_container_width=True):
    sample = pd.DataFrame([[air, process, rpm, torque, wear]], columns=features)
    prediction = int(model.predict(sample)[0])
    probs = model.predict_proba(sample)[0]
    classes = list(model.classes_)
    p_fail = float(probs[classes.index(1)]) if 1 in classes else 0.0
    result = {
        "Horário": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
        "Temperatura do ar (K)": air, "Temperatura do processo (K)": process,
        "RPM": rpm, "Torque (Nm)": torque, "Desgaste (min)": wear,
        "Probabilidade estimada de falha (%)": round(p_fail*100, 2),
        "Classificação": "Possível falha" if prediction == 1 else "Sem falha identificada"
    }
    st.session_state.history.insert(0, result)
    st.divider()
    st.subheader("Resultado da previsão")
    st.metric("Probabilidade estimada de falha", f"{p_fail*100:.2f}%")
    st.progress(min(max(p_fail, 0.0), 1.0))
    if prediction == 1:
        st.error("O modelo identificou um padrão associado a possível falha.")
    else:
        st.success("O modelo não identificou padrão de falha para os dados informados.")
    st.caption("Estimativa estatística, não garantia de falha ou de funcionamento seguro.")

if st.session_state.history:
    st.divider()
    st.subheader("Histórico das análises nesta sessão")
    hist = pd.DataFrame(st.session_state.history)
    st.dataframe(hist, use_container_width=True, hide_index=True)
    st.download_button("Baixar histórico em CSV", hist.to_csv(index=False).encode("utf-8-sig"),
                       "historico_analises.csv", "text/csv")
    if len(hist) > 1:
        st.subheader("Probabilidade estimada por análise")
        chart = hist.iloc[::-1][["Probabilidade estimada de falha (%)"]].reset_index(drop=True)
        st.line_chart(chart)

st.divider()
st.subheader("Sobre a inteligência artificial")
st.write("O Random Forest combina 300 árvores de decisão. A probabilidade exibida é derivada das proporções de votos das árvores.")
st.info("O AI4I 2020 é um conjunto de dados sintético, não contém sensor de vibração e não representa medições reais desta fábrica. Não use este protótipo para comandar máquinas reais sem validação industrial e avaliação técnica.")
st.caption("Fonte: AI4I 2020 Predictive Maintenance Dataset — UCI Machine Learning Repository. DOI: 10.24432/C5HS5C.")

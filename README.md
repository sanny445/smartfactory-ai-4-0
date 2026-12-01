# SmartFactory AI 4.0
Aplicação de demonstração de manutenção preditiva usando Random Forest e Scikit-learn.

## Publicação
Aplicação preparada para Streamlit Community Cloud. O primeiro acesso baixa o conjunto AI4I 2020 e treina o modelo automaticamente; esse processo pode levar alguns minutos.

- Arquivo principal: `app.py`
- Modelo: RandomForestClassifier com 300 árvores
- Entradas: temperatura do ar, temperatura do processo, RPM, torque e desgaste da ferramenta
- Saídas: classificação e probabilidade estimada de falha
- Métricas: acurácia, precisão, recall e F1-score, calculadas em teste separado (20%)

## Dados e limitações
Usa AI4I 2020 Predictive Maintenance Dataset (UCI, DOI 10.24432/C5HS5C), um conjunto sintético com 10.000 registros. Não contém variável de vibração. Os resultados são demonstrativos e não devem ser usados para controlar máquinas reais. Não se deve afirmar uma acurácia específica antes de conferir as métricas geradas no aplicativo.

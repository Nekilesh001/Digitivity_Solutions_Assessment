import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import warnings

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import xgboost as xgb
import shap

warnings.filterwarnings('ignore')

st.set_page_config(page_title="Churn Prediction App", layout="wide")


# loading the dataset - just a simple csv read, nothing fancy
@st.cache_data
def load_data():
    data = pd.read_csv('telco_churn_dataset.csv')
    return data


# preprocessing function - i followed the same steps from the notebook
def preprocess(df):
    df2 = df.copy()

    # drop customerID since its not useful for prediction
    if 'customerID' in df2.columns:
        df2.drop('customerID', axis=1, inplace=True)

    # TotalCharges has some spaces in it, need to convert to number first
    df2['TotalCharges'] = pd.to_numeric(df2['TotalCharges'], errors='coerce')
    df2['TotalCharges'].fillna(df2['TotalCharges'].median(), inplace=True)

    # strip whitespace from all text columns
    for col in df2.select_dtypes(include='object').columns:
        df2[col] = df2[col].str.strip()

    # binary encoding for yes/no columns
    yes_no_map = {
        'Yes': 1, 'No': 0,
        'Male': 1, 'Female': 0,
        'No phone service': 0,
        'No internet service': 0
    }

    cols_to_encode = [
        'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
        'MultipleLines', 'OnlineSecurity', 'OnlineBackup',
        'DeviceProtection', 'TechSupport', 'StreamingTV',
        'StreamingMovies', 'gender'
    ]

    for c in cols_to_encode:
        if c in df2.columns:
            df2[c] = df2[c].map(yes_no_map).fillna(df2[c])

    # one hot encode the multi-category columns
    df2 = pd.get_dummies(df2, columns=['InternetService', 'Contract', 'PaymentMethod'])

    # encode the target
    if 'Churn' in df2.columns:
        df2['Churn'] = df2['Churn'].map({'Yes': 1, 'No': 0})

    # feature engineering - created these extra columns based on domain intuition
    df2['ChargesPerMonth'] = df2['TotalCharges'] / (df2['tenure'] + 1)
    df2['IsNewCustomer'] = (df2['tenure'] <= 6).astype(int)
    df2['IsLongTermCustomer'] = (df2['tenure'] >= 48).astype(int)

    service_cols = [
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
        'TechSupport', 'StreamingTV', 'StreamingMovies'
    ]
    df2['ServicesCount'] = 0
    for s in service_cols:
        if s in df2.columns:
            df2['ServicesCount'] += df2[s]

    return df2


# train all three models and cache so it doesnt retrain every time
@st.cache_resource
def train_all_models(X_tr, y_tr):
    # logistic regression as baseline
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_tr, y_tr)

    # random forest
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    rf.fit(X_tr, y_tr)

    # xgboost - needed scale_pos_weight to handle imbalanced classes
    pos_weight = (y_tr == 0).sum() / (y_tr == 1).sum()
    xgb_clf = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=pos_weight,
        use_label_encoder=False,
        eval_metric='logloss',
        random_state=42,
        verbosity=0
    )
    xgb_clf.fit(X_tr, y_tr)

    return lr, rf, xgb_clf


# rule engine - based on business logic, not ML
# came up with these rules by looking at which factors are commonly associated with churn
def rule_engine(customer_info):
    score = 0
    triggered = []

    if customer_info.get('tenure', 99) <= 3:
        score += 30
        triggered.append("Customer has been with us for 3 months or less")

    if customer_info.get('Contract', '') == 'Month-to-month':
        score += 25
        triggered.append("Month-to-month contract (no long-term commitment)")

    if customer_info.get('MonthlyCharges', 0) > 80:
        score += 20
        triggered.append("Monthly bill is above $80")

    if customer_info.get('OnlineSecurity', 'No') == 'No':
        score += 10
        triggered.append("No online security service subscribed")

    if customer_info.get('PaymentMethod', '') == 'Electronic check':
        score += 15
        triggered.append("Pays via electronic check (historically higher churn)")

    if customer_info.get('SeniorCitizen', 0) == 1 and customer_info.get('TechSupport', 'No') == 'No':
        score += 20
        triggered.append("Senior citizen with no tech support")

    # classify based on total score
    if score >= 50:
        level = "HIGH RISK"
        advice = "Call the customer within 24 hours and offer a discount or plan upgrade."
        badge_color = "red"
    elif score >= 25:
        level = "MEDIUM RISK"
        advice = "Send a personalized retention email or offer a loyalty bonus."
        badge_color = "orange"
    else:
        level = "LOW RISK"
        advice = "No immediate action needed. Keep monitoring regularly."
        badge_color = "green"

    return {
        'level': level,
        'score': score,
        'triggered': triggered,
        'advice': advice,
        'color': badge_color
    }


# ---- main app starts here ----

def main():
    raw_df = load_data()

    # preprocess for modeling
    processed_df = preprocess(raw_df)

    # keep a version without churn column for the clean df
    clean_df = raw_df.copy()
    if 'customerID' in clean_df.columns:
        clean_df.drop('customerID', axis=1, inplace=True)
    for col in clean_df.select_dtypes(include='object').columns:
        clean_df[col] = clean_df[col].str.strip()

    X = processed_df.drop('Churn', axis=1)
    y = processed_df['Churn']

    # make sure everything is numeric before scaling
    X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    lr_m, rf_m, xgb_m = train_all_models(X_train, y_train)

    # sidebar navigation
    st.sidebar.title("Pages")
    page = st.sidebar.radio(
        "Go to:",
        ["Home", "Data Analysis", "Model Results", "SHAP Analysis", "Predict Churn", "Rule Engine"]
    )

    # ===================== HOME PAGE =====================
    if page == "Home":
        st.title("Telco Customer Churn Prediction")
        st.write("This project looks at predicting which customers are likely to leave a telecom company.")
        st.write("The dataset is from IBM/Kaggle and has around 7000 customer records.")
        st.write("")

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", raw_df.shape[0])
        col2.metric("No. of Features", raw_df.shape[1] - 1)
        churn_pct = round((raw_df['Churn'] == 'Yes').mean() * 100, 1)
        col3.metric("Churn Rate", f"{churn_pct}%")

        st.write("")
        st.subheader("Preview of the dataset")
        st.dataframe(raw_df.head(10), use_container_width=True)

    # ===================== DATA ANALYSIS =====================
    elif page == "Data Analysis":
        st.title("Exploratory Data Analysis")

        c1, c2 = st.columns(2)

        with c1:
            st.subheader("Churn Distribution")
            counts = raw_df['Churn'].value_counts()
            fig1 = px.pie(
                values=counts.values,
                names=counts.index,
                hole=0.35,
                color_discrete_sequence=['#2ecc71', '#e74c3c'],
                template='plotly_dark'
            )
            fig1.update_traces(textinfo='percent+label')
            st.plotly_chart(fig1, use_container_width=True)

        with c2:
            st.subheader("Churn by Contract Type")
            grp = raw_df.groupby(['Contract', 'Churn']).size().reset_index(name='Count')
            fig2 = px.bar(
                grp, x='Contract', y='Count', color='Churn',
                barmode='group',
                color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'},
                template='plotly_dark'
            )
            st.plotly_chart(fig2, use_container_width=True)

        c3, c4 = st.columns(2)

        with c3:
            st.subheader("Correlation Heatmap")
            num_df = processed_df.select_dtypes(include=[np.number])
            # grab top 15 most correlated with Churn
            top_corr_cols = num_df.corr()['Churn'].abs().sort_values(ascending=False).head(15).index.tolist()
            corr_mat = num_df[top_corr_cols].corr()
            fig3 = px.imshow(
                corr_mat,
                text_auto='.2f',
                color_continuous_scale='RdBu_r',
                template='plotly_dark'
            )
            fig3.update_layout(height=500)
            st.plotly_chart(fig3, use_container_width=True)

        with c4:
            st.subheader("Distribution by Churn Status")
            chosen = st.selectbox("Pick a feature", ["tenure", "MonthlyCharges", "TotalCharges"])
            fig4 = px.histogram(
                raw_df, x=chosen, color='Churn',
                barmode='overlay',
                marginal='box',
                color_discrete_map={'No': '#2ecc71', 'Yes': '#e74c3c'},
                template='plotly_dark'
            )
            st.plotly_chart(fig4, use_container_width=True)

    # ===================== MODEL RESULTS =====================
    elif page == "Model Results":
        st.title("Model Training and Comparison")

        model_list = [
            ("Logistic Regression", lr_m),
            ("Random Forest", rf_m),
            ("XGBoost", xgb_m)
        ]

        rows = []
        roc_traces = []
        cm_list = []

        for mname, mdl in model_list:
            preds = mdl.predict(X_test)
            probs = mdl.predict_proba(X_test)[:, 1]

            rows.append({
                "Model": mname,
                "Accuracy": round(accuracy_score(y_test, preds), 4),
                "F1": round(f1_score(y_test, preds), 4),
                "Precision": round(precision_score(y_test, preds), 4),
                "Recall": round(recall_score(y_test, preds), 4),
                "ROC-AUC": round(roc_auc_score(y_test, probs), 4)
            })

            fp, tp, _ = roc_curve(y_test, probs)
            roc_traces.append((mname, fp, tp))

            cm_list.append((mname, confusion_matrix(y_test, preds)))

        res_df = pd.DataFrame(rows)

        st.subheader("Performance Summary")
        st.dataframe(res_df, use_container_width=True)

        st.subheader("Metric Comparison")
        melted = res_df.melt(id_vars='Model', var_name='Metric', value_name='Value')
        fig_bar = px.bar(
            melted, x='Metric', y='Value', color='Model',
            barmode='group', template='plotly_dark',
            text_auto='.3f'
        )
        fig_bar.update_traces(textposition='outside')
        st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("ROC Curves")
        roc_fig = go.Figure()
        colors = ['#3498db', '#2ecc71', '#f39c12']
        for i, (nm, fp, tp) in enumerate(roc_traces):
            auc_val = res_df[res_df['Model'] == nm]['ROC-AUC'].values[0]
            roc_fig.add_trace(go.Scatter(
                x=fp, y=tp, mode='lines',
                name=f"{nm} (AUC={auc_val})",
                line=dict(color=colors[i], width=2)
            ))
        roc_fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1], mode='lines',
            name='Random Baseline',
            line=dict(dash='dash', color='gray')
        ))
        roc_fig.update_layout(
            template='plotly_dark',
            xaxis_title='FPR', yaxis_title='TPR'
        )
        st.plotly_chart(roc_fig, use_container_width=True)

        st.subheader("Confusion Matrices")
        cm_cols = st.columns(3)
        for idx, (nm, cm_arr) in enumerate(cm_list):
            with cm_cols[idx]:
                cm_fig = px.imshow(
                    cm_arr, text_auto=True,
                    labels=dict(x='Predicted', y='Actual'),
                    x=['Stay', 'Churn'], y=['Stay', 'Churn'],
                    color_continuous_scale='Blues',
                    title=nm, template='plotly_dark'
                )
                st.plotly_chart(cm_fig, use_container_width=True)

        best = res_df.loc[res_df['ROC-AUC'].idxmax(), 'Model']
        st.success(f"Best model by ROC-AUC: {best}")
        st.write("XGBoost wins here mainly because it handles class imbalance well and catches patterns that simpler models miss.")

    # ===================== SHAP ANALYSIS =====================
    elif page == "SHAP Analysis":
        st.title("SHAP - Understanding Why the Model Predicts Churn")
        st.write("SHAP values tell us which features pushed a prediction toward churn or away from it.")
        st.write("")

        # compute shap values using the xgboost model
        explainer = shap.TreeExplainer(xgb_m)
        shap_vals = explainer.shap_values(X_test)

        st.subheader("Which features matter the most?")
        fig_s1, _ = plt.subplots(figsize=(10, 5))
        shap.summary_plot(shap_vals, X_test, plot_type='bar', show=False, max_display=15)
        plt.tight_layout()
        st.pyplot(fig_s1)

        st.subheader("How each feature affects predictions")
        fig_s2, _ = plt.subplots(figsize=(10, 6))
        shap.summary_plot(shap_vals, X_test, show=False, max_display=12)
        plt.tight_layout()
        st.pyplot(fig_s2)

        st.write("")
        st.write("How to read the beeswarm plot:")
        st.write("- Each dot = one customer from the test set")
        st.write("- Red dots = that feature has a high value for that customer")
        st.write("- Blue dots = low feature value")
        st.write("- Dot is on the right side = feature is pushing model to predict churn")
        st.write("- Dot is on the left side = feature is pushing model toward no churn")

    # ===================== CHURN PREDICTOR =====================
    elif page == "Predict Churn":
        st.title("Churn Risk Predictor")
        st.write("Fill in the details below and hit predict to see the churn risk for a customer.")

        with st.form("pred_form"):
            left, right = st.columns(2)

            with left:
                tenure_val = st.slider("Tenure (months)", 0, 72, 12)
                charges_val = st.slider("Monthly Charges ($)", 20, 120, 65)
                contract_val = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
                internet_val = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

            with right:
                payment_val = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check",
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ])
                is_senior = st.checkbox("Senior Citizen?")
                security_val = st.selectbox("Online Security", ["No", "Yes"])
                support_val = st.selectbox("Tech Support", ["No", "Yes"])

            submitted = st.form_submit_button("Predict")

        if submitted:
            # run rule engine first
            customer_data = {
                'tenure': tenure_val,
                'Contract': contract_val,
                'MonthlyCharges': charges_val,
                'OnlineSecurity': security_val,
                'PaymentMethod': payment_val,
                'SeniorCitizen': 1 if is_senior else 0,
                'TechSupport': support_val
            }
            rule_result = rule_engine(customer_data)

            # build input row for ml model
            inp = {
                'gender': 1,
                'SeniorCitizen': 1 if is_senior else 0,
                'Partner': 0,
                'Dependents': 0,
                'tenure': tenure_val,
                'PhoneService': 1,
                'MultipleLines': 0,
                'OnlineSecurity': 1 if security_val == 'Yes' else 0,
                'OnlineBackup': 0,
                'DeviceProtection': 0,
                'TechSupport': 1 if support_val == 'Yes' else 0,
                'StreamingTV': 0,
                'StreamingMovies': 0,
                'PaperlessBilling': 1,
                'MonthlyCharges': charges_val,
                'TotalCharges': tenure_val * charges_val,
                'ChargesPerMonth': (tenure_val * charges_val) / (tenure_val + 1),
                'IsNewCustomer': 1 if tenure_val <= 6 else 0,
                'IsLongTermCustomer': 1 if tenure_val >= 48 else 0,
                'ServicesCount': (1 if security_val == 'Yes' else 0) + (1 if support_val == 'Yes' else 0)
            }

            # one-hot encode the categorical fields manually
            for ctype in ['Month-to-month', 'One year', 'Two year']:
                inp[f'Contract_{ctype}'] = 1 if contract_val == ctype else 0

            for itype in ['DSL', 'Fiber optic', 'No']:
                inp[f'InternetService_{itype}'] = 1 if internet_val == itype else 0

            for ptype in ['Bank transfer (automatic)', 'Credit card (automatic)', 'Electronic check', 'Mailed check']:
                inp[f'PaymentMethod_{ptype}'] = 1 if payment_val == ptype else 0

            inp_df = pd.DataFrame([inp])

            # add any missing columns that were in training set
            for col in X.columns:
                if col not in inp_df.columns:
                    inp_df[col] = 0

            inp_df = inp_df[X.columns]
            inp_scaled = scaler.transform(inp_df)

            churn_prob = xgb_m.predict_proba(inp_scaled)[0][1]

            st.divider()

            r1, r2 = st.columns(2)
            with r1:
                st.metric("Churn Probability", f"{churn_prob * 100:.1f}%")
            with r2:
                st.metric("Rule-Based Risk", rule_result['level'])

            if rule_result['triggered']:
                st.subheader("Risk Factors Identified")
                for item in rule_result['triggered']:
                    st.write(f"- {item}")
            else:
                st.write("No risk flags triggered by the rule engine.")

            st.info(f"Recommendation: {rule_result['advice']}")

    # ===================== RULE ENGINE PAGE =====================
    elif page == "Rule Engine":
        st.title("Rule-Based Risk Engine")

        st.write("This engine uses simple if-else logic to flag at-risk customers.")
        st.write("I defined these rules based on patterns observed in the data during EDA.")
        st.write("")

        st.subheader("Rule Definitions")
        rules_info = {
            "Rule": [
                "Rule 1 - Short Tenure",
                "Rule 2 - Monthly Contract",
                "Rule 3 - High Charges",
                "Rule 4 - No Security",
                "Rule 5 - Electronic Check",
                "Rule 6 - Senior + No Support"
            ],
            "Condition": [
                "Tenure <= 3 months",
                "Contract is Month-to-month",
                "MonthlyCharges > $80",
                "OnlineSecurity = No",
                "PaymentMethod = Electronic check",
                "SeniorCitizen = 1 AND TechSupport = No"
            ],
            "Risk Points": [30, 25, 20, 10, 15, 20]
        }
        st.table(pd.DataFrame(rules_info))

        st.write("Scoring thresholds: >= 50 = HIGH, 25-49 = MEDIUM, < 25 = LOW")
        st.write("")

        # now run rule engine on whole dataset to see how it performs
        st.subheader("Rule Engine vs ML Models")
        st.write("Running rule engine on all records to compare accuracy...")

        preds_rule = []
        for _, row in clean_df.iterrows():
            result = rule_engine(row.to_dict())
            # treat HIGH and MEDIUM as predicted churn
            preds_rule.append(1 if result['level'] != 'LOW RISK' else 0)

        # need to align y since preprocessing dropped customerID
        y_all = processed_df['Churn'].values
        rule_accuracy = accuracy_score(y_all, preds_rule)

        # get ml model accuracies too
        lr_acc = accuracy_score(y_test, lr_m.predict(X_test))
        rf_acc = accuracy_score(y_test, rf_m.predict(X_test))
        xgb_acc = accuracy_score(y_test, xgb_m.predict(X_test))

        compare_df = pd.DataFrame({
            "System": ["Rule Engine", "Logistic Regression", "Random Forest", "XGBoost"],
            "Accuracy": [
                f"{rule_accuracy * 100:.2f}%",
                f"{lr_acc * 100:.2f}%",
                f"{rf_acc * 100:.2f}%",
                f"{xgb_acc * 100:.2f}%"
            ]
        })
        st.table(compare_df)

        st.write("The rule engine isnt as accurate as XGBoost but its much easier for a business team to understand and act on.")


if __name__ == "__main__":
    main()

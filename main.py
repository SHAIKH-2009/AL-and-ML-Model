import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(page_title="ML Task App", layout="wide")
st.title("AL and ML MODEL")

# Sidebar Controls
st.sidebar.header("Controls")
learning_type = st.sidebar.radio("Select Learning Type", ("Supervised", "Unsupervised"))

uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if not uploaded_file:
    st.warning("Please upload the 'Cardiovascular_Disease_Dataset.csv' file.")
    st.stop()

# Load Data
df = pd.read_csv(uploaded_file)
st.subheader("Dataset Preview")
st.write("Shape:", df.shape)
st.dataframe(df.head(10))

# EDA
st.subheader("Exploratory Data Analysis")
st.write("Missing values in each column:")
st.write(df.isnull().sum())

num_cols = df.select_dtypes(include=np.number).columns.tolist()
cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

st.write("Numeric Column Distribution:")
st.write(df.describe())

st.write("Target Distribution:")
target_col = st.sidebar.selectbox("Select Target Column", options=df.columns.tolist(), index=df.columns.tolist().index("target"))
st.bar_chart(df[target_col].value_counts())

# Preprocessing
X = df.drop(columns=[target_col])
y = df[target_col]

# Handle missing values
imputer = SimpleImputer(strategy='median')
X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Modeling
if learning_type == "Supervised":
    model_name = st.sidebar.selectbox("Choose Model", ("Decision Tree", "Random Forest", "SVM"))
    test_size = st.sidebar.slider("Test Size (%)", 10, 50, 25) / 100

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=test_size, random_state=42)

    if model_name == "Decision Tree":
        max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
        model = DecisionTreeClassifier(max_depth=max_depth)
    elif model_name == "Random Forest":
        n_estimators = st.sidebar.slider("n_estimators", 10, 200, 100)
        model = RandomForestClassifier(n_estimators=n_estimators)
    elif model_name == "SVM":
        c_value = st.sidebar.slider("C", 0.1, 10.0, 1.0)
        kernel = st.sidebar.selectbox("Kernel", ("linear", "rbf", "poly"))
        model = SVC(C=c_value, kernel=kernel)

    if st.sidebar.button("Train Model"):
        with st.spinner("Training..."):
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        st.write(f"Accuracy: **{acc:.4f}**")
        st.text("Classification Report")
        st.text(classification_report(y_test, y_pred))

        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap="Blues")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)

else:  # Unsupervised
    model_name = st.sidebar.selectbox("Choose Clustering Model", ("KMeans", "DBSCAN"))

    if model_name == "KMeans":
        n_clusters = st.sidebar.slider("Number of Clusters", 2, 10, 3)
        model = KMeans(n_clusters=n_clusters)
    elif model_name == "DBSCAN":
        eps = st.sidebar.slider("Epsilon", 0.1, 1.0, 0.5)
        min_samples = st.sidebar.slider("Min Samples", 1, 10, 5)
        model = DBSCAN(eps=eps, min_samples=min_samples)

    if st.sidebar.button("Run Clustering"):
        with st.spinner("Clustering..."):
            labels = model.fit_predict(X_scaled)
            st.write(f"Clusters found: {len(set(labels)) - (1 if -1 in labels else 0)}")

        pca = PCA(n_components=2)
        X_pca = pca.fit_transform(X_scaled)
        fig, ax = plt.subplots()
        sns.scatterplot(x=X_pca[:, 0], y=X_pca[:, 1], hue=labels, palette="tab10", ax=ax)
        ax.set_title("Cluster Plot")
        st.pyplot(fig)

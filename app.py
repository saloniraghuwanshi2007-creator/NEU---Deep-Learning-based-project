import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras

st.set_page_config(page_title="NEU Steel Defect Detection", page_icon="🔩")
sns.set_style("whitegrid")

IMG_SIZE = (200, 200)


@st.cache_data
def load_data():
    with np.load("neu_preprocessed.npz", allow_pickle=True) as d:

        data = {
            "X_train": d["X_train"].copy(),
            "y_train": d["y_train"].copy(),
            "X_val": d["X_val"].copy(),
            "y_val": d["y_val"].copy(),
            "X_test": d["X_test"].copy(),
            "y_test": d["y_test"].copy()
        }

        classes = d["classes"].copy()

    return data, classes


@st.cache_resource
def load_model():
    return keras.models.load_model("neu_defect_cnn.keras")


data, classes = load_data()

page = st.sidebar.radio("Go to", ["1. Home", "2. EDA", "3. Model & Prediction"])

# ---------------------------------------------------------------- Page 1
if page == "1. Home":
    st.title("🔩 NEU Steel Surface Defect Detection")

    st.header("About the data")
    st.write(
        "The NEU-DET dataset has grayscale images of hot-rolled steel strips. "
        "Each image is 200 x 200 pixels and shows one of six surface defects."
    )
    n_tr, n_va, n_te = len(data["y_train"]), len(data["y_val"]), len(data["y_test"])
    st.write(f"Train: **{n_tr}** | Validation: **{n_va}** | Test: **{n_te}** "
             f"| Total: **{n_tr + n_va + n_te}** images")

    st.header("Problem statement")
    st.write(
        "Given a steel surface image, predict which defect it has. "
        "This is a **6-class image classification** problem solved with a CNN."
    )

    st.header("Defect classes")
    st.table(pd.DataFrame({"Class": classes}, index=range(len(classes))))

# ---------------------------------------------------------------- Page 2
elif page == "2. EDA":
    st.title("📊 Exploratory Data Analysis")

    split = st.radio("Split", ["train", "val", "test"], horizontal=True)
    X, y = data[f"X_{split}"], data[f"y_{split}"]
    labels = pd.Series(y).map(dict(enumerate(classes)))

    st.write("Image array shape:", X.shape)
    st.write("Pixel range:", int(X.min()), "-", int(X.max()))

    st.subheader("Images per class")
    all_counts = pd.DataFrame({
        s: pd.Series(data[f"y_{s}"]).map(dict(enumerate(classes))).value_counts()
        for s in ["train", "val", "test"]
    })
    st.dataframe(all_counts)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(x=labels, order=classes, ax=ax)
    plt.xticks(rotation=20)
    st.pyplot(fig)

    st.subheader("Sample images")
    fig = plt.figure(figsize=(14, 6))
    for i, c in enumerate(classes):
        idx = np.where(y == i)[0][:2]
        for j, k in enumerate(idx):
            plt.subplot(2, 6, j * 6 + i + 1)
            plt.imshow(X[k, :, :, 0], cmap="gray")
            if j == 0:
                plt.title(c, fontsize=9)
            plt.axis("off")
    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Mean pixel intensity per class")
    mean_pixel = X.reshape(len(X), -1).mean(axis=1)
    pix_df = pd.DataFrame({"label": labels, "mean_pixel": mean_pixel})
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=pix_df, x="label", y="mean_pixel", order=classes, ax=ax)
    plt.xticks(rotation=20)
    st.pyplot(fig)
    st.dataframe(pix_df.groupby("label")["mean_pixel"].agg(["mean", "std"]).round(1))

# ---------------------------------------------------------------- Page 3
else:
    st.title("🤖 CNN Model & Prediction")

    st.header("Model used")
    st.write(
        "A simple CNN: 3 x (Conv2D + MaxPooling) -> Flatten -> Dense(128) -> "
        "Dropout(0.5) -> Dense(6, softmax). Trained with Adam, "
        "sparse categorical cross-entropy and early stopping."
    )
    model = load_model()
    with st.expander("Model summary"):
        lines = []
        model.summary(print_fn=lines.append)
        st.text("\n".join(lines))

    if st.button("Evaluate on test set"):
        X_test = data["X_test"].astype("float32") / 255.0
        loss, acc = model.evaluate(X_test, data["y_test"], verbose=0)
        st.success(f"Test accuracy: {acc * 100:.2f}%  |  Test loss: {loss:.3f}")

    st.header("Predict a defect")
    file = st.file_uploader("Upload a steel surface image", type=["jpg", "jpeg", "png", "bmp"])

    if file is not None:
        img = keras.utils.load_img(file, color_mode="grayscale", target_size=IMG_SIZE)
        arr = keras.utils.img_to_array(img) / 255.0
        st.image(np.uint8(arr[:, :, 0] * 255), caption="Uploaded image (200x200 grayscale)", width=250)

        probs = model.predict(arr[np.newaxis], verbose=0)[0]
        st.success(f"Predicted defect: **{classes[int(np.argmax(probs))]}** "
                   f"({probs.max() * 100:.1f}% confidence)")

        fig, ax = plt.subplots(figsize=(7, 3))
        sns.barplot(x=probs * 100, y=classes, ax=ax)
        ax.set_xlabel("Probability (%)")
        st.pyplot(fig)

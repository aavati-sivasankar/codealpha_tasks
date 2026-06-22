import streamlit as st

from PIL import Image

from streamlit_drawable_canvas import st_canvas

from predict import predict_character

st.set_page_config(
    page_title="Handwritten Character Recognition",
    page_icon="✍️",
    layout="centered"
)

st.title("✍️ Handwritten Character Recognition")

st.markdown(
    """
Draw a digit or character and click **Predict**.
Supported classes:

0-9, A-Z, a,b,d,e,f,g,h,n,q,r,t
"""
)

# Canvas
canvas_result = st_canvas(
    fill_color="black",
    stroke_width=15,
    stroke_color="white",
    background_color="black",
    width=300,
    height=300,
    drawing_mode="freedraw",
    key="canvas"
)

# Predict Button
if st.button("Predict"):

    if canvas_result.image_data is not None:

        image = Image.fromarray(
            canvas_result.image_data.astype("uint8")
        )

        st.image(
            image,
            caption="Canvas Image",
            width=200
        )
        prediction, confidence, top3 = (
            predict_character(image)
        )

        st.success(
            f"Prediction: {prediction}"
        )

        st.info(
            f"Confidence: {confidence:.2f}%"
        )

        st.subheader("Top 3 Predictions")

        for char, conf in top3:

            st.write(
                f"{char} : {conf:.2f}%"
            )

            st.progress(
                min(int(conf), 100)
            )
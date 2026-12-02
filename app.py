
import os
import joblib
import pandas as pd
import gradio as gr

# Load trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "TLIF_Stiffness_Model.joblib")

package = joblib.load(MODEL_PATH)

model = package["model"]
feature_names = package["feature_names"]
topologies = package["topologies"]
input_ranges = package["input_ranges"]
metrics = package["nested_cv_metrics"]


def predict_stiffness(topology, L, thickness, relative_density):

    try:
        if topology not in topologies:
            raise ValueError("Invalid lattice topology.")

        if L is None or thickness is None or relative_density is None:
            raise ValueError("Please enter all four design parameters.")

        L = float(L)
        thickness = float(thickness)
        relative_density = float(relative_density)

        if L <= 0 or thickness <= 0:
            raise ValueError("Size and thickness must be positive.")

        if not input_ranges["L"][0] <= L <= input_ranges["L"][1]:
            raise ValueError("Unit-cell size outside training range.")

        if not input_ranges["Thickness"][0] <= thickness <= input_ranges["Thickness"][1]:
            raise ValueError("Thickness outside training range.")

        if not input_ranges["Relative Density"][0] <= relative_density <= input_ranges["Relative Density"][1]:
            raise ValueError("Relative density outside training range.")

        thickness_L = thickness / L

        input_data = {
            "Thickness": thickness,
            "Relative Density": relative_density,
            "L": L,
            "Thickness_L": thickness_L,
            "Thickness_L_squared": thickness_L ** 2,
            "Unit Cell_Diamond": int(topology == "Diamond"),
            "Unit Cell_Gyroid": int(topology == "Gyroid"),
            "Unit Cell_WP": int(topology == "WP")
        }

        input_df = pd.DataFrame([input_data], columns=feature_names)

        prediction = float(model.predict(input_df)[0])

        return f"Predicted Axial Stiffness: {prediction:.2f} kN/mm"

    except Exception as error:
        return f"Prediction error: {error}"


with gr.Blocks(title="TLIF Cage Stiffness Predictor") as demo:

    gr.Markdown(
        """
        # AI-Based TLIF Cage Stiffness Predictor

        Predict the axial stiffness of porous lumbar interbody cages
        using a trained machine-learning model.

        Enter the four design parameters below.
        """
    )

    with gr.Row():
        topology_input = gr.Dropdown(
            choices=topologies,
            value="Gyroid",
            label="Lattice Topology"
        )

        L_input = gr.Number(
            value=3.0,
            label="Equivalent Unit-Cell Size L (mm)"
        )

    with gr.Row():
        thickness_input = gr.Number(
            value=0.4,
            label="Strut Thickness (mm)"
        )

        density_input = gr.Number(
            value=0.57613,
            label="Relative Density (fraction)"
        )

    predict_button = gr.Button(
        "Predict Axial Stiffness",
        variant="primary"
    )

    output = gr.Textbox(
        label="Prediction Result",
        lines=2
    )

    predict_button.click(
        fn=predict_stiffness,
        inputs=[
            topology_input,
            L_input,
            thickness_input,
            density_input
        ],
        outputs=output
    )

    gr.Markdown(
        f"""
        ### Model validation

        - R²: {metrics["R2"]:.3f}
        - RMSE: {metrics["RMSE"]:.3f} kN/mm
        - MAE: {metrics["MAE"]:.3f} kN/mm

        **Disclaimer:** Research estimates only. Independent FEA
        and experimental validation are required.
        """
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )

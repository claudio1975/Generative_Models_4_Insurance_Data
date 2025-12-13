import streamlit as st

st.title("Introduction")

st.write("Google Nano Banana")
st.image("./premium_risk_calculation.jpg", width=500)


st.markdown("""
Obtaining realistic and publicly accessible datasets is a major barrier to advancing actuarial research and developing open-source tools for insurance analytics. This study is oriented to a synthetic non-life insurance premium dataset generated using various Generative Models.

A Conditional Gaussian Mixture Model (CGMM) has been employed as a benchmark. The methodology involved splitting the dataset into two subsets based on the "claim occurence" column. For each subset, a multivariate Gaussian Mixture Model is fitted allowing to model complex, multi-modal distributions. This benchmark was then compared with advanced Deep Learning architectures, including a Conditional Variational Autoencoder (CVAE), a Conditional Variational Autoencoder with a Transformer-based Decoder (CTVAE), and a Conditional Diffusion Model (CDF). Additionally, the GPT-5 Large Language Model was used to generate synthetic datasets through prompt instructions.

The experiments were conducted on two insurance datasets retrieved from the CASdatasets R package. In the first experiment, a portion of each complete dataset was fed into the generative models, which were asked to generate an equal length of records. In the second experiment, a smaller portion of each dataset was used, with the models asked to produce a larger number of rows, equal of the first experiment. In the final trial, the gender variable was omitted to enhance privacy.

Validation of the generated data included several steps: data visualization with comparison through univariate analysis, PCA and UMAP representations, evaluation the consistency of the produced data with the original, and the statistical Kolmogorov-Smirnov test. Predictive modeling of frequency and severity using Generalized Linear Models (GLMs) based on Tweedie distribution were employed as metrics for assessing the quality of the generated data. Furthermore, the importance of features was analyzed.

This analysis evaluates each model’s ability to accurately capture underlying distributions, preserve complex dependencies, and maintain intrinsic relationships. The findings offer valuable insights for improving synthetic data generation in the insurance field, potentially enhancing risk modeling, pricing strategies in the face of data scarcity, and ensuring regulatory compliance.
""")

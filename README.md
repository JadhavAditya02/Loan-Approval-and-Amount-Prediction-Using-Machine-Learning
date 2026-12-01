# Intelligent Loan Approval and Amount Prediction
An end-to-end ML app simulating loan evaluation using a two-stage model: approve/reject first, then predict optimal loan amount for approved users. Covers notebooks to modular code, YAML configs, and Streamlit Cloud deployment.



conda create -n loan_approval python=3.11 -y

conda activate loan_approval

conda install -c conda-forge --file requirements.txt -y

conda install -c conda-forge streamlit=1.46.1 scikit-learn=1.5.0 numpy=1.26.4 pandas=2.2.2 matplotlib=3.9.1 seaborn=0.13.2 pyyaml=6.0.2 joblib=1.4.2 -y

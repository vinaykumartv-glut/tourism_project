# 🌿 Visit With Us – MLOps Tourism Project

## 📌 Project Overview
**Visit With Us**, a leading travel company, is revolutionizing the tourism industry by leveraging **data-driven strategies** to optimize operations and customer engagement.  
With the launch of the **Wellness Tourism Package**, the company faces challenges in efficiently identifying potential customers. Traditional manual approaches are inconsistent, time-consuming, and prone to errors — leading to missed opportunities and suboptimal campaign performance.

This project implements a **scalable MLOps pipeline** to automate customer targeting, enhance predictive modeling, and streamline deployment for continuous improvement.

---

## 🎯 Objectives
- **[Automated customer targeting](ca://s?q=Explain_automated_customer_targeting)** → Predict potential buyers of the Wellness Tourism Package.  
- **[Data preprocessing pipeline](ca://s?q=Explain_data_preprocessing_pipeline)** → Standardize numerical features and encode categorical variables.  
- **[Model development](ca://s?q=Explain_XGBoost_training)** → Train and tune an XGBoost classifier with hyperparameter optimization.  
- **[Experiment tracking](ca://s?q=Explain_mlflow_experiment_tracking)** → Use MLflow for logging parameters, metrics, and artifacts.  
- **[Deployment](ca://s?q=Explain_Streamlit_deployment)** → Host a Streamlit app on Hugging Face Spaces for interactive predictions.  
- **[CI/CD integration](ca://s?q=Explain_CI_CD_pipeline)** → Ensure seamless updates and adaptability to evolving customer behaviors.  

---

## 🛠️ Tech Stack
- **[Python](ca://s?q=Explain_Python_for_ML)** (data manipulation, modeling, automation)  
- **[Scikit-learn](ca://s?q=Explain_scikit_learn)** (preprocessing, pipelines, evaluation)  
- **[XGBoost](ca://s?q=Explain_XGBoost)** (classification model)  
- **[MLflow](ca://s?q=Explain_mlflow)** (experiment tracking & model logging)  
- **[Hugging Face Hub](ca://s?q=Explain_huggingface_hub)** (model hosting & deployment)  
- **[Streamlit](ca://s?q=Explain_Streamlit)** (interactive web app for predictions)  
- **[Docker](ca://s?q=Explain_Docker)** (containerization for deployment)  
- **[GitHub Actions](ca://s?q=Explain_GitHub_Actions)** (CI/CD automation)  

---

## 🚀 Workflow
1. **Data ingestion** → Load customer datasets from Hugging Face Hub.  
2. **Preprocessing** → Apply scaling and one-hot encoding.  
3. **Model training** → Perform hyperparameter tuning with GridSearchCV.  
4. **Experiment logging** → Track results in MLflow.  
5. **Model deployment** → Save best model, upload to Hugging Face, and serve via Streamlit.  
6. **Continuous integration** → Push updates to GitHub with automated workflows.  

---

## 📊 Business Impact
- **Efficient targeting** of potential customers.  
- **Reduced manual effort** and error-prone processes.  
- **Scalable system** adaptable to evolving customer behaviors.  
- **Improved campaign performance** and customer satisfaction.  

---

## 📂 Repository Structure
tourism-project/
│── model_building/       # Training scripts & MLflow integration
│── deployment/           # Dockerfile & Streamlit app
│── hosting/              # Hugging Face hosting script
│── data/                 # Customer datasets
│── README.md             # Project documentation

---

## 🌐 Deployment
The predictive model is hosted on **Hugging Face Spaces** with a Streamlit interface, enabling staff to input customer details and instantly receive purchase likelihood predictions.

---

## 👥 Contributors
- **Vinaya Kumara T V** – Project Lead & Developer  
- Visit With Us Data Science Team 
---

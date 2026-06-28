# Crime-Prediction-Using-Machine-Learning
Machine Learning-based Crime Prediction and Analysis System using crime data from 29 Indian cities. Built with Flask, SQLite, Random Forest, SHAP, and Folium for real-time crime prediction, explainable AI, user authentication, and interactive hotspot mapping to support crime analysis and public safety planning.
If you want to add this as a **GitHub project description/README**, it’s better to make it cleaner, concise, and formatted professionally (GitHub readers usually prefer structured documentation rather than a thesis-style paragraph).

# Project Overview
This project focuses on crime prediction and analysis using machine learning techniques applied to crime datasets collected from 29 Indian cities. The system is designed to analyze crime patterns, predict crime categories based on multiple input factors, and provide actionable insights that can assist in public safety planning and crime prevention strategies.
The project performs comprehensive **data preprocessing**, including handling missing values, feature encoding, feature scaling, and Exploratory Data Analysis (EDA) to understand crime trends and patterns within the dataset.

# Machine Learning Models Implemented
Three machine learning algorithms were developed and evaluated for prediction performance:
K-Nearest Neighbors (KNN)
Decision Tree Classifier
Random Forest Classifier
After comparing model performance using multiple evaluation metrics, the **Random Forest Classifier** achieved the highest accuracy and demonstrated better robustness, making it the final model selected for deployment.

# Web Application Development
A web-based application was developed using **Flask**, allowing users to interact with the prediction system through an intuitive interface.
The application provides:
* User Registration and Authentication
* Secure Login System
* Crime Attribute Input Form
* Real-time Crime Prediction
* Prediction History Tracking

# Database Integration
The system uses SQLite to manage:
* User account information
* Authentication data
* Prediction history records
* Application data storage

# Explainable AI Integration
To improve model transparency and interpretability, SHAP was integrated into the system.
SHAP helps visualize:
* Feature importance rankings
* Contribution of each input variable
* How different features influence prediction outcomes
This enables better understanding of the decision-making process of the machine learning model.

# Crime Visualization and Hotspot Mapping
Geographical crime analysis was implemented using Folium to generate interactive hotspot maps.
The visualization helps:
* Identify crime-dense regions
* Understand geographical crime distribution
* Support location-based crime analysis
* Assist authorities in resource allocation

# Technologies Used
* Python
* Pandas
* NumPy
* Scikit-learn
* Flask
* SQLite
* SHAP
* Folium
* HTML/CSS
* JavaScript

# Project Objective
The primary objective of this system is to create a comprehensive crime analysis platform that combines:
* Machine Learning-based Crime Prediction
* Explainable AI for Model Transparency
* Interactive Geographic Crime Visualization
* Web-based User Interaction System
The project aims to support:
* Law Enforcement Agencies
* Government Policymakers
* Crime Researchers
* Public Safety Organizations in strategic planning, proactive crime prevention, and efficient resource allocation.

# Conclusion
The results demonstrate that machine learning models can significantly improve crime prediction accuracy while providing meaningful insights for crime pattern analysis. By integrating prediction models, explainability techniques, database management, and visualization tools, this system delivers a practical solution for enhancing public safety and data-driven decision making.



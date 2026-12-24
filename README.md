
# 🎬 MovieIQ — Predictive Analytics on Film Success

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

## 📌 Project Overview

MovieIQ is an end-to-end data analytics and machine learning project designed to explore the factors influencing a film's financial success through statistical analysis, data visualization, and predictive modeling.

## 📊 Project Highlights

| Metric | Result |
|---|---:|
| Movies analyzed | 2,000 |
| Successful movies | 80.7% |
| Budget-revenue correlation | 0.760 |
| Random Forest test accuracy | 80.75% |
| Balanced accuracy | 50.5% |

## 🎯 Objectives

- Clean and preprocess movie data.
- Identify patterns through exploratory data analysis.
- Analyze relationships between movie attributes and financial success.
- Conduct statistical hypothesis testing.
- Develop and evaluate a Random Forest classification model.
- Build an interactive Streamlit dashboard.

## 🛠️ Technology Stack

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- SciPy
- Scikit-learn
- Streamlit
- Jupyter Notebook

## 📈 Key Findings

- Budget and revenue demonstrated a strong positive correlation.
- Movie popularity showed a statistically significant difference between successful and unsuccessful films, although the effect was small.
- No statistically significant association was found between primary genre and success.
- Model accuracy closely matched the majority-class baseline, highlighting the importance of balanced accuracy and class imbalance.

Success is defined as recorded revenue exceeding budget, rather than net profit. Model predictions are for educational purposes.

## 🚀 Run Locally

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit dashboard:

```bash
streamlit run MovieIQ.py
```

## 📂 Project Structure

```text
MovieIQ/
├── .streamlit/
├── assets/
├── MovieIQ.py
├── movieiq_analysis.py
├── MovieIQ_EDA.ipynb
├── MovieIQ_Report.pdf
├── movies.csv
├── requirements.txt
└── README.md
```

## 👨‍💻 Author

**Deep Kaviwala**

Computer Science & Engineering Undergraduate | Aspiring Data Analyst

Passionate about transforming data into meaningful insights and solving real-world problems through technology.

⭐ If you find this project interesting, feel free to star the repository!

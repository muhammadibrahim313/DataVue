<div align="center">

# DataVue

**Upload a dataset, get the EDA done, and learn data science while you do it.**

A Streamlit app built by Team Genalus at a lablab.ai hackathon.

<a href="https://youtu.be/4eHreET_XYA"><img src="https://img.shields.io/badge/Demo-YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Demo video"></a>
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
<img src="https://img.shields.io/badge/Groq-Llama_3.3_70B-F55036?style=for-the-badge" alt="Groq">
<a href="LICENSE"><img src="https://img.shields.io/github/license/muhammadibrahim313/DataVue?style=for-the-badge" alt="License"></a>

<img src="docs/cover.jpg" alt="Loose marbles sort themselves into a bar chart" width="100%">

</div>

## What it does

Most beginners get stuck at the same place: they have a CSV and don't know what to look at first. DataVue walks through it with them.

| Page | What you get |
|---|---|
| **Quick DataVue** | Upload a file or pick an example dataset and generate a full ydata-profiling or Sweetviz report in one click. |
| **EDA with AI** | Step-by-step EDA on your own data or on Iris, Titanic and Wine, with the model explaining what each chart and number means. |
| **Study DataVue** | A guided course from reading data to regression and classification models (linear models, trees, random forest, SVM, KNN, XGBoost) with code you can follow. |
| **DataVue Assistant** | A chat assistant for data science and EDA questions, running Llama 3.3 70B on Groq. |

## Demo

[![Watch the demo](https://img.youtube.com/vi/4eHreET_XYA/maxresdefault.jpg)](https://youtu.be/4eHreET_XYA)

## Run it locally

You need Python 3 and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/muhammadibrahim313/DataVue.git
cd DataVue
pip install -r requirements.txt

# add your Groq key
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# then edit .streamlit/secrets.toml and set GROQ_API_KEY

streamlit run "👨‍🔧_DataVue_Intro.py"
```

`.streamlit/secrets.toml` is in `.gitignore`, so your key stays on your machine.

## Stack

Streamlit, Groq (Llama 3.3 70B), pandas, NumPy, scikit-learn, Plotly, Seaborn, Matplotlib, ydata-profiling and Sweetviz.

## Team Genalus

<table>
  <tr>
    <td align="center"><a href="https://github.com/mj-awad17"><img src="https://github.com/mj-awad17.png" width="90" alt="M Jawad"/><br/><sub><b>M Jawad</b></sub></a></td>
    <td align="center"><a href="https://github.com/muhammadibrahim313"><img src="https://github.com/muhammadibrahim313.png" width="90" alt="M Ibrahim Qasmi"/><br/><sub><b>M Ibrahim Qasmi</b></sub></a></td>
    <td align="center"><a href="https://github.com/AlishaAshraf"><img src="https://github.com/AlishaAshraf.png" width="90" alt="Alisha Ashraf"/><br/><sub><b>Alisha Ashraf</b></sub></a></td>
    <td align="center"><a href="https://github.com/fatima5655"><img src="https://github.com/fatima5655.png" width="90" alt="Phool Fatima"/><br/><sub><b>Phool Fatima</b></sub></a></td>
    <td align="center"><a href="https://github.com/Ahmad-Fakhar"><img src="https://github.com/Ahmad-Fakhar.png" width="90" alt="Ahmad Fakhar"/><br/><sub><b>Ahmad Fakhar</b></sub></a></td>
  </tr>
</table>

## Contact

Questions or ideas? Open an issue, or reach me on [LinkedIn](https://www.linkedin.com/in/ibrahimqasmi313/) or [Kaggle](https://www.kaggle.com/ibrahimqasimi).

## License

MIT, see [LICENSE](LICENSE).

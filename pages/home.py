import streamlit as st
from utils.dataloader import active_countries_map

st.title("COVID Spread, Mitigation and Policy Impact")

st.header("What is this Project?")
st.text('''This project is aimed at exploring and understanding the impact, mitigation and learnings of the greatest acute health emergency of the recent human history, the COVID-19 global pademic. Through this project, we have tried to do so using interactive maps, plots, graphs alongside key insights.
The hope is not just to present a clear picture of what transpired, but also to compare how different policies affected the spread and subsequent mitigation of the disease so we are prepared for another global health emergency, should that threat arise.''')

st.header("What is COVID-19?")
st.text('''COVID-19, short for Coronavirus Disease 2019, is an infectious disease caused by the SARS-CoV-2 virus.
It was first identified in December 2019 in Wuhan, China, and quickly spread worldwide, leading to a global pandemic.
The disease primarily spread through respiratory droplets and can cause symptoms ranging from mild (fever, cough, fatigue) to severe (difficulty breathing, pneumonia).
COVID-19 has had a profound impact on public health, economies, and daily life across the globe.''')

st.header("What data do we use?")
st.text('''The project is based on the OWID COVID-19 dataset that tracked COVID-19 related data from multiple credible sources from Jan 4th, 2020 to Jan 1st, 2024 across countries including direct and indirect caseload metrics (total cases, reported mortality, hospitalization excess mortality compared to pre-COVID trends, etc), reported vaccination parameters (total vaccinations, people vaccinated, people fully vaccinated, etc) and policy & mitigation metrics (stringency index, tests per case, etc) as well as other wellness & economic parameters (hospital beds per thousand, population density, median age, gdp per capita, extreme poverty, etc)''')
st.text('''The following plot represents the vast global coverage of this project subject to availability of sufficient data.''')
with st.container(border=True):
      active_countries_map()
st.header("Highlights")
st.text("")
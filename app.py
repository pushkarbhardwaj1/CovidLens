import streamlit as st

pages = [
      st.Page("pages/home.py", title="Home", icon = ":material/home:", default=True),
      st.Page("pages/spread_and_mortality.py", title = "Spread and Mortality", icon=":material/coronavirus:"),
      st.Page("pages/medical_care.py", title="Medical Care", icon=":material/local_hospital:"),
      st.Page("pages/vaccination.py", title="Vaccinations", icon=":material/vaccines:"),
      st.Page("pages/wellness_and_prosperity.py", title="Wellness and Prosperity", icon=":material/health_and_safety:"),
      st.Page("pages/final_insights.py", title="Final Insights", icon=":material/insights:")
         ]

navigation = st.navigation(pages)

navigation.run()
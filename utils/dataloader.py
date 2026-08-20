import json
from typing import Literal
import pandas as pd
import streamlit as st
from pathlib import Path
from datetime import date
import plotly.express as px

PROJECT_PATH = Path(__file__).parent.parent.resolve()
MAIN_DIR = PROJECT_PATH / 'processed_data' / 'main'
META_DIR = PROJECT_PATH / 'processed_data' / 'metadata'
PATHDIR = {'main': 
                  {
                  'h': MAIN_DIR / 'covid_h.csv',
                  'cont_s&m': MAIN_DIR / 'covid_s&m_continent.csv',
                  'cont_mc': MAIN_DIR / 'covid_mc_continent.csv',
                  'cont_vax': MAIN_DIR / 'covid_vax_continent.csv',
                  'cont_wp': MAIN_DIR / 'covid_wp_continent.csv',
                  'cont_i': MAIN_DIR / 'covid_i_continent.csv',
                  'coun_s&m': MAIN_DIR / 'covid_s&m_country.csv',
                  'coun_mc': MAIN_DIR / 'covid_mc_country.csv',
                  'coun_vax': MAIN_DIR / 'covid_vax_country.csv',
                  'coun_wp': MAIN_DIR / 'covid_wp_country.csv',
                  'coun_i': MAIN_DIR / 'covid_i_country.csv',
                  'eco_s&m': MAIN_DIR / 'covid_s&m_economic.csv',
                  'eco_mc': MAIN_DIR / 'covid_mc_economic.csv',
                  'eco_vax': MAIN_DIR / 'covid_vax_economic.csv',
                  'eco_wp': MAIN_DIR / 'covid_wp_economic.csv',
                  'eco_i': MAIN_DIR / 'covid_i_economic.csv',
                  'misc_s&m': MAIN_DIR / 'covid_s&m_misc.csv',
                  'misc_mc': MAIN_DIR / 'covid_mc_misc.csv',
                  'misc_vax': MAIN_DIR / 'covid_vax_misc.csv',
                  'misc_wp': MAIN_DIR / 'covid_wp_misc.csv',
                  'misc_i': MAIN_DIR / 'covid_i_misc.csv',
                  },
            'meta': 
                  {
                  'meta': META_DIR / 'covid_meta.csv',
                  'map': META_DIR / 'covid_selection_maps.json'
                  }
}
MIN_DATE, MAX_DATE = date(2020, 1, 4), date(2024, 1, 1)

normalization_map = {
            "total_cases": ("total_cases_per_million", 1_000_000),
            "new_cases": ("new_cases_per_million", 1_000_000),
            "hosp_patients": ("hosp_patients_per_million", 1_000_000),
            "weekly_hosp_admissions": ("weekly_hosp_admissions_per_million", 1_000_000),
            "icu_patients": ("icu_patients_per_million", 1_000_000),
            "weekly_icu_admissions": ("weekly_icu_admissions_per_million", 1_000_000),
            "total_deaths": ("total_deaths_per_million", 1_000_000),
            "new_deaths": ("new_deaths_per_million", 1_000_000),
            "total_tests": ("total_tests_per_thousand", 1_000),
            "new_tests": ("new_tests_per_thousand", 1_000),
            "total_vaccinations": ("total_vaccinations_per_hundred", 100),
            "people_vaccinated": ("people_vaccinated_per_hundred", 100),
            "people_fully_vaccinated": ("people_fully_vaccinated_per_hundred", 100),
            "total_boosters": ("total_boosters_per_hundred", 100)
}

@st.cache_data
def ents_list(page, type) ->pd.DataFrame | None:
      if not page == 'h':
            if type =='Countries':
                  return pd.read_csv(PATHDIR['main'][f'coun_{page}'])[['country']].drop_duplicates()
            if type == 'Continents':
                  return pd.read_csv(PATHDIR['main'][f'cont_{page}'])[['country']].drop_duplicates()
            if type == 'Economic Groups':
                  return pd.read_csv(PATHDIR['main'][f'eco_{page}'])[['country']].drop_duplicates()
            if type == 'Miscellaneous':
                  return pd.read_csv(PATHDIR['main'][f'misc_{page}'])[['country']].drop_duplicates()
      else:
            return pd.read_csv(PATHDIR['main']['h'])

@st.cache_data
def dataloader(page, entity: str) -> pd.DataFrame | dict:
      paths = {
            'Countries': PATHDIR['main'][f'coun_{page}'],
            'Continents': PATHDIR['main'][f'cont_{page}'],
            'Economic Groups': PATHDIR['main'][f'eco_{page}'],
            'Miscellaneous': PATHDIR['main'][f'misc_{page}']
      }

      if entity in paths:
            frame = pd.read_csv(paths[entity])
            frame['date'] = pd.to_datetime(frame['date'], format='%Y-%m-%d')
            return frame

      if entity == 'metadata':
            return pd.read_csv(PATHDIR['meta']['meta'])

      if entity == 'map':
            with open(PATHDIR['meta']['map']) as f:
                  return json.load(f)

def component(name, **kwargs):
      if name == 'Entities Selector':
            category = kwargs['category']
            return st.multiselect(label=f"Select {category}:", options=ents_list('s&m', category))

      if name == 'First-N':
            n1, n2 = st.columns(2)
            return n1.slider('Select N:', min_value=1, max_value=25), n2.radio('Direction:', ['Top', 'Bottom'], horizontal=True)

      if name == 'Aggregator':
            with st.container(border=True):
                  return st.radio('Aggregation', ['Total', 'New'], horizontal=True)

      if name == 'Population Normalizer':
            with st.container(border=True):
                  return st.radio('Normalize by Population', ['No', 'Yes'], horizontal=True)

      if name == 'Filter Mode':
            return st.radio('Selection:', ['Manual', 'First-N'], horizontal=True)

      if name == 'Category Opter':
            with st.container(border=True):
                  return st.radio('Category', ['Countries', 'Continents', 'Economic Groups', 'Miscellaneous'], horizontal=True)

      if name == 'Filter Opter':
            return st.checkbox("Use filters")

      if name == 'Calender Filter':
            t1, t2 = st.columns(2)
            with t1:
                  min_date = pd.Timestamp(st.date_input('Choose Start:', value=MIN_DATE, min_value=MIN_DATE, max_value=MAX_DATE - pd.Timedelta(days=1)))
            with t2:
                  max_date = pd.Timestamp(st.date_input('Choose End:', value=MAX_DATE, min_value=min_date + pd.Timedelta(days=1), max_value=MAX_DATE))
            return min_date, max_date

def filter_countries(df: pd.DataFrame, col, N: int, fil_dir: Literal["Top", "Bottom"]) -> pd.DataFrame:

      ascending = fil_dir == "Bottom"

      if col.startswith('total_'):
            metric = df.groupby("country", sort=False)[col].last()
      elif col.startswith('new_'):
            metric = df.groupby("country")[col].mean()
      elif col == 'excess_mortality':
            metric = df.groupby("country")[col].mean()
      else:
            metric = df.groupby("country", sort=False)[col].last()

      countries = (metric.nlargest(N).index if fil_dir == 'Top' else metric.nsmallest(N).index)

      return df[df["country"].isin(countries)]

@st.fragment
def spread_and_mortality_input():
      min_date, max_date, sel_ents, norm, N, fil_dir = MIN_DATE, MAX_DATE, None, None, None, None
      with st.container(border=True):
            category = component('Category Opter')

            f1, f2 = st.columns(2, vertical_alignment='center')
            with f1:
                  agg = component('Aggregator')
            with f2:
                  norm = component('Population Normalizer')

            filters = component("Filter Opter")
            if filters:
                  with st.container(border=True):
                        if category == 'Countries':
                              filter_mode = component('Filter Mode')
                              if filter_mode == 'Manual':
                                    sel_ents = component('Entities Selector', category=category)
                              else:
                                    N, fil_dir = component('First-N')

                        else:
                              sel_ents = component('Entities Selector', category=category)
                  min_date, max_date = component('Calender Filter')

      if st.button('Apply', key='sm_apply'):
            st.session_state['sm_args'] = _process_data('s&m', category, agg, min_date, max_date, sel_ents, norm, N, fil_dir)
            st.rerun()

def _process_data(page, category, agg, min_date, max_date, sel_ents, norm, N, fil_dir):
      df = dataloader(page, category)
      if page == 's&m':
            if min_date !=MIN_DATE or max_date !=MAX_DATE:
                  df = df[df['date'].between(min_date, max_date)].copy()
            if sel_ents:
                  df = df[df['country'].isin(sel_ents)].copy()
            if agg == 'New':
                  for key in ('cases', 'deaths'):
                        df[f"new_{key}"] = df.groupby('country')[f"total_{key}"].diff()
            for key in ('cases', 'deaths'):
                  raw_col = f"{agg.lower()}_{key}"
                  if norm == 'Yes':
                        pop_map = dataloader('s&m', 'metadata')[['country', 'population']].drop_duplicates().set_index('country')['population']
                        norm_col, norm_fac = normalization_map[raw_col]
                        df[norm_col] = df[raw_col] * norm_fac / df['country'].map(pop_map)
            x = 'date'
            color = 'country'
            return df, category, agg.lower(), norm, N,fil_dir, x, color

      if page == 'mc':
            pass

      if page == 'vax':
            pass

      if page == 'wp':
            pass

      if page == 'i':
            pass

def graph_caller(type, metric, data: pd.DataFrame, category, agg, norm, N, fil_dir, x='Date', color='country'):
      if type == 'line':
            if metric in ['cases', 'deaths']:
                  y = f"{agg}_{metric}"
                  if norm == 'Yes':
                        y = normalization_map[y][0]
                  
            elif metric in ['Excess Mortality', 'Cumulative Excess Mortality (Percentage)', 'Cumulative Mortality (Absolute)'] and category == 'Countries':
                  y = 'excess_mortality' if metric == 'Excess Mortality' else 'excess_mortality_cumulative' if metric == 'Cumulative Excess Mortality (Percentage)' else 'excess_mortality_cumulative_absolute'
            if N is not None:
                  data = filter_countries(data, y, N, fil_dir)
            if category != 'Countries' and metric in ['Excess Mortality', 'Cumulative Excess Mortality (Percentage)', 'Cumulative Mortality (Absolute)']:
                  return st.write(f"Excess Mortality Metrics are not available for {category.lower()}")
            else:
                  return _plot_linegraph(data, y, x, color)

def _plot_linegraph(df: pd.DataFrame, y, x, color):
      fig = px.line(df, x=x, y=y, color=color)
      st.plotly_chart(fig, width='stretch')
@st.fragment
def active_countries_map():
      countries = ents_list("h", "Countries")
      fig = px.choropleth(countries, locations='country', locationmode='country names', color=['Active Countries']* len(countries))
      fig.update_coloraxes(showscale = False)
      fig.update_geos(showcoastlines=True, showland=True, landcolor= "#F9F9D5",showocean=True, oceancolor="#DDF3FC", showlakes=True, lakecolor='#DDF3FC')
      return st.plotly_chart(fig, width='content')
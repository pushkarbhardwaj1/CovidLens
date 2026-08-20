import streamlit as st
from utils.dataloader import graph_caller, spread_and_mortality_input

def plot_or_placeholder(metric, args):
      if args is None:
            st.text("Please press Apply to generate the plots.")
      else:
            graph_caller('line', metric, *args)

@st.fragment
def excess_mortality_graph():
      # st.header('Excess Deaths')
      excess_metric = st.radio('Select Metric:', ['Excess Mortality', 'Cumulative Excess Mortality (Percentage)', 'Cumulative Mortality (Absolute)'], horizontal=True, key='sm_excess_metric')

      with st.container(border=True):
            args = st.session_state.get('sm_args')
            plot_or_placeholder(excess_metric, args)

st.title('Spread & Mortality')
spread_and_mortality_input()

args = st.session_state.get('sm_args')

st.header('Cases')
with st.container(border=True):
      plot_or_placeholder('cases', args)
st.text('')
st.header('Reported Deaths')
with st.container(border=True):
      plot_or_placeholder('deaths', args)
st.header('Excess Deaths')
# excess_metric = st.radio('Select Metric:', ['Excess Mortality', 'Cumulative Excess Mortality (Percentage)', 'Cumulative Mortality (Absolute)'], horizontal=True)
# with st.container(border=True):
#       if args:
#             graph_caller('line', excess_metric, *args)
#       else:
#             st.text("Please press submit to generate the plots")
excess_mortality_graph()
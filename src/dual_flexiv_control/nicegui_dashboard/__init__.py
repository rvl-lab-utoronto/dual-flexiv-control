"""NiceGUI front end for the experiment dashboard (``dfc-dashboard-ng``).

Coexists with the Streamlit front end in :mod:`dual_flexiv_control.dashboard`
while panels are compared and migrated: both drive the same session daemon and
reuse the same Streamlit-free modules (session manager, run registry, tasks,
skills, cameras, arms, logs, viewers). Nothing here imports Streamlit.
"""

# Slide deck

15 slides, 16:9: the answer up front, why now, data and pipeline, five findings (timing, size,
event by event, channel, states), forecasting, the 2027 outlook, implications, limits, links and a
method appendix.

* **PDF:** [El Niño and Malaysian Palm Oil.pdf](El%20Ni%C3%B1o%20and%20Malaysian%20Palm%20Oil.pdf)
* **Live dashboard:** [elnino-palm-oil.streamlit.app](https://elnino-palm-oil.streamlit.app)
* **Source:** `build_deck.py` writes every slide from the model outputs in `reports/` and
  `data/gold/results/`, so each number on a slide comes from code. `artifact/project/` holds the
  generated slide files.

Typefaces: Newsreader (headings) and Instrument Sans (text). Palette: paper `#FAF6EE`, ink `#1E2A24`,
palm green `#0E7A55`, El Niño red `#C2452D`, La Niña blue `#1C6FB5`.

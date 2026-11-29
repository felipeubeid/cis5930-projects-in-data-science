# Pipeline steps. Run from the project folder, e.g. `make all`.
#   make all                    steps 1-3: download what's new, then rebuild the table
#   make scrape                 steps 1-2 (downloads only)
#   make stats                  step 1 (old seasons skipped, current season refreshed)
#   make stats SEASON=25/26     step 1, re-downloading only that season
#   make players                step 2
#   make build                  step 3 (no downloads)

PYTHON ?= python

.PHONY: all scrape stats players build

all: scrape build

scrape: stats players

stats:
	$(PYTHON) -m src.scrape_stats $(if $(SEASON),--season $(SEASON))

players:
	$(PYTHON) -m src.scrape_player_details

build:
	$(PYTHON) -m src.build_dataset
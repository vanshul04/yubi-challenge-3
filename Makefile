PYTHON ?= python
IMAGE_NAME ?= adversarial-market-maker

.PHONY: install check test benchmark run docker-build docker-run clean

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

check:
	$(PYTHON) -c "import src.types; print('src.types imported successfully')"

test:
	$(PYTHON) -m pytest -v

benchmark:
	$(PYTHON) -m src.main

run:
	$(PYTHON) -m pytest -v && $(PYTHON) -m src.main

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm $(IMAGE_NAME)

clean:
	rm -rf build dist *.egg-info .pytest_cache .hypothesis
	find . -type d -name "__pycache__" -exec rm -rf {} +

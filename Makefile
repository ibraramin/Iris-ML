.PHONY: install train run test lint docker-build docker-run
install:
	pip install -r requirements.txt
train:
	python src/train.py
run:
	uvicorn src.app:app --reload
test:
	pytest
lint:
	flake8 src/ tests/
docker-build:
	docker build -t iris-app .
docker-run:
	docker run -p 8000:8000 iris-app
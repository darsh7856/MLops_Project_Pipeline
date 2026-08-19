.PHONY: install train serve test docker-build docker-up docker-down clean

install:
	pip install -r requirements.txt

train:
	python train_model.py

serve:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest tests/ -v

docker-build:
	docker compose build

docker-up:
	docker compose up --build

docker-down:
	docker compose down

clean:
	rm -rf .pytest_cache __pycache__ app/__pycache__ logs/*.log

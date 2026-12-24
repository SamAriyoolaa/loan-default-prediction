.PHONY: install data train quick test predict notebook
install:
	pip install -r requirements.txt
data:
	python -m src.data --download
train:
	python -m src.train
quick:
	python -m src.train --quick
test:
	pytest -q
predict:
	python -m src.predict --input data/sample/example_input.json
notebook:
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

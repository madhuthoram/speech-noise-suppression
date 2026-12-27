PY := .venv/bin/python
REPO := https://huggingface.co/datasets/JacobLinCool/VoiceBank-DEMAND-16k/resolve/4497db342d7312978c45690591fda86117831940/data
FILES := test-00000-of-00001 train-00000-of-00005 train-00001-of-00005 train-00002-of-00005 train-00003-of-00005 train-00004-of-00005

.PHONY: all setup data test tune train export eval figures clean
all: setup data test tune train export eval figures

setup:
	test -x $(PY) || uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements.txt

data: data/SHA256SUMS.ok
data/SHA256SUMS.ok: SHA256SUMS
	mkdir -p data
	for f in $(FILES); do test -f data/$$f.parquet || curl -fL --retry 3 -o data/$$f.parquet $(REPO)/$$f.parquet; done
	cd data && shasum -a 256 -c ../SHA256SUMS
	$(PY) -c "from src import data; data.prepare()"
	touch $@

test:
	$(PY) -m pytest -q

tune: data
	$(PY) -m src.tune_wiener

train: data
	caffeinate -i $(PY) -m src.train 30

export:
	$(PY) -m src.export

eval:
	$(PY) -m src.final_eval

figures:
	$(PY) -m src.plots

clean:
	rm -rf checkpoints data/prepared data/SHA256SUMS.ok

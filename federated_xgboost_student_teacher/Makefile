TABLES ?= $(TAXSYN_TABLES)
PYTHON ?= python

.PHONY: test require-tables labels-state5 labels-office25 direct-state5 cf-fsd-state5 office25-stress bootstrap tls-certs

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q tests

require-tables:
	@test -n "$(TABLES)" || (echo "Set TAXSYN_TABLES or pass TABLES=/path/to/taxsyn_release_v21/shard=000/tables" >&2; exit 2)

labels-state5: require-tables
	$(PYTHON) scripts/summarize_client_labels.py "$(TABLES)" --topology state5

labels-office25: require-tables
	$(PYTHON) scripts/summarize_client_labels.py "$(TABLES)" --topology office25_hash

cf-fsd-state5: require-tables
	$(PYTHON) scripts/run_student_teacher_training.py --config configs/b1_state5_standard.yaml --out runs/student_teacher_state5

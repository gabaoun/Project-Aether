build-IngestionFunction:
	mkdir -p "$(ARTIFACTS_DIR)/src/core" "$(ARTIFACTS_DIR)/src/infra/aws"
	cp src/__init__.py "$(ARTIFACTS_DIR)/src/"
	cp src/core/__init__.py src/core/pii.py "$(ARTIFACTS_DIR)/src/core/"
	cp src/infra/aws/lambda_handler.py "$(ARTIFACTS_DIR)/src/infra/aws/"

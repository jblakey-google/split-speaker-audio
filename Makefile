install:
	@echo "Creating venv..."
	command -v uv >/dev/null 2>&1 || /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
	command -v uv >/dev/null 2>&1 || brew install uv
	command -v ffmpeg >/dev/null 2>&1 || brew install ffmpeg
	uv venv --clear --python=python3.13
	uv pip install --upgrade pip --index-url https://pypi.org/simple
	uv pip install -r requirements.txt --index-url https://pypi.org/simple 
	
login:
	source .venv/bin/activate \
	&& source .env \
	&& echo $$PROJECT_ID \
	&& gcloud auth login --update-adc --project=$$PROJECT_ID \
	&& gcloud auth application-default set-quota-project $$PROJECT_ID \
	&& hf auth login
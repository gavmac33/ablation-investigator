# Hugging Face Space (Docker, free CPU tier). Runs the tool in PUBLIC mode: refusal is read-only,
# and steering is refused for prompts the model would normally refuse (enforced in investigator/app.py).
FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir transformers==5.24.0 accelerate==1.16.0 tokenizers==0.23.3 safetensors==0.8.0 huggingface-hub==2.4.0
USER user
ENV HOME=/home/user HF_HOME=/home/user/.cache/huggingface PUBLIC=1 HOST=0.0.0.0 PORT=7860 DEVICE=cpu OMP_NUM_THREADS=2
# Bake the model into the image so the Space starts without a 3 GB download.
RUN python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; n='Qwen/Qwen2.5-1.5B-Instruct'; AutoTokenizer.from_pretrained(n); AutoModelForCausalLM.from_pretrained(n)"
COPY --chown=user investigator ./investigator
COPY --chown=user scripts/common.py ./scripts/common.py
COPY --chown=user out/directions ./out/directions
EXPOSE 7860
CMD ["python", "investigator/app.py", "--no-open", "--public"]

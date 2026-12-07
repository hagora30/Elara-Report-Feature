# Elara Report Feature

Elara analyzes student–tutor conversations and produces structured learning assessments. It was developed as part of a graduation project for Egyptian Thanaweya Amma students, with Arabic educational conversations across science, mathematics, and Arabic language subjects.

The project explores domain adaptation of Qwen2.5-14B-Instruct with QLoRA, then serves the resulting model through a Modal and vLLM inference path. The backend-facing endpoint supplied for the Elara platform applies the strict report JSON schema. This repository also contains a Modal endpoint example; see [Deployment](#deployment) for the distinction and setup notes.

## What it does

- Analyzes a tutoring transcript for demonstrated understanding, misconceptions, and learning gaps.
- Produces a structured educational report intended for downstream backend use.
- Supports Arabic educational language and Egyptian curriculum context.
- Includes a QLoRA training script and a Modal/vLLM serving implementation.

## Architecture

```mermaid
flowchart LR
    subgraph Training[Training pipeline]
        Logs[Raw session logs] --> Standardize[Data standardization]
        Standardize --> FineTune[QLoRA fine-tuning]
        Base[Qwen2.5-14B-Instruct base model] --> FineTune
        FineTune --> Adapter[LoRA adapters]
    end

    subgraph Artifacts[Model artifacts]
        Adapter --> Merge[Merge to 16-bit]
        Merge --> Merged[Elara-14B merged model]
        Adapter --> PublishedAdapter[Adapter on Hugging Face Hub]
        Merged --> PublishedModel[Merged model on Hugging Face Hub]
    end

    subgraph Inference[Inference and report generation]
        PublishedModel --> Engine[vLLM inference engine]
        Engine --> Guided[Guided decoding with report schema]
        Guided --> Report[Structured JSON report]
    end

    Report --> Backend[Backend integration]
```

This is the project workflow: the fine-tuned adapter is merged into the model used for inference, and the backend-facing endpoint returns a report under the strict JSON schema. The repository's `deployment/app.py` is the Modal/vLLM serving example; the schema contract belongs to the endpoint supplied to the backend. Keep that contract synchronized with backend consumers when either side changes.

## Repository layout

```text
dataset/       Dataset pipeline notes; training data is not included
deployment/    Modal serving code and API examples
training/      QLoRA training script and a saved example output
```

## Model and training

The documented base model is [Qwen2.5-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct). The published artifacts are the [Elara LoRA adapter](https://huggingface.co/hagora-30/elara_report) and [merged model](https://huggingface.co/hagora-30/Elara-14B-Merged).

The project handoff records a dataset of 3,946 sessions across Physics, Chemistry, Biology, Statics, Dynamics, Algebra and Calculus, and Arabic Language. It records QLoRA with 4-bit NF4, rank 64, alpha 128, sequence length 4096, and training on an NVIDIA L40S. Treat these as project-reported run details: the dataset and original run logs are not included in this repository.

The current [`training/train.py`](training/train.py) is the runnable configuration reference in this checkout. It currently sets two epochs, which differs from the three-epoch handoff summary. The handoff and published artifacts cannot be reproduced exactly until the original run configuration and data split are recorded.

### Training data

Training data is intentionally not committed. The training script expects `train.jsonl` and `validation.jsonl` in its working directory, with each row containing a `messages` array of chat messages (`role` and `content`). Obtain the authorized dataset separately, preserve its annotations, and keep student-identifying information out of public examples.

Install training dependencies in the GPU environment you use. The pinned training stack is not currently represented by `requirements.txt`; [`training/install.sh`](training/install.sh) documents the training installation path. Review the package versions and CUDA compatibility before reproducing a historical run.

From the repository root, start a fresh training run with:

```bash
python training/train.py
```

Resume from an existing checkpoint by passing its directory explicitly:

```bash
python training/train.py --resume-from-checkpoint ./qwen14b-lora-out/checkpoint-100
```

The script now starts fresh by default and checks that a requested checkpoint directory exists before loading the model. Its current epoch count remains two; this is separate from the three-epoch run recorded in the handoff.

## Deployment

### Modal endpoint example in this repository

The code in [`deployment/app.py`](deployment/app.py) downloads the merged Hugging Face model and serves it using vLLM on an A100. It expects a Modal secret named `huggingface-secret` containing `HF_TOKEN`.

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -r requirements.txt
modal setup
modal secret create huggingface-secret HF_TOKEN=YOUR_HUGGING_FACE_TOKEN
modal deploy deployment/app.py
```

This command deploys the repository's Modal example. The backend-facing endpoint and its strict JSON schema are a separate integration contract; use the endpoint configured for the backend rather than assuming this example deployment is interchangeable. GPU deployment may incur cost.

### Request shape

The Modal example accepts a JSON body containing `messages`, an array of chat messages. A minimal request looks like:

```json
{
  "messages": [
    {"role": "system", "content": "Analyze the tutoring session as an educational assessment."},
    {"role": "user", "content": "USER: ...\nTUTOR: ..."}
  ],
  "max_tokens": 1024,
  "temperature": 0.3
}
```

For the backend-facing service, follow its agreed strict JSON schema and API contract. Do not rely on free-form example output as a substitute for schema validation.

## Evaluation and limitations

The handoff reports a training loss of `0.6868`; this is a training metric, not evidence by itself of educational accuracy. A strong evaluation should use held-out transcripts and report schema validity, evidence grounding, misconception identification, and recommendation quality. Include Arabic examples and document the evaluation method before making performance claims.

The repository does not include the training dataset, an approved held-out evaluation set, or benchmark results. An evaluation protocol and templates are available in [`evaluation/`](evaluation/README.md); they do not contain completed scores. Model hosting also requires Hugging Face access and GPU resources. These limits should be made clear when reproducing or extending the project.

## Security and data handling

- Never commit Hugging Face, Modal, or other service tokens.
- Keep student transcripts and datasets private unless they have been reviewed and anonymized for release.
- Avoid logging full transcripts or generated reports in production unless the data handling policy allows it.
- Do not commit model weights; common checkpoint formats and model directories are ignored by `.gitignore`.

## License

See [LICENSE](LICENSE).

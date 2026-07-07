# Attribute Verification

This module verifies whether key scene attributes in an augmented video match the expected values configured in `cosmos_evaluator.yaml` by generating multiple-choice questions with an LLM and answering them with a VLM.

## Architecture

The system is built with a modular design consisting of several core components:

### Modules

- **`processor.py`**: `AttributeVerificationProcessor` - Orchestrates question generation, VLM verification, and summary scoring.
- **`question_generator.py`**: `LLMQuestionGenerator` - Generates one or more multiple-choice verification questions from configured variables/options.
- **`vlm_verifier.py`**: `VLMVerifier` - Answers generated questions against the video and reports pass/fail per check.
- **`run.py`**: CLI entry point that wires argument parsing, configuration, and results.

### Entry Point

- **`run.py`**: Main entry point with command line interface and configuration management.

## Usage

### Prerequisites

- Create a new `.env` file in the `checks/attribute_verification` directory based on `.env.example`.
- Ensure your multistorage credentials can access the target `--augmented-video-path`.
- Ensure valid LLM/VLM endpoint and API key configuration is available via environment/config.

### Command Line Interface

```bash
usage: run.py [-h] [--clip-id CLIP_ID] --augmented-video-path AUGMENTED_VIDEO_PATH [--config CONFIG] [--config-dir CONFIG_DIR] [--verbose {DEBUG,INFO,WARNING,ERROR}] [--env-file ENV_FILE] [--output-dir OUTPUT_DIR]

Attribute Verification Tool

options:
  -h, --help            show this help message and exit
  --clip-id CLIP_ID     Clip ID for processing
  --augmented-video-path AUGMENTED_VIDEO_PATH
                        Path to the augmented video file
  --config CONFIG       Configuration file name (without .yaml extension) (default: cosmos_evaluator)
  --config-dir CONFIG_DIR
                        Path to the configuration directory
  --verbose {DEBUG,INFO,WARNING,ERROR}
                        Set logging level (DEBUG, INFO, WARNING, ERROR) (default: INFO)
  --env-file ENV_FILE   Path to the .env file to load (default: checks/attribute_verification/.env)
  --output-dir OUTPUT_DIR
                        Path to the output directory (default: outputs)
```

### Example Command

```bash
dazel run --auto_output_filter=none //checks/attribute_verification:run -- --augmented-video-path s3://omniverse-metropolis-sdg-dev-us-west-2/common/cosmos_evaluator/test_inputs/attribute_verification/sunny_morning.mp4
```

## Features

- **Modular Design**: Clear separation between question generation, verification, and orchestration.
- **Configuration Management**: Uses `cosmos_evaluator.yaml` for selected variables, options, prompts, and model settings.
- **Comprehensive Logging**: Progress and per-check diagnostics with configurable verbosity.
- **Structured Results**: Produces clip-level pass/fail plus detailed per-variable checks.

## Processing Pipeline

1. **Input Validation**: Validate that the augmented video URI exists and is accessible.
2. **Config Loading**: Load `metropolis.attribute_verification` configuration from `cosmos_evaluator.yaml`.
3. **Question Generation (LLM)**: Generate verification questions for configured selected variables.
4. **Question Answering (VLM)**: Ask each question against the input video and compare predicted vs expected answer.
5. **Summary Computation**: Aggregate totals (`total_checks`, `passed_checks`, `failed_checks`) and compute overall pass/fail.
6. **Result Serialization**: Write JSON results to `{clip_id}.attribute_verification.results.json`.

## Output

- **Overall Pass/Fail**: `true` if all checks pass, otherwise `false`.
- **Summary**: Total checks and pass/fail counts.
- **Per-check Details**: Variable/value, question/options, expected answer, VLM answer, pass/fail, and optional error.
- **JSON Results**: Saved to `{clip_id}.attribute_verification.results.json`.

### Console Output Example

```text
Validating augmented video path: s3://omniverse-metropolis-sdg-dev-us-west-2/common/cosmos_evaluator/test_inputs/attribute_verification/sunny_morning.mp4
Error processing sample: The provided LLM endpoint was not found. Please check the LLM endpoint and model.
```

When configured successfully, the CLI also prints:

- `Check complete, results saved to: ...`
- `Passed: <bool>`
- `Total checks: <int>`
- `Passed checks: <int>`
- `Failed checks: <int>`
- A `Checks:` section with one line per verified variable.

### JSON Results Format

```json
{
  "clip_id": "f260297f-ec80-4673-9f5d-d7786da8f0dc",
  "passed": true,
  "summary": {
    "total_checks": 2,
    "passed_checks": 2,
    "failed_checks": 0
  },
  "checks": [
    {
      "variable": "weather",
      "value": "sunny",
      "question": "What is the weather in this video?",
      "options": {
        "A": "sunny",
        "B": "rainy"
      },
      "expected_answer": "A",
      "vlm_answer": "A",
      "passed": true,
      "error": null
    }
  ]
}
```

## Troubleshooting

### Common Issues

1. **LLM endpoint not found (404)**: Verify LLM endpoint/model settings in config and environment.
2. **Unauthorized/invalid API key**: Verify credentials for the configured LLM/VLM endpoints.
3. **Video URI cannot be accessed**: Ensure storage credentials are set and the `--augmented-video-path` exists.
4. **Missing `.env` file**: Either create `checks/attribute_verification/.env` or pass `--env-file` explicitly.

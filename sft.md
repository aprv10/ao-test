# Supervised Fine-Tuning (SFT)

Supervised Fine-Tuning is a technique used to adapt a pre-trained language model to a specific task or domain using labeled data.

## Key Concepts

- **Base Model**: A large language model pre-trained on vast amounts of unlabeled text data.
- **Labeled Dataset**: Task-specific input-output pairs (e.g., instruction-response).
- **Loss Function**: Typically cross-entropy loss comparing model predictions against ground-truth tokens.
- **Objective**: Minimize the negative log-likelihood of the target tokens given the input sequence.

## Process

1. Collect or curate a high-quality dataset of (prompt, response) pairs for the target task.
2. Initialize the model with pre-trained weights.
3. Train on the labeled dataset using standard supervised learning (next-token prediction).
4. Validate on a held-out set to monitor for overfitting.

## Best Practices

- **Data Quality > Quantity**: A small set of clean, curated examples often outperforms large noisy datasets.
- **Learning Rate**: Use a lower learning rate than pre-training (typically 1e-5 to 5e-5).
- **Epochs**: 1-3 epochs are usually sufficient; more can lead to catastrophic forgetting.
- **Mixed Training**: Optionally mix in some pre-training data to preserve general capabilities.
- **Chat Format**: Structure data consistently with the model's expected chat template (e.g., system/user/assistant turns).

## Common Pitfalls

| Pitfall | Description |
|---------|-------------|
| Catastrophic Forgetting | Model loses general knowledge when fine-tuned too long on narrow data |
| Overfitting | Model memorizes training examples instead of learning the task |
| Template Mismatch | Fine-tuning with one chat format but inferring with another |
| Data Contamination | Test-set-like data leaking into the training set |

## Relationship to Other Techniques

| Technique | Role |
|-----------|------|
| **Pre-training** | Learns broad language understanding from unlabeled data |
| **SFT** | Adapts the model to follow instructions / perform specific tasks |
| **RLHF / DPO** | Aligns model outputs with human preferences beyond supervised data |

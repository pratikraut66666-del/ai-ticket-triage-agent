# AI Ticket Triage Agent

A local machine learning prototype that classifies support tickets and routes them to category-specific tools. Uncertain predictions are sent to human review.

## Features

- Multinomial naive Bayes text classification with Laplace smoothing
- Billing, account access and technical support routing
- Confidence threshold and human-review fallback
- Python standard library only

## Run locally

Requires Python 3.9 or newer.

    python triage.py
    python triage.py "Please refund my payment"
    python -m unittest -v

## Workflow

1. Train on the small synthetic dataset in triage.py.
2. Score a ticket using token frequencies.
3. Select a category tool when confidence exceeds the threshold.
4. Otherwise, suggest human review.

Tools return suggested actions only. They do not change accounts or issue refunds.

## Limitations

This educational prototype uses a small synthetic dataset. Confidence is not calibrated. Evaluate on held-out real tickets and tune the threshold before production use.
